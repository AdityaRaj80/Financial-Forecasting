"""
FNSPID Baseline Models — Extended Horizon Evaluation
=====================================================
Runs LSTM, GRU, RNN, CNN (same architectures and training protocol as the
original FNSPID paper) on the 5 evaluation stocks, at prediction horizons of
3, 10, 50, 100, and 200 trading days.

Everything that touches training/evaluation mirrors the original exactly:
  - Per-window relative normalisation  (close/first_close - 1)
  - 85 / 15 chronological split
  - 3 rounds × 20 epochs sequential shared checkpoint
  - predict_sequences_multiple_modified autoregressive rollout
  - MAE / MSE / R² computed on normalised data with sklearn
  - Data source: FNSPID integrated CSVs (same files the authors used)

The only change from the original: prediction_length is varied across
[3, 10, 50, 100, 200].  Training is performed once per model (the prediction
length does not affect training — it is single-step supervised learning).
A horizon is skipped and the closest valid smaller horizon is substituted when
fewer than (2 × horizon) test windows are available for a stock.

Usage (from BaselinesExtended/ directory):
    python run_baselines_extended.py               # all models
    python run_baselines_extended.py --models LSTM GRU
    python run_baselines_extended.py --horizons 3 10 50
    python run_baselines_extended.py --skip-train  # evaluate existing checkpoints
"""

import os
import sys
import json
import math
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── TensorFlow / Keras imports ────────────────────────────────────────────────
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import (
        LSTM, GRU, SimpleRNN,
        Conv1D, MaxPooling1D, GlobalAveragePooling1D,
        Dense, Dropout, Flatten
    )
    from tensorflow.keras.callbacks import ModelCheckpoint
    print(f"TensorFlow {tf.__version__} loaded.")
    GPU = len(tf.config.list_physical_devices("GPU")) > 0
    print(f"GPU available: {GPU}")
except ImportError as e:
    sys.exit(f"TensorFlow not found: {e}\nInstall with: pip install tensorflow")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — mirrors FNSPID exactly
# ─────────────────────────────────────────────────────────────────────────────

# Path to FNSPID integrated CSVs (same files the authors used for training)
DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..",
    "FNSPID_Financial_News_Dataset",
    "dataset_test",
    "LSTM-for-Time-Series-Prediction",
    "data"
)

MODEL_SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")
RESULTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# These are the exact column names in the FNSPID integrated CSVs
FEATURE_COLS     = ["Close", "Volume"]
COLS_TO_NORM     = [0, 1]          # both Close and Volume
SEQUENCE_LENGTH  = 50              # full window; x = window[:-1] = 49 steps
TRAIN_TEST_SPLIT = 0.85
EPOCHS           = 20
BATCH_SIZE       = 32
NUM_ROUNDS       = 3               # sequential training rounds
INPUT_TIMESTEPS  = SEQUENCE_LENGTH - 1   # 49

HORIZONS_TO_TRY  = [3, 10, 50, 100, 200]
MIN_WINDOWS_MULT = 2               # need at least 2×horizon test windows

PRED_STOCKS = ["KO", "AMD", "TSM", "GOOG", "WMT"]

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADER  (exact replica of FNSPID's DataLoader)
# ─────────────────────────────────────────────────────────────────────────────

class DataLoader:
    """Mirrors FNSPID's core/data_processor.py exactly."""

    def __init__(self, filepath):
        df = pd.read_csv(filepath)
        # Drop NaN rows (e.g. 9/11 market closure dates in KO, NKE)
        df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
        i_split = int(len(df) * TRAIN_TEST_SPLIT)
        self.data_train = df[FEATURE_COLS].values[:i_split].astype(float)
        self.data_test  = df[FEATURE_COLS].values[i_split:].astype(float)
        self.len_train  = len(self.data_train)
        self.len_test   = len(self.data_test)

    def normalise_selected_columns(self, window_data, single_window=False):
        normalised_data = []
        window_data = [window_data] if single_window else window_data
        for window in window_data:
            normalised_window = []
            for col_i in range(window.shape[1]):
                w = window[0, col_i]
                if w == 0:
                    w = 1
                normalised_col = [((float(p) / float(w)) - 1) for p in window[:, col_i]]
                normalised_window.append(normalised_col)
            normalised_data.append(np.array(normalised_window).T)
        return np.array(normalised_data)

    def get_train_data(self):
        data_x, data_y = [], []
        for i in range(self.len_train - SEQUENCE_LENGTH):
            window = self.normalise_selected_columns(
                self.data_train[i:i + SEQUENCE_LENGTH], single_window=True
            )[0]
            data_x.append(window[:-1])
            data_y.append(window[-1, [0]])
        return np.array(data_x), np.array(data_y)

    def get_test_data(self):
        windows = np.array([
            self.data_test[i:i + SEQUENCE_LENGTH]
            for i in range(self.len_test - SEQUENCE_LENGTH)
        ]).astype(float)
        y_base = windows[:, 0, [0]]
        windows_norm = self.normalise_selected_columns(windows, single_window=False)
        x = windows_norm[:, :-1, :]
        y = windows_norm[:, -1,  [0]]
        return x, y, y_base

    def generate_train_batch(self):
        """Generator that yields (x_batch, y_batch) — mirrors FNSPID's generator."""
        i = 0
        while i < (self.len_train - SEQUENCE_LENGTH):
            x_batch, y_batch = [], []
            for _ in range(BATCH_SIZE):
                if i >= (self.len_train - SEQUENCE_LENGTH):
                    yield np.array(x_batch), np.array(y_batch)
                    i = 0
                window = self.normalise_selected_columns(
                    self.data_train[i:i + SEQUENCE_LENGTH], single_window=True
                )[0]
                x_batch.append(window[:-1])
                y_batch.append(window[-1, [0]])
                i += 1
            yield np.array(x_batch), np.array(y_batch)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL BUILDERS  (Keras — same architecture family as FNSPID)
# ─────────────────────────────────────────────────────────────────────────────

def build_lstm():
    """4-layer stacked LSTM, 100 units each — exact match to FNSPID's config."""
    m = Sequential([
        LSTM(100, input_shape=(INPUT_TIMESTEPS, len(FEATURE_COLS)), return_sequences=True),
        Dropout(0.2),
        LSTM(100, return_sequences=True),
        LSTM(100, return_sequences=True),
        LSTM(100, return_sequences=False),
        Dropout(0.2),
        Dense(1, activation="linear"),
    ])
    m.compile(loss="mean_squared_error", optimizer="adam")
    return m

def build_gru():
    """Same topology as LSTM but with GRU cells."""
    m = Sequential([
        GRU(100, input_shape=(INPUT_TIMESTEPS, len(FEATURE_COLS)), return_sequences=True),
        Dropout(0.2),
        GRU(100, return_sequences=True),
        GRU(100, return_sequences=True),
        GRU(100, return_sequences=False),
        Dropout(0.2),
        Dense(1, activation="linear"),
    ])
    m.compile(loss="mean_squared_error", optimizer="adam")
    return m

def build_rnn():
    """Same topology as LSTM but with vanilla SimpleRNN cells."""
    m = Sequential([
        SimpleRNN(100, input_shape=(INPUT_TIMESTEPS, len(FEATURE_COLS)), return_sequences=True),
        Dropout(0.2),
        SimpleRNN(100, return_sequences=True),
        SimpleRNN(100, return_sequences=True),
        SimpleRNN(100, return_sequences=False),
        Dropout(0.2),
        Dense(1, activation="linear"),
    ])
    m.compile(loss="mean_squared_error", optimizer="adam")
    return m

def build_cnn():
    """
    1-D CNN baseline.  Uses Conv1D → Conv1D → GlobalAveragePooling → Dense.
    Same per-window normalisation and input shape as the recurrent models.
    """
    m = Sequential([
        Conv1D(64, kernel_size=3, activation="relu",
               input_shape=(INPUT_TIMESTEPS, len(FEATURE_COLS)), padding="causal"),
        Conv1D(64, kernel_size=3, activation="relu", padding="causal"),
        Conv1D(128, kernel_size=3, activation="relu", padding="causal"),
        GlobalAveragePooling1D(),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="linear"),
    ])
    m.compile(loss="mean_squared_error", optimizer="adam")
    return m

MODEL_BUILDERS = {
    "LSTM": build_lstm,
    "GRU":  build_gru,
    "RNN":  build_rnn,
    "CNN":  build_cnn,
}

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION  (exact replica of predict_sequences_multiple_modified)
# ─────────────────────────────────────────────────────────────────────────────

def predict_sequences_multiple_modified(model, data, window_size, prediction_len):
    """
    Exact copy of FNSPID's predict_sequences_multiple_modified.
    data: (N, seq_len-1, n_features) test windows
    Returns list of lists: each inner list is prediction_len autoregressive steps.
    """
    prediction_seqs = []
    for i in range(0, len(data), prediction_len):
        curr_frame = data[i].copy()
        predicted = []
        for _ in range(prediction_len):
            p = float(model.predict(curr_frame[np.newaxis, :, :], verbose=0)[0, 0])
            predicted.append(p)
            curr_frame = curr_frame[1:]
            curr_frame = np.insert(curr_frame, [window_size - 2], p, axis=0)
        prediction_seqs.append(predicted)
    return prediction_seqs

# ─────────────────────────────────────────────────────────────────────────────
# METRICS  (identical to FNSPID's output_results_and_errors_multiple)
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(prediction_seqs, y_true):
    """
    Mirrors FNSPID's metric computation exactly:
    - Concatenate all predicted sequences into a flat array
    - Align with true_data using min_length truncation
    - Compute MAE, MSE, R² on normalised values
    Returns dict with mae, mse, r2, n_pred, n_true.
    """
    all_predicted = np.concatenate([p for p in prediction_seqs])
    true_flat     = y_true.reshape(-1)
    min_len       = min(len(all_predicted), len(true_flat))
    pred_cut      = all_predicted[:min_len]
    true_cut      = true_flat[:min_len]
    mae = mean_absolute_error(true_cut, pred_cut)
    mse = mean_squared_error(true_cut,  pred_cut)
    try:
        r2  = r2_score(true_cut, pred_cut)
    except Exception:
        r2  = float("nan")
    return {"mae": mae, "mse": mse, "r2": r2,
            "n_pred": len(pred_cut), "n_true": len(true_cut)}

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING  (3-round sequential shared checkpoint — mirrors FNSPID's run.py)
# ─────────────────────────────────────────────────────────────────────────────

def ckpt_path(model_name):
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    return os.path.join(MODEL_SAVE_DIR, f"{model_name}_nonsentiment_5.h5")

def train_model(model_name, stock_names, skip_train=False, epochs=EPOCHS, rounds=NUM_ROUNDS):
    """
    Sequential 3-round training across stock_names with one shared checkpoint.
    Mirrors FNSPID's outer loop exactly.
    """
    ckpt = ckpt_path(model_name)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] Loading existing checkpoint: {ckpt}")
        return load_model(ckpt)

    # Build fresh model (or load existing checkpoint to continue)
    if os.path.exists(ckpt):
        print(f"  Resuming from checkpoint: {ckpt}")
        model = load_model(ckpt)
    else:
        model = MODEL_BUILDERS[model_name]()

    for round_idx in range(1, rounds + 1):
        print(f"\n  -- Round {round_idx}/{rounds} --")
        for stock in stock_names:
            csv_path = os.path.join(DATA_DIR, f"{stock}.csv")
            if not os.path.exists(csv_path):
                print(f"  [skip] {stock}: file not found at {csv_path}")
                continue

            loader = DataLoader(csv_path)
            steps  = math.ceil((loader.len_train - SEQUENCE_LENGTH) / BATCH_SIZE)
            print(f"  Training on {stock}  ({steps} steps/epoch × {epochs} epochs)...")

            callbacks = [ModelCheckpoint(ckpt, monitor="loss", save_best_only=True, verbose=0)]
            model.fit(
                loader.generate_train_batch(),
                steps_per_epoch=steps,
                epochs=epochs,
                callbacks=callbacks,
                verbose=0,
            )
            print(f"    saved → {ckpt}")

    return load_model(ckpt)

# ─────────────────────────────────────────────────────────────────────────────
# HORIZON FALLBACK LOGIC
# ─────────────────────────────────────────────────────────────────────────────

def resolve_horizon(n_test_windows, requested_horizon, all_horizons):
    """
    If n_test_windows < MIN_WINDOWS_MULT × requested_horizon, fall back to
    the largest horizon in all_horizons that satisfies the constraint.
    Returns (actual_horizon, was_fallback, reason).
    """
    if n_test_windows >= MIN_WINDOWS_MULT * requested_horizon:
        return requested_horizon, False, ""
    # Walk backwards through horizons until we find one that fits
    for h in sorted([x for x in all_horizons if x < requested_horizon], reverse=True):
        if n_test_windows >= MIN_WINDOWS_MULT * h:
            return h, True, (f"only {n_test_windows} test windows; "
                             f"need {MIN_WINDOWS_MULT * requested_horizon} for H={requested_horizon}")
    # Nothing fits — return 3 as a last resort
    return 3, True, f"only {n_test_windows} test windows"

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models",   nargs="+", default=list(MODEL_BUILDERS.keys()),
                        choices=list(MODEL_BUILDERS.keys()),
                        help="Which models to run (default: all 4)")
    parser.add_argument("--horizons", nargs="+", type=int, default=HORIZONS_TO_TRY,
                        help="Prediction horizons to evaluate (default: 3 10 50 100 200)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Load existing checkpoints, skip training")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"Epochs per stock per round (default: {EPOCHS})")
    parser.add_argument("--rounds", type=int, default=NUM_ROUNDS,
                        help=f"Training rounds (default: {NUM_ROUNDS})")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    horizons     = sorted(args.horizons)
    run_epochs   = args.epochs
    run_rounds   = args.rounds
    results      = []  # list of dicts for final CSV

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  MODEL: {model_name}")
        print(f"{'='*60}")

        # ── TRAIN ─────────────────────────────────────────────────
        model = train_model(model_name, PRED_STOCKS,
                            skip_train=args.skip_train,
                            epochs=run_epochs, rounds=run_rounds)

        # ── EVALUATE at each horizon ───────────────────────────────
        for stock in PRED_STOCKS:
            csv_path = os.path.join(DATA_DIR, f"{stock}.csv")
            if not os.path.exists(csv_path):
                print(f"  [skip eval] {stock}: file not found")
                continue

            loader = DataLoader(csv_path)
            x_test, y_test, y_base = loader.get_test_data()
            n_windows = len(x_test)
            print(f"\n  {stock}: {n_windows} test windows")

            for req_horizon in horizons:
                actual_h, fell_back, fb_reason = resolve_horizon(
                    n_windows, req_horizon, horizons
                )
                if fell_back:
                    note = f"FALLBACK from {req_horizon} → {actual_h} ({fb_reason})"
                else:
                    note = ""

                preds = predict_sequences_multiple_modified(
                    model, x_test, window_size=SEQUENCE_LENGTH, prediction_len=actual_h
                )
                m = compute_metrics(preds, y_test)

                row = {
                    "model":           model_name,
                    "stock":           stock,
                    "requested_horizon": req_horizon,
                    "actual_horizon":  actual_h,
                    "fallback":        fell_back,
                    "fallback_reason": fb_reason,
                    "n_test_windows":  n_windows,
                    "n_pairs_evaluated": m["n_pred"],
                    "mae":             round(m["mae"], 8),
                    "mse":             round(m["mse"], 8),
                    "r2":              round(m["r2"],  6),
                }
                results.append(row)

                flag = f"  [FALLBACK: {fb_reason}]" if fell_back else ""
                print(f"    H={req_horizon:>3} (actual={actual_h:>3}){flag}")
                print(f"      MAE={m['mae']:.6f}  MSE={m['mse']:.6f}  R²={m['r2']:.4f}  "
                      f"(n={m['n_pred']})")

    # ── SAVE RESULTS ───────────────────────────────────────────────
    df = pd.DataFrame(results)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = os.path.join(RESULTS_DIR, f"baselines_extended_{ts}.csv")
    df.to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")

    # ── PRINT SUMMARY TABLE ────────────────────────────────────────
    print("\n" + "="*90)
    print("SUMMARY — Mean MAE across 5 stocks (KO, AMD, TSM, GOOG, WMT)")
    print("="*90)
    pivot = df.groupby(["model", "requested_horizon"])["mae"].mean().unstack("requested_horizon")
    print(pivot.to_string(float_format=lambda x: f"{x:.6f}"))

    # Also save a clean pivot CSV for easy copy-paste into the paper
    pivot_path = os.path.join(RESULTS_DIR, f"summary_pivot_{ts}.csv")
    pivot.to_csv(pivot_path)
    print(f"\nPivot table saved → {pivot_path}")


if __name__ == "__main__":
    main()
