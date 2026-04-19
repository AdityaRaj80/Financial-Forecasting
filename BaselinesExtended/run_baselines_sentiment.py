"""
FNSPID Baseline Evaluation with **FinBERT sentiment** — CORRECTED architectures
===============================================================================
Apple-to-apple replica of the FNSPID LSTM/GRU/RNN/CNN pipeline with one
substitution only: the Scaled_sentiment column comes from FinBERT instead of
ChatGPT-3.5.  Everything else — per-window relative normalisation, 85/15
chronological split, 3-round × 20-epoch shared-checkpoint training, autoregressive
rollout, MAE/MSE/R² on normalised values — mirrors the authors' code exactly.

Author's feature set (sentiment variant):
    x = [Close, Volume, Scaled_sentiment]                ← 3 features
    per-window relative normalisation applied to Close and Volume ONLY
    Scaled_sentiment is passed through untouched
    y = next-step Close (in per-window normalised space)

Data source:  FNSPID/BaselinesExtended/data_finbert/*.csv
              (built by FNSPID/sentiment/build_finbert_integrated.py)

Usage (from BaselinesExtended/ directory):

    python run_baselines_sentiment.py --group 5
    python run_baselines_sentiment.py --group 25 --models LSTM GRU
    python run_baselines_sentiment.py --group 50 --skip-train
    python run_baselines_sentiment.py --group 5  --horizons 3 10 50

Results are saved as:
    results/baselines_sentiment_g{group}_{timestamp}.csv
Checkpoints are kept in a separate namespace (…_sentiment_{group}_pt.pt) so
they never collide with the non-sentiment checkpoints.
"""

import os
import time
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(SCRIPT_DIR, "data_finbert")      # ← FinBERT integrated CSVs
MODEL_DIR   = os.path.join(SCRIPT_DIR, "saved_models")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Stock lists (mirror FNSPID exactly) ───────────────────────────────────────
EVAL_STOCKS = ["KO", "AMD", "TSM", "GOOG", "WMT"]

NAMES_5  = ["KO", "AMD", "TSM", "GOOG", "WMT"]

NAMES_25 = [
    "AAPL","ABBV","AMZN","BABA","C","COST","CVX","DIS","GE",
    "INTC","MSFT","nvda","pypl","QQQ","SBUX","T","TSLA","WFC",
    "KO","AMD","TSM","GOOG","WMT",
]

NAMES_50 = [
    "aal","AAPL","ABBV","AMD","amgn","AMZN","BABA",
    "bhp","bidu","biib","C","cat","cmcsa","cmg",
    "cop","COST","crm","CVX","dal","DIS","ebay","GE",
    "gild","gld","GOOG","gsk","INTC","KO","mrk","MSFT",
    "mu","nke","nvda","orcl","pep","pypl","qcom","QQQ",
    "SBUX","T","tgt","tm","TSLA","TSM","uso","v","WFC",
    "WMT","xlf",
]

GROUP_STOCKS = {5: NAMES_5, 25: NAMES_25, 50: NAMES_50}


# ── Hyperparameters — all match the authors' nonsentiment/sentiment_config ────
SEQ_LEN  = 50       # total window
IN_LEN   = SEQ_LEN - 1
FEATURES = ["Close", "Volume", "Scaled_sentiment"]   # ← 3 features for sentiment variant
N_FEAT   = len(FEATURES)
NORM_COLS = [0, 1]   # only Close + Volume are per-window normalised
SPLIT    = 0.85
EPOCHS   = 20
ROUNDS   = 3
BATCH    = 32
LR       = 1e-3
HORIZONS = [3, 10, 50, 100, 200]
MIN_MULT = 2


# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
parser.add_argument("--models",     nargs="+",
                    default=["LSTM","GRU","RNN","CNN"],
                    choices=["LSTM","GRU","RNN","CNN"],
                    help="Models to run (default: all 4)")
parser.add_argument("--group",      type=int, choices=[5,25,50], default=5)
parser.add_argument("--horizons",   nargs="+", type=int, default=HORIZONS)
parser.add_argument("--epochs",     type=int, default=EPOCHS)
parser.add_argument("--rounds",     type=int, default=ROUNDS)
parser.add_argument("--skip-train", action="store_true",
                    help="Skip training; load saved checkpoints and evaluate only")
args = parser.parse_args()

TRAIN_STOCKS = GROUP_STOCKS[args.group]


# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print(f"  GPU : {torch.cuda.get_device_name(0)}  "
          f"({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32  = True
    torch.backends.cudnn.benchmark   = True
else:
    print("  Running on CPU (no CUDA found)")


# ══════════════════════════════════════════════════════════════════════════════
# MODELS  — architectures identical to run_baselines_corrected.py, with
# `N_FEAT=3` (Close, Volume, Scaled_sentiment) as input dimension.
# Layer topologies mirror the authors' sentiment_config.json exactly.
# ══════════════════════════════════════════════════════════════════════════════

class LSTMModel(nn.Module):
    """4-layer stacked LSTM (100 units each). Matches authors exactly."""
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(N_FEAT, 100, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(100,    100, batch_first=True)
        self.lstm3 = nn.LSTM(100,    100, batch_first=True)
        self.lstm4 = nn.LSTM(100,    100, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc    = nn.Linear(100, 1)

    def forward(self, x):
        out, _ = self.lstm1(x); out = self.drop1(out)
        out, _ = self.lstm2(out)
        out, _ = self.lstm3(out)
        out, _ = self.lstm4(out)
        out = out[:, -1, :]; out = self.drop2(out)
        return self.fc(out)


class GRUModel(nn.Module):
    """4-layer stacked GRU (100 units each)."""
    def __init__(self):
        super().__init__()
        self.gru1  = nn.GRU(N_FEAT, 100, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.gru2  = nn.GRU(100,    100, batch_first=True)
        self.gru3  = nn.GRU(100,    100, batch_first=True)
        self.gru4  = nn.GRU(100,    100, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc    = nn.Linear(100, 1)

    def forward(self, x):
        out, _ = self.gru1(x); out = self.drop1(out)
        out, _ = self.gru2(out)
        out, _ = self.gru3(out)
        out, _ = self.gru4(out)
        out = out[:, -1, :]; out = self.drop2(out)
        return self.fc(out)


class RNNModel(nn.Module):
    """3-layer SimpleRNN — matches authors' sentiment_config.json."""
    def __init__(self):
        super().__init__()
        self.rnn1  = nn.RNN(N_FEAT, 100, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.rnn2  = nn.RNN(100,    100, batch_first=True)
        self.rnn3  = nn.RNN(100,    100, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc    = nn.Linear(100, 1)

    def forward(self, x):
        out, _ = self.rnn1(x); out = self.drop1(out)
        out, _ = self.rnn2(out)
        out, _ = self.rnn3(out)
        out = out[:, -1, :]; out = self.drop2(out)
        return self.fc(out)


class CNNModel(nn.Module):
    """
    4× Conv1D(k=3) + MaxPool(2), authors' CNN sentiment_config.json.
    Flatten dim after 49→23→10→4→1 : 32 × 1 = 32.
    Input shape: (B, 49, 3) permuted to (B, 3, 49) for PyTorch.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(N_FEAT, 64, kernel_size=3)
        self.conv2 = nn.Conv1d(64,     32, kernel_size=3)
        self.conv3 = nn.Conv1d(32,     32, kernel_size=3)
        self.conv4 = nn.Conv1d(32,     32, kernel_size=3)
        self.pool  = nn.MaxPool1d(2)
        self.drop  = nn.Dropout(0.2)
        self.fc    = nn.Linear(32, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)                                 # (B, 3, 49)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = self.drop(x)
        x = x.flatten(1)
        return self.fc(x)


BUILDERS = {"LSTM": LSTMModel, "GRU": GRUModel, "RNN": RNNModel, "CNN": CNNModel}

def build_model(name):
    return BUILDERS[name]().to(device)


# ══════════════════════════════════════════════════════════════════════════════
# DATA — authors' exact per-window relative normalisation,
# Scaled_sentiment column is passed through untouched.
# ══════════════════════════════════════════════════════════════════════════════

def resolve_csv(stock):
    for n in (stock, stock.upper(), stock.lower()):
        p = os.path.join(DATA_DIR, f"{n}.csv")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"FinBERT-integrated CSV not found for '{stock}' in {DATA_DIR}. "
                            f"Run FNSPID/sentiment/build_finbert_integrated.py first.")


def norm_windows(windows, norm_cols=NORM_COLS):
    """
    Authors' normalise_selected_columns:
        cols in norm_cols   →  (v / v[0]) - 1
        cols NOT in norm_cols →  passed through untouched
    """
    out = []
    for win in windows:
        nw = []
        for ci in range(win.shape[1]):
            if ci in norm_cols:
                w0 = float(win[0, ci]) if win[0, ci] != 0 else 1.0
                nw.append([(float(p) / w0) - 1.0 for p in win[:, ci]])
            else:
                nw.append([float(v) for v in win[:, ci]])
        out.append(np.array(nw).T)
    return np.array(out)


def load_train(stock):
    df = pd.read_csv(resolve_csv(stock))[FEATURES].dropna().reset_index(drop=True)
    vals = df.values.astype(float)
    raw  = vals[:int(len(vals) * SPLIT)]
    tx, ty = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        tx.append(w[:-1]); ty.append(w[-1, 0])
    return (torch.tensor(np.array(tx), dtype=torch.float32),
            torch.tensor(np.array(ty), dtype=torch.float32))


def load_test(stock):
    df = pd.read_csv(resolve_csv(stock))[FEATURES].dropna().reset_index(drop=True)
    vals = df.values.astype(float)
    raw  = vals[int(len(vals) * SPLIT):]
    xw, yw = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        xw.append(w[:-1]); yw.append(w[-1, 0])
    return (np.array(xw, dtype=np.float32),
            np.array(yw, dtype=np.float32),
            len(raw) - SEQ_LEN)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_stock(model, tx, ty, optimizer, criterion, epochs, use_amp):
    ds = TensorDataset(tx, ty.unsqueeze(-1))
    dl = DataLoader(ds, batch_size=BATCH, shuffle=False,
                    pin_memory=(device.type == "cuda"), num_workers=0)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION ROLLOUT — authors' predict_sequences_multiple_modified
# (identical to run_baselines_corrected.py; extended for sentiment column)
# ══════════════════════════════════════════════════════════════════════════════

def rollout_batched(model, x_windows, H):
    """
    Autoregressive rollout: for each start i, predict H next Close values,
    shifting in the predicted Close each step.  The Volume and Scaled_sentiment
    channels are carried forward with the last observed value — this matches
    the authors' implementation (they only fill in the new Close prediction).
    """
    model.eval()
    starts = list(range(0, len(x_windows), H))
    frames = torch.tensor(x_windows[starts], dtype=torch.float32, device=device)
    preds  = []
    with torch.no_grad():
        for _ in range(H):
            p = model(frames).squeeze(-1).cpu().numpy()
            preds.append(p)
            # Shift left and append new step:
            #   feature 0 (Close)           → predicted value
            #   feature 1 (Volume)          → carry last observed (authors' code also inserts pred-value only for Close)
            #   feature 2 (Scaled_sentiment) → carry last observed
            last = frames[:, -1, :].clone()        # (B, N_FEAT)
            last[:, 0] = torch.tensor(p, device=device)
            new_col = last.unsqueeze(1)            # (B, 1, N_FEAT)
            frames  = torch.cat([frames[:, 1:, :], new_col], dim=1)
    return np.array(preds).T.flatten()


# ══════════════════════════════════════════════════════════════════════════════
# HORIZON FALLBACK + METRIC CALCULATION
# ══════════════════════════════════════════════════════════════════════════════

def resolve_horizon(n_test, H):
    if n_test >= MIN_MULT * H:
        return H, False, ""
    for h in sorted([x for x in HORIZONS if x < H], reverse=True):
        if n_test >= MIN_MULT * h:
            return h, True, f"only {n_test} windows, fallback from H={H}"
    return 3, True, f"only {n_test} windows, fallback to H=3"


def evaluate(model, xw, yw, H, n_test):
    actual_h, fallback, reason = resolve_horizon(n_test, H)
    preds = rollout_batched(model, xw, actual_h)
    n = min(len(preds), len(yw))
    p, t = preds[:n], yw[:n]
    return dict(
        actual_horizon=actual_h, fallback=fallback, fallback_reason=reason,
        n_test_windows=n_test,   n_pairs_evaluated=n,
        mae=mean_absolute_error(t, p),
        mse=mean_squared_error(t, p),
        r2=r2_score(t, p) if n > 1 else float("nan"),
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    use_amp   = (device.type == "cuda")
    criterion = nn.MSELoss()

    if not os.path.isdir(DATA_DIR) or not os.listdir(DATA_DIR):
        raise SystemExit(
            f"\n[fatal] FinBERT-integrated data not found at {DATA_DIR}\n"
            f"        → run FNSPID/sentiment/build_finbert_integrated.py first.\n"
        )

    print(f"\n{'='*68}")
    print(f"  FNSPID BASELINES — **FinBERT sentiment variant**  |  Group-{args.group}")
    print(f"  {args.rounds}R × {args.epochs}E  |  Device: {device}")
    print(f"  Models : {args.models}")
    print(f"  Horizons: {args.horizons}")
    print(f"{'='*68}\n")

    # Pre-load all eval data once
    eval_data = {}
    for s in EVAL_STOCKS:
        xw, yw, nw = load_test(s)
        eval_data[s] = (xw, yw, nw)
        print(f"  Test  {s}: {nw} windows")
    print()

    all_rows = []
    t_total  = time.time()

    for mname in args.models:
        print(f"\n{'─'*55}  {mname}  [Group-{args.group}]")
        ckpt = os.path.join(MODEL_DIR, f"{mname}_sentiment_{args.group}_pt.pt")

        model     = build_model(mname)
        optimizer = optim.Adam(model.parameters(), lr=LR)

        if args.skip_train and os.path.exists(ckpt):
            print(f"  [skip-train] loading {os.path.basename(ckpt)}")
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        else:
            if os.path.exists(ckpt):
                print(f"  Resuming from {os.path.basename(ckpt)}")
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

            for rnd in range(args.rounds):
                rnd_t = time.time()
                print(f"  Round {rnd+1}/{args.rounds}  ({len(TRAIN_STOCKS)} stocks)",
                      end="", flush=True)
                for s in TRAIN_STOCKS:
                    try:
                        tx, ty = load_train(s)
                        train_stock(model, tx, ty, optimizer, criterion,
                                    args.epochs, use_amp)
                        print(f" {s}✓", end="", flush=True)
                    except Exception as e:
                        print(f" {s}✗({type(e).__name__}:{e})", end="", flush=True)
                print(f"  [{time.time()-rnd_t:.0f}s]")

            torch.save(model.state_dict(), ckpt)
            print(f"  Saved → {os.path.basename(ckpt)}")

        # ── Evaluation ───────────────────────────────────────────────────────
        print(f"\n  Evaluating {mname}...")
        model.eval()
        for s in EVAL_STOCKS:
            xw, yw, nw = eval_data[s]
            for H in args.horizons:
                t0  = time.time()
                res = evaluate(model, xw, yw, H, nw)
                fb  = f"  ⚠→{res['actual_horizon']}" if res['fallback'] else ""
                print(f"    {s} H={H:>3d}: MAE={res['mae']:.5f}  "
                      f"MSE={res['mse']:.6f}  R²={res['r2']:+.3f}  "
                      f"[{time.time()-t0:.2f}s]{fb}")
                all_rows.append(dict(
                    group=args.group, model=mname, stock=s,
                    sentiment="finbert",
                    requested_horizon=H, **res,
                ))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Save CSV ───────────────────────────────────────────────────────────────
    ts      = datetime.now().strftime("%Y%m%d_%H%M")
    out_csv = os.path.join(RESULTS_DIR, f"baselines_sentiment_g{args.group}_{ts}.csv")
    df      = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    print(f"\n  Results → {out_csv}")

    pivot = df.groupby(["model","requested_horizon"])["mae"].mean().unstack("requested_horizon")
    pivot.columns = [f"H={c}" for c in pivot.columns]
    print(f"\n{'='*68}")
    print(f"  MEAN MAE — Group-{args.group}  (FinBERT sentiment, per-window norm)")
    print(f"{'='*68}")
    print(pivot.to_string(float_format=lambda x: f"{x:.5f}"))
    print(f"\n  Total: {(time.time()-t_total)/60:.1f} min\n")


if __name__ == "__main__":
    main()
