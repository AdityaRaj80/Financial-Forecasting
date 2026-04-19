"""
Evaluator that mirrors FNSPID's metric protocol exactly.

Mirrors LSTM-for-Time-Series-Prediction/run.py and core/model.py:
- Loads x_test, y_test from FNSPIDDataLoader.get_test_data (per-window normalised).
- Runs autoregressive 3-step prediction (`predict_sequences_multiple_modified`):
  starting from window[:-1], predict 1 step, append it as the new last value of
  the input window, drop the oldest, repeat 3 times. Take the LAST of the three
  predictions as `predicted_data` for that window.
- y_true is window[-1, 0] = the true normalised Close at the last time step.
- Metrics MAE / MSE / R^2 are computed on the NORMALISED arrays (not in dollar
  space) — this is exactly what FNSPID does in run.py lines 66-69.

This produces metrics that are directly comparable to the values in FNSPID's
nonsentiment_results.csv for the LSTM/GRU/CNN/RNN family.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    SEQUENCE_LENGTH, PREDICTION_LENGTH, OUTPUT_DIR,
)
from data_loader import FNSPIDDataLoader
from patchtst_model import PatchTST
from trainer import build_model, checkpoint_path


@torch.no_grad()
def predict_sequences_multiple_modified(model: nn.Module,
                                        x_test: np.ndarray,
                                        seq_len_minus_1: int,
                                        prediction_len: int,
                                        device: torch.device) -> np.ndarray:
    """
    Mirrors FNSPID's predict_sequences_multiple_modified.

    For each test window:
      window = x_test[i] of shape (seq_len-1, n_features)
      for step in 1..prediction_len:
          pred = model(window[None])             # scalar normalised Close
          # shift left, append pred to last position of column 0
          window = np.roll(window, -1, axis=0)
          window[-1, 0] = pred                   # only Close is updated; volume held
      Append pred (the LAST of the prediction_len steps).

    Returns: array of shape (N,) of final-step predictions.
    """
    model.eval()
    preds = np.zeros(len(x_test), dtype=np.float32)
    for i in range(len(x_test)):
        window = x_test[i].astype(np.float32).copy()  # (L, C)
        last_pred = 0.0
        for _ in range(prediction_len):
            xb = torch.from_numpy(window).unsqueeze(0).to(device)   # (1, L, C)
            out = model(xb)                                          # (1, 1)
            last_pred = float(out.cpu().numpy().reshape(-1)[0])
            # Shift window forward by one step, fill new last row.
            window = np.roll(window, -1, axis=0)
            window[-1, 0] = last_pred
            # Volume column is held constant at the previous last value
            # (FNSPID's reference impl does the same — only Close is fed back).
        preds[i] = last_pred
    return preds


def evaluate_stock(model: nn.Module, stock_name: str,
                   device: torch.device,
                   prediction_len: int = PREDICTION_LENGTH) -> dict:
    """
    Evaluate a trained model on one stock and return metrics computed exactly
    the way FNSPID computes them.
    """
    loader = FNSPIDDataLoader(stock_name, pred_len=prediction_len)
    x_test, y_test, y_base = loader.get_test_data(
        seq_len=SEQUENCE_LENGTH, normalise=True
    )
    if len(x_test) == 0:
        return {"stock": stock_name, "n": 0,
                "mae": float("nan"), "mse": float("nan"), "r2": float("nan")}

    seq_len_minus_1 = SEQUENCE_LENGTH - 1
    preds = predict_sequences_multiple_modified(
        model, x_test, seq_len_minus_1, prediction_len, device
    )

    true_data = y_test.reshape(-1)
    pred_data = preds.reshape(-1)

    mae = mean_absolute_error(true_data, pred_data)
    mse = mean_squared_error(true_data, pred_data)
    try:
        r2 = r2_score(true_data, pred_data)
    except Exception:
        r2 = float("nan")

    return {
        "stock": stock_name,
        "n": int(len(true_data)),
        "mae": float(mae),
        "mse": float(mse),
        "r2": float(r2),
    }


def evaluate_group(pred_stocks, num_csvs: int,
                   sentiment_type: str = "nonsentiment",
                   device: str = None,
                   save_json: bool = True) -> dict:
    """
    Load the shared checkpoint for a given group size, then evaluate on each
    stock in `pred_stocks` (the FNSPID PRED_NAMES = KO/AMD/TSM/GOOG/WMT).
    """
    dev = torch.device(device or "cuda")
    model = build_model(dev)

    ckpt = checkpoint_path(num_csvs, sentiment_type)
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"No checkpoint at {ckpt}. Train first.")
    model.load_state_dict(torch.load(ckpt, map_location=dev))

    results = []
    for stock in pred_stocks:
        try:
            res = evaluate_stock(model, stock, dev)
        except Exception as e:
            res = {"stock": stock, "error": str(e)}
        print(f"  [{stock}] {res}")
        results.append(res)

    valid = [r for r in results if "error" not in r and r.get("n", 0) > 0]
    summary = {
        "group_size": num_csvs,
        "sentiment_type": sentiment_type,
        "per_stock": results,
        "mean_mae": float(np.mean([r["mae"] for r in valid])) if valid else None,
        "mean_mse": float(np.mean([r["mse"] for r in valid])) if valid else None,
        "mean_r2": float(np.mean([r["r2"] for r in valid])) if valid else None,
    }

    if save_json:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(
            OUTPUT_DIR, f"patchtst_{sentiment_type}_{num_csvs}.json"
        )
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved results: {out_path}")

    return summary


if __name__ == "__main__":
    from config import PRED_NAMES
    evaluate_group(PRED_NAMES, num_csvs=5)
