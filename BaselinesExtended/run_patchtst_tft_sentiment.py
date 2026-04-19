"""
PatchTST v2 & TFT v2 — **FinBERT sentiment variant**
====================================================
Mirror of run_patchtst_tft.py with a single change: Scaled_sentiment is added
as a 6th input feature.  Everything else (per-stock sequential training with
stride=1 overlapping windows, RevIN instance normalisation, MinMaxScaler on
training data, Adam + Cosine LR schedule, Close-only loss and metrics,
evaluation in both MinMax [0,1] space and raw dollars) is identical to the
non-sentiment variant.

Feature set (sentiment variant):
    [Volume, Open, High, Low, Close, Scaled_sentiment]   →  6 features, Close at idx 4

Data source :  FNSPID/BaselinesExtended/data_finbert/*.csv
               (built by FNSPID/sentiment/build_finbert_integrated.py)

Usage (from BaselinesExtended/):
    python run_patchtst_tft_sentiment.py --group 5
    python run_patchtst_tft_sentiment.py --group 25 --models PatchTST
    python run_patchtst_tft_sentiment.py --group 50 --skip-train
"""

from __future__ import annotations

import os
import argparse
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Re-use the exact model definitions from the non-sentiment runner to avoid drift.
from run_patchtst_tft import (
    PatchTST, TFT,
    SEQUENCE_LENGTH, BATCH_SIZE, EPOCHS, TRAIN_TEST_SPLIT,
    DEVICE,
)


# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE          = os.path.dirname(os.path.abspath(__file__))
DATA_DIR       = os.path.join(_HERE, "data_finbert")          # ← FinBERT-integrated CSVs
MODEL_SAVE_DIR = os.path.join(_HERE, "saved_models")
RESULTS_DIR    = os.path.join(_HERE, "results")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,    exist_ok=True)


# ── Config ────────────────────────────────────────────────────────────────────
HORIZONS_TO_TRY = [3, 10, 50, 100, 200]
PRED_STOCKS     = ["KO", "AMD", "TSM", "GOOG", "WMT"]

NAMES_5  = ["KO","AMD","TSM","GOOG","WMT"]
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

FEATURES   = ["Volume", "Open", "High", "Low", "Close", "Scaled_sentiment"]
CLOSE_IDX  = 4
N_FEATURES = len(FEATURES)


# ══════════════════════════════════════════════════════════════════════════════
# DATA HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_csv(stock: str) -> str:
    for n in (stock, stock.upper(), stock.lower()):
        p = os.path.join(DATA_DIR, f"{n}.csv")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"FinBERT-integrated CSV not found for '{stock}' in {DATA_DIR}. "
                            f"Run FNSPID/sentiment/build_finbert_integrated.py first.")


def _load_and_split(stock: str):
    df = pd.read_csv(_resolve_csv(stock))
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise RuntimeError(f"{stock}: missing columns {missing}")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    n  = int(len(df) * TRAIN_TEST_SPLIT)
    return df[FEATURES].values[:n].astype(float), df[FEATURES].values[n:].astype(float)


def _create_sequences(data, input_len, output_len, stride=1):
    X, y = [], []
    for i in range(0, len(data) - input_len - output_len + 1, stride):
        X.append(data[i : i + input_len])
        y.append(data[i + input_len : i + input_len + output_len, CLOSE_IDX])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _inv_close(scaler: MinMaxScaler, vals: np.ndarray) -> np.ndarray:
    dummy = np.zeros((len(vals), N_FEATURES), dtype=np.float32)
    dummy[:, CLOSE_IDX] = vals
    return scaler.inverse_transform(dummy)[:, CLOSE_IDX]


# ══════════════════════════════════════════════════════════════════════════════
# MODELS  — identical to run_patchtst_tft.py but with n_feat=6 for sentiment
# ══════════════════════════════════════════════════════════════════════════════

def _ckpt(model_name: str, horizon: int, group: int) -> str:
    return os.path.join(MODEL_SAVE_DIR,
                        f"{model_name.lower()}_v2_g{group}_sentiment_H{horizon}.pt")


def _build_model(model_name: str, horizon: int) -> nn.Module:
    if model_name == "PatchTST":
        return PatchTST(
            seq_len=SEQUENCE_LENGTH, horizon=horizon,
            n_feat=N_FEATURES, close_idx=CLOSE_IDX,
            patch_len=8, stride=4,
            d_model=64, n_heads=4, d_ff=128, n_layers=2, dropout=0.2,
        ).to(DEVICE)
    return TFT(
        seq_len=SEQUENCE_LENGTH, horizon=horizon,
        n_feat=N_FEATURES, close_idx=CLOSE_IDX,
        d_model=64, n_heads=4, n_lstm_layers=2, dropout=0.2,
    ).to(DEVICE)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING  —  per-stock sequential (matches run_patchtst_tft.py v2)
# ══════════════════════════════════════════════════════════════════════════════

def train_model(model_name, stock_names, horizon, skip_train, epochs, group):
    ckpt  = _ckpt(model_name, horizon, group)
    model = _build_model(model_name, horizon)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] {model_name} G{group} sentiment H={horizon}: loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        print(f"  Resuming {model_name} G{group} sentiment H={horizon} from checkpoint")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  {model_name} | G{group} | sentiment | H={horizon} | "
          f"{n_params:,} params | {epochs} epochs/stock")

    for stock in stock_names:
        try:
            raw_train, _ = _load_and_split(stock)
        except Exception as e:
            print(f"  [skip] {stock}: {e}")
            continue
        scaler   = MinMaxScaler().fit(raw_train)
        train_sc = scaler.transform(raw_train)

        X, y = _create_sequences(train_sc, SEQUENCE_LENGTH, horizon, stride=1)
        if len(X) == 0:
            print(f"  [skip] {model_name} H={horizon} | {stock}: no windows")
            continue

        X_t = torch.tensor(X).to(DEVICE)
        y_t = torch.tensor(y).to(DEVICE)

        dl = DataLoader(TensorDataset(X_t, y_t), batch_size=BATCH_SIZE,
                        shuffle=True, drop_last=False, num_workers=0)
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        loss_fn   = nn.MSELoss()

        print(f"  {model_name} | H={horizon} | {stock} | {len(X)} windows")
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            running = 0.0
            for xb, yb in dl:
                optimizer.zero_grad(set_to_none=True)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                running += loss.item()
            scheduler.step()
            if (ep + 1) % 25 == 0 or ep == epochs - 1:
                print(f"    Epoch {ep+1:3d}/{epochs}  "
                      f"loss={running/max(len(dl),1):.6f}  "
                      f"lr={scheduler.get_last_lr()[0]:.1e}  [{time.time()-t0:.0f}s]")

        torch.save(model.state_dict(), ckpt)

    print(f"    Saved → {ckpt}")
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION — same protocol as TimesNet  (MinMax + raw dollar metrics)
# ══════════════════════════════════════════════════════════════════════════════

def eval_model(model: nn.Module, stock: str, horizon: int) -> Optional[dict]:
    raw_train, raw_test = _load_and_split(stock)
    scaler  = MinMaxScaler().fit(raw_train)
    test_sc = scaler.transform(raw_test)

    X_te, y_te = _create_sequences(test_sc, SEQUENCE_LENGTH, horizon, stride=1)
    if len(X_te) == 0:
        return None

    X_t = torch.tensor(X_te).to(DEVICE)
    model.eval()
    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()

    yt = y_te.flatten()
    yp = y_pred.flatten()

    mae = mean_absolute_error(yt, yp)
    mse = mean_squared_error(yt, yp)
    r2  = r2_score(yt, yp)

    t_raw = _inv_close(scaler, yt)
    p_raw = _inv_close(scaler, yp)
    mae_r = mean_absolute_error(t_raw, p_raw)
    mse_r = mean_squared_error(t_raw, p_raw)
    r2_r  = r2_score(t_raw, p_raw)

    return dict(
        n_test_windows=len(X_te), n_pairs=len(yt),
        mae=mae, mse=mse, r2=r2,
        mae_raw=mae_r, mse_raw=mse_r, r2_raw=r2_r,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--models",     nargs="+", choices=["PatchTST","TFT"],
                    default=["PatchTST","TFT"])
    ap.add_argument("--horizons",   nargs="+", type=int, default=HORIZONS_TO_TRY)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--epochs",     type=int, default=EPOCHS)
    ap.add_argument("--group",      type=int, choices=[5,25,50], default=5)
    args = ap.parse_args()

    if not os.path.isdir(DATA_DIR) or not os.listdir(DATA_DIR):
        raise SystemExit(f"\n[fatal] FinBERT-integrated data missing at {DATA_DIR}\n"
                         f"        Run FNSPID/sentiment/build_finbert_integrated.py first.\n")

    train_stocks = GROUP_STOCKS[args.group]
    horizons     = sorted(args.horizons)
    results      = []

    print(f"\nGroup-{args.group} | Train on {len(train_stocks)} stocks | "
          f"Eval on {PRED_STOCKS}  |  FinBERT sentiment")
    t_total = time.time()

    for model_name in args.models:
        for horizon in horizons:
            print("=" * 60)
            print(f"  {model_name} v2  |  G{args.group}  sentiment  |  H={horizon}")
            print("=" * 60)
            model = train_model(model_name, train_stocks, horizon,
                                args.skip_train, args.epochs, args.group)

            for s in PRED_STOCKS:
                m = eval_model(model, s, horizon)
                if m is None:
                    print(f"  {s} H={horizon}: SKIPPED")
                    results.append(dict(
                        group=args.group, sentiment="finbert",
                        model=model_name, stock=s,
                        requested_horizon=horizon, skipped=True,
                        n_test_windows=0, n_pairs=0,
                        mae=None, mse=None, r2=None,
                        mae_raw=None, mse_raw=None, r2_raw=None,
                    ))
                    continue
                print(f"  {s:4s} H={horizon:3d} | "
                      f"MAE(sc)={m['mae']:.6f}  MSE={m['mse']:.6f}  R²={m['r2']:.4f} | "
                      f"MAE($)={m['mae_raw']:.4f}  (n={m['n_pairs']})")
                results.append(dict(
                    group=args.group, sentiment="finbert",
                    model=model_name, stock=s,
                    requested_horizon=horizon, skipped=False,
                    n_test_windows=m["n_test_windows"], n_pairs=m["n_pairs"],
                    mae=round(m["mae"], 8), mse=round(m["mse"], 8), r2=round(m["r2"], 6),
                    mae_raw=round(m["mae_raw"], 4), mse_raw=round(m["mse_raw"], 4),
                    r2_raw=round(m["r2_raw"], 6),
                ))

    df  = pd.DataFrame(results)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(RESULTS_DIR, f"patchtst_tft_sentiment_g{args.group}_{ts}.csv")
    df.to_csv(out, index=False)
    print(f"\nResults → {out}")
    print(f"Total runtime: {(time.time()-t_total)/60:.1f} min")

    valid = df[df["skipped"] == False].copy()
    if not valid.empty:
        print("\n" + "="*80)
        print("SUMMARY — Mean MAE (MinMaxScaler Close) across 5 stocks")
        print("="*80)
        pv = valid.groupby(["model","requested_horizon"])["mae"].mean().unstack("requested_horizon")
        print(pv.to_string(float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
