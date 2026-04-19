"""
FNSPID Transformer & TimesNet — **FinBERT sentiment variant**
==============================================================
Apple-to-apple replica of the authors' Transformer and TimesNet with a
single substitution: the Scaled_sentiment column comes from FinBERT.
Everything else (MinMaxScaler on training data, non-overlapping windows for
Transformer, overlapping stride=1 for TimesNet, SGD/Adam optimizers, 100/50
epochs, d_model=32, 8 heads, 4 enc-dec layers, 4 Conv1d layers, Close-only
metrics in both scaled and raw space) matches the authors' implementation.

Feature sets (sentiment variant):
  Transformer : [Volume, Open, High, Low, Close, Scaled_sentiment]  → 6 features
  TimesNet    : [Volume, Open, Close, Scaled_sentiment]              → 4 features

Data source : FNSPID/BaselinesExtended/data_finbert/*.csv
              (built by FNSPID/sentiment/build_finbert_integrated.py)

Usage (from BaselinesExtended/):
    python run_transformer_timesnet_sentiment.py --group 5
    python run_transformer_timesnet_sentiment.py --group 25 --models Transformer
    python run_transformer_timesnet_sentiment.py --group 50 --skip-train
"""

from __future__ import annotations

import os
import argparse
import warnings
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Re-use the exact architectures from run_transformer_timesnet.py.  We import
# them rather than duplicate to ensure bit-for-bit architecture parity.
from run_transformer_timesnet import (
    FNSPIDTransformer, FNSPIDTimesNet,
    SEQUENCE_LENGTH, BATCH_SIZE, TRAIN_TEST_SPLIT,
)

warnings.filterwarnings("ignore")


# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU : {torch.cuda.get_device_name(0)}")


# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE          = os.path.dirname(os.path.abspath(__file__))
DATA_DIR       = os.path.join(_HERE, "data_finbert")          # ← FinBERT-integrated CSVs
MODEL_SAVE_DIR = os.path.join(_HERE, "saved_models")
RESULTS_DIR    = os.path.join(_HERE, "results")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,    exist_ok=True)


# ── Stock groups (same as run_transformer_timesnet.py) ────────────────────────
HORIZONS_TO_TRY = [3, 10, 50, 100, 200]
PRED_STOCKS     = ["KO", "AMD", "TSM", "GOOG", "WMT"]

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


# ── Feature sets (SENTIMENT variant, mirrors authors' sentiment_config) ───────
TRANSFORMER_FEATURES  = ["Volume", "Open", "High", "Low", "Close", "Scaled_sentiment"]
TRANSFORMER_CLOSE_IDX = 4        # index of Close in TRANSFORMER_FEATURES

TIMESNET_FEATURES     = ["Volume", "Open", "Close", "Scaled_sentiment"]
TIMESNET_CLOSE_IDX    = 2


# ═════════════════════════════════════════════════════════════════════════════
# DATA HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _resolve_csv(stock: str) -> str:
    for n in (stock, stock.upper(), stock.lower()):
        p = os.path.join(DATA_DIR, f"{n}.csv")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"FinBERT-integrated CSV not found for '{stock}' in {DATA_DIR}. "
                            f"Run FNSPID/sentiment/build_finbert_integrated.py first.")


def _load_and_split(stock: str, feature_cols: list[str]):
    df = pd.read_csv(_resolve_csv(stock))
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{stock}: missing columns {missing}")
    df = df.dropna(subset=feature_cols).reset_index(drop=True)

    n_split   = int(len(df) * TRAIN_TEST_SPLIT)
    raw_train = df[feature_cols].values[:n_split].astype(float)
    raw_test  = df[feature_cols].values[n_split:].astype(float)
    return raw_train, raw_test


def _create_sequences(
    data: np.ndarray,
    input_length: int,
    output_length: int,
    close_idx: Optional[int] = None,
    stride: Optional[int] = None,
):
    if stride is None:
        stride = output_length
    X, y = [], []
    for i in range(0, len(data) - input_length - output_length + 1, stride):
        X.append(data[i : i + input_length])
        future = data[i + input_length : i + input_length + output_length]
        if close_idx is not None:
            y.append(future[:, close_idx])
        else:
            y.append(future)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# CHECKPOINT HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _transformer_ckpt(horizon: int, group: int) -> str:
    return os.path.join(MODEL_SAVE_DIR, f"transformer_g{group}_sentiment_H{horizon}.pt")


def _timesnet_ckpt(horizon: int, group: int) -> str:
    return os.path.join(MODEL_SAVE_DIR, f"timesnet_g{group}_sentiment_H{horizon}.pt")


# ═════════════════════════════════════════════════════════════════════════════
# TRANSFORMER
# ═════════════════════════════════════════════════════════════════════════════

def _build_transformer(horizon: int) -> FNSPIDTransformer:
    n_feat   = len(TRANSFORMER_FEATURES)
    d_output = horizon * n_feat
    return FNSPIDTransformer(
        d_input=n_feat, d_model=32, d_output=d_output,
        q=8, v=8, h=8, N=4, attention_size=50, dropout=0.1,
    ).to(DEVICE)


def train_transformer(stock_names, horizon, skip_train, epochs, group):
    n_feat = len(TRANSFORMER_FEATURES)
    ckpt   = _transformer_ckpt(horizon, group)
    model  = _build_transformer(horizon)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] Transformer H={horizon}: loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        print(f"  Resuming Transformer H={horizon} from {ckpt}")

    loss_fn   = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    for stock in stock_names:
        try:
            raw_train, _ = _load_and_split(stock, TRANSFORMER_FEATURES)
        except Exception as e:
            print(f"  [skip] {stock}: {e}")
            continue
        scaler       = MinMaxScaler().fit(raw_train)
        train_scaled = scaler.transform(raw_train)

        X_tr, y_tr = _create_sequences(
            train_scaled, SEQUENCE_LENGTH, horizon,
            close_idx=None, stride=horizon,        # non-overlapping (authors' exact)
        )
        if len(X_tr) == 0:
            print(f"  [skip train] Transformer | {stock} | H={horizon}: no windows")
            continue

        X_t = torch.tensor(X_tr).to(DEVICE)
        y_t = torch.tensor(y_tr).to(DEVICE)

        dl = DataLoader(TensorDataset(X_t, y_t), batch_size=BATCH_SIZE,
                        shuffle=False, drop_last=False)
        model.train()
        print(f"  Transformer | H={horizon} | {stock} | {len(X_tr)} windows | {epochs} epochs")

        t0 = time.time()
        for ep in range(epochs):
            running = 0.0
            for xb, yb in dl:
                optimizer.zero_grad()
                pred   = model(xb)
                pred_r = pred.view(pred.size(0), horizon, n_feat)
                loss   = loss_fn(yb, pred_r)
                loss.backward()
                optimizer.step()
                running += loss.item()
            if (ep + 1) % 25 == 0 or ep == epochs - 1:
                print(f"    Epoch {ep+1:3d}/{epochs}  loss={running/max(len(dl),1):.6f}  "
                      f"[{time.time()-t0:.1f}s]")

        torch.save(model.state_dict(), ckpt)
        print(f"    Saved → {ckpt}")

    model.eval()
    return model


def eval_transformer(model, stock, horizon):
    n_feat = len(TRANSFORMER_FEATURES)
    raw_train, raw_test = _load_and_split(stock, TRANSFORMER_FEATURES)
    scaler       = MinMaxScaler().fit(raw_train)
    test_scaled  = scaler.transform(raw_test)

    X_te, y_te = _create_sequences(
        test_scaled, SEQUENCE_LENGTH, horizon,
        close_idx=None, stride=horizon,
    )
    if len(X_te) == 0:
        return None

    ds = TensorDataset(torch.tensor(X_te).to(DEVICE))
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    model.eval()
    preds_list = []
    with torch.no_grad():
        for (xb,) in dl:
            preds_list.append(model(xb).cpu().numpy())
    preds = np.concatenate(preds_list, axis=0).reshape(-1, horizon, n_feat)

    # scaled-space Close metrics
    P_close_s = preds[:, :, TRANSFORMER_CLOSE_IDX].flatten()
    T_close_s = y_te [:, :, TRANSFORMER_CLOSE_IDX].flatten()
    mae_s = mean_absolute_error(T_close_s, P_close_s)
    mse_s = mean_squared_error(T_close_s,  P_close_s)
    r2_s  = r2_score(T_close_s,            P_close_s)

    # raw-space Close metrics
    P_flat    = preds.reshape(-1, n_feat)
    T_flat    = y_te.reshape(-1, n_feat)
    P_clipped = np.clip(P_flat, 0.0, 1.0)
    raw_pred  = scaler.inverse_transform(P_clipped)
    raw_true  = scaler.inverse_transform(T_flat)
    P_close_r = raw_pred[:, TRANSFORMER_CLOSE_IDX]
    T_close_r = raw_true[:, TRANSFORMER_CLOSE_IDX]
    mae_r = mean_absolute_error(T_close_r, P_close_r)
    mse_r = mean_squared_error(T_close_r,  P_close_r)
    r2_r  = r2_score(T_close_r,            P_close_r)

    return dict(
        n_test_windows=len(X_te), n_pairs=len(P_close_s),
        mae_scaled=mae_s, mse_scaled=mse_s, r2_scaled=r2_s,
        mae_raw=mae_r,    mse_raw=mse_r,    r2_raw=r2_r,
    )


# ═════════════════════════════════════════════════════════════════════════════
# TIMESNET
# ═════════════════════════════════════════════════════════════════════════════

def _build_timesnet(horizon: int) -> FNSPIDTimesNet:
    return FNSPIDTimesNet(len(TIMESNET_FEATURES), SEQUENCE_LENGTH, horizon, num_layers=4).to(DEVICE)


def train_timesnet(stock_names, horizon, skip_train, group):
    """Authors' original: 1 round, 50 epochs/stock, Adam(lr=1e-3)."""
    epochs = 50
    ckpt   = _timesnet_ckpt(horizon, group)
    model  = _build_timesnet(horizon)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] TimesNet H={horizon}: loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        print(f"  Resuming TimesNet H={horizon} from {ckpt}")

    loss_fn   = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    print(f"\n  TimesNet H={horizon} — 1 round ({epochs} epochs/stock)")

    for stock in stock_names:
        try:
            raw_train, _ = _load_and_split(stock, TIMESNET_FEATURES)
        except Exception as e:
            print(f"  [skip] {stock}: {e}")
            continue
        scaler       = MinMaxScaler().fit(raw_train)
        train_scaled = scaler.transform(raw_train)

        X_tr, y_tr = _create_sequences(
            train_scaled, SEQUENCE_LENGTH, horizon,
            close_idx=TIMESNET_CLOSE_IDX, stride=1,     # overlapping (authors' exact)
        )
        if len(X_tr) == 0:
            print(f"  [skip train] TimesNet | {stock} | H={horizon}: no windows")
            continue

        X_t = torch.tensor(X_tr).transpose(1, 2).to(DEVICE)    # (N, n_feat, L)
        y_t = torch.tensor(y_tr).to(DEVICE)

        n_batches = max(1, len(X_tr) // BATCH_SIZE)

        model.train()
        print(f"  TimesNet | {stock} | {len(X_tr)} windows | {epochs} ep")
        t0 = time.time()
        for ep in range(epochs):
            total = 0.0
            for b in range(n_batches):
                s, e = b*BATCH_SIZE, (b+1)*BATCH_SIZE
                xb, yb = X_t[s:e], y_t[s:e]
                pred  = model(xb)
                loss  = loss_fn(pred, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
            if (ep + 1) % 25 == 0 or ep == epochs - 1:
                print(f"    Epoch {ep+1:3d}/{epochs}  loss={total/n_batches:.6f}  "
                      f"[{time.time()-t0:.1f}s]")

    torch.save(model.state_dict(), ckpt)
    print(f"  Saved → {ckpt}")

    model.eval()
    return model


def eval_timesnet(model, stock, horizon):
    n_feat = len(TIMESNET_FEATURES)
    raw_train, raw_test = _load_and_split(stock, TIMESNET_FEATURES)
    scaler       = MinMaxScaler().fit(raw_train)
    test_scaled  = scaler.transform(raw_test)

    X_te, y_te = _create_sequences(
        test_scaled, SEQUENCE_LENGTH, horizon,
        close_idx=TIMESNET_CLOSE_IDX, stride=1,
    )
    if len(X_te) == 0:
        return None

    X_t = torch.tensor(X_te).transpose(1, 2).to(DEVICE)
    model.eval()
    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()
    y_true_flat = y_te.flatten()
    y_pred_flat = y_pred.flatten()

    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    mse = mean_squared_error(y_true_flat,  y_pred_flat)
    r2  = r2_score(y_true_flat,            y_pred_flat)

    def _inv_close(vals):
        dummy = np.zeros((len(vals), n_feat), dtype=np.float32)
        dummy[:, TIMESNET_CLOSE_IDX] = vals
        return scaler.inverse_transform(dummy)[:, TIMESNET_CLOSE_IDX]

    t_raw = _inv_close(y_true_flat)
    p_raw = _inv_close(y_pred_flat)
    mae_r = mean_absolute_error(t_raw, p_raw)
    mse_r = mean_squared_error(t_raw,  p_raw)
    r2_r  = r2_score(t_raw,            p_raw)

    return dict(
        n_test_windows=len(X_te), n_pairs=len(y_true_flat),
        mae=mae, mse=mse, r2=r2,
        mae_raw=mae_r, mse_raw=mse_r, r2_raw=r2_r,
    )


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--models",   nargs="+",
                    default=["Transformer","TimesNet"],
                    choices=["Transformer","TimesNet"])
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS_TO_TRY)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--group",    type=int, choices=[5,25,50], default=5)
    ap.add_argument("--epochs",   type=int, default=100,
                    help="Transformer epochs/stock (default: 100; TimesNet is fixed at 50 per authors)")
    args = ap.parse_args()

    if not os.path.isdir(DATA_DIR) or not os.listdir(DATA_DIR):
        raise SystemExit(f"\n[fatal] FinBERT-integrated data missing at {DATA_DIR}\n"
                         f"        Run FNSPID/sentiment/build_finbert_integrated.py first.\n")

    train_stocks = GROUP_STOCKS[args.group]
    horizons     = sorted(args.horizons)
    results      = []

    print(f"\nGroup-{args.group} | Train on {len(train_stocks)} stocks | Eval on {PRED_STOCKS}")
    t_total = time.time()

    for model_name in args.models:
        print(f"\n{'='*65}\n  MODEL: {model_name}  [Group-{args.group}, FinBERT]\n{'='*65}")
        for horizon in horizons:
            print(f"\n{'-'*40}\n  H = {horizon}\n{'-'*40}")
            if model_name == "Transformer":
                model = train_transformer(train_stocks, horizon,
                                           args.skip_train, args.epochs, args.group)
            else:
                model = train_timesnet(train_stocks, horizon,
                                        args.skip_train, args.group)

            for stock in PRED_STOCKS:
                m = (eval_transformer(model, stock, horizon)
                     if model_name == "Transformer"
                     else eval_timesnet(model, stock, horizon))

                if m is None:
                    print(f"  {stock} H={horizon}: SKIPPED (insufficient test windows)")
                    results.append(dict(
                        group=args.group, sentiment="finbert",
                        model=model_name, stock=stock,
                        requested_horizon=horizon, actual_horizon=horizon, skipped=True,
                        n_test_windows=0, n_pairs=0,
                        mae=None, mse=None, r2=None,
                        mae_raw=None, mse_raw=None, r2_raw=None,
                        normalization="MinMaxScaler",
                    ))
                    continue

                if model_name == "Transformer":
                    mae_sc, mse_sc, r2_sc = m["mae_scaled"], m["mse_scaled"], m["r2_scaled"]
                else:
                    mae_sc, mse_sc, r2_sc = m["mae"], m["mse"], m["r2"]
                mae_r = m["mae_raw"]; mse_r = m["mse_raw"]; r2_r = m["r2_raw"]

                print(f"  {stock:4s} H={horizon:3d} | "
                      f"MAE(scaled)={mae_sc:.6f}  MSE={mse_sc:.6f}  R²={r2_sc:.4f} | "
                      f"MAE(raw $)={mae_r:.4f}  (n={m['n_pairs']})")

                results.append(dict(
                    group=args.group, sentiment="finbert",
                    model=model_name, stock=stock,
                    requested_horizon=horizon, actual_horizon=horizon, skipped=False,
                    n_test_windows=m["n_test_windows"], n_pairs=m["n_pairs"],
                    mae=round(mae_sc, 8), mse=round(mse_sc, 8), r2=round(r2_sc, 6),
                    mae_raw=round(mae_r, 4), mse_raw=round(mse_r, 4), r2_raw=round(r2_r, 6),
                    normalization="MinMaxScaler",
                ))

    # ── Save results ──────────────────────────────────────────────────────────
    df  = pd.DataFrame(results)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(RESULTS_DIR, f"transformer_timesnet_sentiment_g{args.group}_{ts}.csv")
    df.to_csv(out, index=False)
    print(f"\nResults saved → {out}")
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
