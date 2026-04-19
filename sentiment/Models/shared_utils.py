"""
shared_utils.py
===============
Common constants, data loading, sentiment integration, normalization,
sequence building, evaluation metrics, and results helpers shared by
all 8 sentiment models.

Extracted from run_sentiment_all_models.py for modular per-model files.
"""

from __future__ import annotations
import os, math, time, warnings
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

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# DEVICE
# ══════════════════════════════════════════════════════════════════════════════
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════
_HERE       = os.path.dirname(os.path.abspath(__file__))
_SENT_ROOT  = os.path.abspath(os.path.join(_HERE, ".."))
_ROOT       = os.path.abspath(os.path.join(_SENT_ROOT, ".."))

PRICE_DIR   = os.path.join(
    _ROOT, "..", "FNSPID_Financial_News_Dataset",
    "dataset_test", "LSTM-for-Time-Series-Prediction", "data"
)

CHECKPOINT_DIR = os.path.join(_HERE, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Sentiment globals — set by the runner before training
SENT_DIR: Optional[str] = None
SENT_TAG: Optional[str] = None

def set_sentiment_config(tag: str, sent_dir: Optional[str] = None):
    """Set global sentiment source. Called once from the runner."""
    global SENT_DIR, SENT_TAG
    SENT_TAG = tag
    SENT_DIR = sent_dir if sent_dir else os.path.join(_SENT_ROOT, f"{tag}_sentiment_results")
    os.makedirs(SENT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# STOCK LISTS
# ══════════════════════════════════════════════════════════════════════════════
EVAL_STOCKS = ["KO", "AMD", "TSM", "GOOG", "WMT"]

NAMES_5 = ["KO", "AMD", "TSM", "GOOG", "WMT"]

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

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL HYPERPARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
SEQ_LEN         = 50
SPLIT           = 0.85
BATCH_SIZE_REC  = 32    # LSTM/GRU/RNN/CNN — exact author value
BATCH_SIZE      = 64    # Transformer/TimesNet/PatchTST/TFT
HORIZONS_ALL    = [3, 10, 50, 100, 200]
MIN_WIN_MULT    = 2

EPOCHS_RECURRENT    = 20
ROUNDS_RECURRENT    = 3
EPOCHS_TRANSFORMER  = 100
EPOCHS_TIMESNET     = 50
EPOCHS_PATCHTST     = 100
EPOCHS_TFT          = 100

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════
# LSTM/GRU/RNN/CNN — per-window normalised, sentiment raw
REC_PRICE_COLS  = ["Close", "Volume"]
REC_SENT_COL    = "avg_scaled"
REC_ALL_COLS    = REC_PRICE_COLS + [REC_SENT_COL]   # 3 features
REC_NORM_IDX    = {0, 1}

# Transformer — MinMaxScaler on price, sentiment raw appended
TRANS_PRICE_COLS  = ["Volume", "Open", "High", "Low", "Close"]
TRANS_CLOSE_IDX   = 4
TRANS_ALL_COLS    = TRANS_PRICE_COLS + ["avg_scaled"]   # 6

# TimesNet — MinMaxScaler on price, sentiment raw appended
TN_PRICE_COLS   = ["Volume", "Open", "Close"]
TN_CLOSE_IDX    = 2
TN_ALL_COLS     = TN_PRICE_COLS + ["avg_scaled"]       # 4

# PatchTST / TFT — MinMaxScaler on price + RevIN, sentiment raw
PT_PRICE_COLS   = TRANS_PRICE_COLS
PT_CLOSE_IDX    = TRANS_CLOSE_IDX
PT_ALL_COLS     = TRANS_ALL_COLS                        # 6
PT_N_FEAT       = len(PT_ALL_COLS)                      # 6

N_PRICE_FEAT    = 5   # channels 0-4 price; channel 5 sentiment

# Sentiment decay
DECAY_RATE      = 0.05
NEUTRAL_SENT    = 0.5

# ══════════════════════════════════════════════════════════════════════════════
# DATA INTEGRATION
# ══════════════════════════════════════════════════════════════════════════════

def _find_price_csv(stock: str) -> str:
    for v in [stock, stock.upper(), stock.lower()]:
        p = os.path.join(PRICE_DIR, f"{v}.csv")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No price CSV for '{stock}' in {PRICE_DIR}")


def _load_sentiment_daily(ticker: str) -> Optional[pd.DataFrame]:
    path = os.path.join(SENT_DIR, f"{ticker.lower()}_{SENT_TAG}_daily.csv")
    if not os.path.exists(path):
        legacy = os.path.join(SENT_DIR, f"{ticker.lower()}_finbert_daily.csv")
        if os.path.exists(legacy):
            path = legacy
        else:
            return None
    df = pd.read_csv(path, parse_dates=["Date"])
    df["Date"] = (pd.to_datetime(df["Date"], utc=True, errors="coerce")
                  .dt.normalize().dt.tz_localize(None))
    df = df.sort_values("Date").dropna(subset=["Date"]).reset_index(drop=True)
    return df[["Date", "avg_scaled"]].copy()


def _apply_decay(series: pd.Series) -> pd.Series:
    s = series.tolist()
    for i in range(1, len(s)):
        if pd.isna(s[i]):
            j = i - 1
            while j >= 0 and pd.isna(s[j]):
                j -= 1
            gap = i - j
            base = s[j] if j >= 0 and not pd.isna(s[j]) else NEUTRAL_SENT
            s[i] = NEUTRAL_SENT + (base - NEUTRAL_SENT) * math.exp(-DECAY_RATE * gap)
    return pd.Series(s, index=series.index, dtype=float).fillna(NEUTRAL_SENT).clip(0.0, 1.0)


def build_merged_df(stock: str, price_cols: list[str]) -> Optional[pd.DataFrame]:
    """Load OHLCV + sentiment for one stock, merge, fill gaps with decay."""
    try:
        csv_path = _find_price_csv(stock)
    except FileNotFoundError:
        return None

    df_p = pd.read_csv(csv_path)
    df_p.columns = [c.strip() for c in df_p.columns]
    missing = [c for c in price_cols if c not in df_p.columns]
    if missing:
        return None

    if "Date" not in df_p.columns:
        df_p = df_p[price_cols].dropna().reset_index(drop=True)
        df_p["avg_scaled"] = NEUTRAL_SENT
        return df_p

    df_p["Date"] = (pd.to_datetime(df_p["Date"], utc=True, errors="coerce")
                    .dt.normalize().dt.tz_localize(None))
    df_p = df_p.dropna(subset=price_cols + ["Date"]).sort_values("Date").reset_index(drop=True)

    df_s = _load_sentiment_daily(stock)

    if df_s is not None:
        df_m = df_p.merge(df_s, on="Date", how="left")
    else:
        df_m = df_p.copy()
        df_m["avg_scaled"] = float("nan")

    df_m["avg_scaled"] = _apply_decay(df_m["avg_scaled"])
    return df_m[price_cols + ["avg_scaled"]].reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# RECURRENT MODEL DATA HELPERS (LSTM/GRU/RNN/CNN)
# ══════════════════════════════════════════════════════════════════════════════

def norm_windows(windows: np.ndarray) -> np.ndarray:
    """Per-window relative normalisation for Close+Volume; sentiment raw."""
    out = []
    for win in windows:
        nw = []
        for ci in range(win.shape[1]):
            if ci in REC_NORM_IDX:
                w0 = win[0, ci] if win[0, ci] != 0 else 1.0
                nw.append([(float(p) / float(w0)) - 1.0 for p in win[:, ci]])
            else:
                nw.append(win[:, ci].tolist())
        out.append(np.array(nw).T)
    return np.array(out)


def rec_load_train(stock: str):
    df = build_merged_df(stock, REC_PRICE_COLS)
    if df is None:
        raise ValueError(f"{stock}: no data")
    vals = df[REC_ALL_COLS].values.astype(float)
    raw  = vals[:int(len(vals) * SPLIT)]
    tx, ty = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        tx.append(w[:-1])
        ty.append(w[-1, 0])
    if not tx:
        raise ValueError(f"{stock}: no training windows")
    return (torch.tensor(np.array(tx), dtype=torch.float32),
            torch.tensor(np.array(ty), dtype=torch.float32))


def rec_load_test(stock: str):
    df = build_merged_df(stock, REC_PRICE_COLS)
    if df is None:
        raise ValueError(f"{stock}: no data")
    vals = df[REC_ALL_COLS].values.astype(float)
    raw  = vals[int(len(vals) * SPLIT):]
    xw, yw = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        xw.append(w[:-1])
        yw.append(w[-1, 0])
    n = len(xw)
    if n == 0:
        raise ValueError(f"{stock}: no test windows")
    return (np.array(xw, dtype=np.float32),
            np.array(yw, dtype=np.float32), n)


# ══════════════════════════════════════════════════════════════════════════════
# TRANSFORMER / TIMESNET / PATCHTST / TFT DATA HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def pt_load_split(stock: str, price_cols: list[str]):
    """MinMaxScale price on train, append raw sentiment."""
    df = build_merged_df(stock, price_cols)
    if df is None or len(df) < SEQ_LEN + 10:
        raise ValueError(f"{stock}: insufficient data")
    p = df[price_cols].values.astype(float)
    s = df["avg_scaled"].values.astype(float).reshape(-1, 1)
    n  = int(len(p) * SPLIT)
    sc = MinMaxScaler().fit(p[:n])
    train = np.hstack([sc.transform(p[:n]), s[:n]]).astype(np.float32)
    test  = np.hstack([sc.transform(p[n:]), s[n:]]).astype(np.float32)
    return train, test, sc


def make_seqs(data, in_len, out_len, close_idx=None, stride=1):
    """Sliding-window sequence builder."""
    X, y = [], []
    for i in range(0, len(data) - in_len - out_len + 1, stride):
        X.append(data[i:i+in_len])
        future = data[i+in_len:i+in_len+out_len]
        y.append(future[:, close_idx] if close_idx is not None else future)
    return np.array(X, np.float32), np.array(y, np.float32)


def inv_close(sc: MinMaxScaler, vals: np.ndarray, n_price: int, ci: int) -> np.ndarray:
    d = np.zeros((len(vals), n_price), np.float32)
    d[:, ci] = vals
    return sc.inverse_transform(d)[:, ci]


# ══════════════════════════════════════════════════════════════════════════════
# ROLLOUT (for recurrent models - autoregressive multi-step)
# ══════════════════════════════════════════════════════════════════════════════

def rollout_rec(model: nn.Module, x_windows: np.ndarray, H: int) -> np.ndarray:
    """Batched autoregressive rollout. Updates Close only; Volume+sentiment carry forward."""
    model.eval()
    starts = list(range(0, len(x_windows), H))
    frames = torch.tensor(x_windows[starts], dtype=torch.float32, device=DEVICE)
    preds  = []
    with torch.no_grad():
        for _ in range(H):
            p = model(frames).squeeze(-1).cpu().numpy()
            preds.append(p)
            new_step          = frames[:, -1:, :].clone()
            new_step[:, 0, 0] = torch.tensor(p, device=DEVICE)
            frames = torch.cat([frames[:, 1:, :], new_step], dim=1)
    return np.array(preds).T.flatten()


def resolve_horizon(n_windows: int, H: int):
    if n_windows >= MIN_WIN_MULT * H:
        return H, False, ""
    for h in sorted([x for x in HORIZONS_ALL if x < H], reverse=True):
        if n_windows >= MIN_WIN_MULT * h:
            return h, True, f"{n_windows} windows -> fallback {H}->{h}"
    return 3, True, f"{n_windows} windows -> forced fallback to 3"


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def eval_recurrent(model, stock, H, xw, yw, n_windows):
    actual_h, fb, reason = resolve_horizon(n_windows, H)
    preds = rollout_rec(model, xw, actual_h)
    n = min(len(preds), len(yw))
    p, t = preds[:n], yw[:n]
    return dict(
        actual_horizon=actual_h, fallback=fb, fallback_reason=reason,
        n_windows=n_windows, n_pairs=n,
        mae=float(mean_absolute_error(t, p)),
        mse=float(mean_squared_error(t, p)),
        r2=float(r2_score(t, p)) if n > 1 else float("nan"),
        mae_raw=None, mse_raw=None, r2_raw=None,
    )


def eval_direct(model, stock, horizon, price_cols, close_idx, channels_first=False):
    """Evaluate models that predict H steps directly (Transformer, TimesNet, PatchTST, TFT)."""
    try:
        _, te, sc = pt_load_split(stock, price_cols)
    except Exception:
        return None
    X, y = make_seqs(te, SEQ_LEN, horizon, close_idx=close_idx, stride=1)
    if len(X) == 0:
        return None
    model.eval()
    Xt = torch.tensor(X)
    if channels_first:
        Xt = Xt.transpose(1, 2)
    with torch.no_grad():
        pred = model(Xt.to(DEVICE)).cpu().numpy()
    Pc = pred.flatten()
    Tc = y.flatten()
    n_p = len(price_cols)
    Tr = inv_close(sc, Tc, n_p, close_idx)
    Pr = inv_close(sc, np.clip(Pc, 0, 1), n_p, close_idx)
    return dict(
        n_windows=len(X), n_pairs=len(Pc),
        mae=mean_absolute_error(Tc, Pc),
        mse=mean_squared_error(Tc, Pc),
        r2=r2_score(Tc, Pc) if len(Tc) > 1 else float("nan"),
        mae_raw=mean_absolute_error(Tr, Pr),
        mse_raw=mean_squared_error(Tr, Pr),
        r2_raw=r2_score(Tr, Pr) if len(Tr) > 1 else float("nan"),
    )


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS FORMATTING
# ══════════════════════════════════════════════════════════════════════════════

def make_row(group, model_name, stock, req_H, norm, m,
             actual_H=None, fb=False, reason=""):
    base = dict(group=group, model=model_name, stock=stock,
                requested_horizon=req_H,
                actual_horizon=actual_H or req_H,
                fallback=fb, fallback_reason=reason,
                normalization=norm,
                sentiment=f"{SENT_TAG}_avg_scaled" if SENT_TAG else "finbert_avg_scaled")
    if m is None:
        return {**base, **dict(n_windows=0, n_pairs=0,
                mae=None, mse=None, r2=None,
                mae_raw=None, mse_raw=None, r2_raw=None)}
    return {**base, **dict(
            n_windows=m["n_windows"], n_pairs=m["n_pairs"],
            mae=round(m["mae"], 8), mse=round(m["mse"], 8),
            r2=round(m["r2"], 6) if not (isinstance(m["r2"], float) and math.isnan(m["r2"])) else None,
            mae_raw=round(m["mae_raw"], 4) if m.get("mae_raw") is not None else None,
            mse_raw=round(m["mse_raw"], 4) if m.get("mse_raw") is not None else None,
            r2_raw=round(m["r2_raw"], 6) if m.get("r2_raw") is not None else None)}


def print_result(mname, stock, H, m, fb_str=""):
    if m is None:
        print(f"  {stock} H={H:>3d}: SKIPPED {fb_str}")
        return
    raw = f"  MAE($)={m['mae_raw']:.3f}" if m.get("mae_raw") is not None else ""
    print(f"  {stock} H={H:>3d}: MAE={m['mae']:.5f}  MSE={m['mse']:.6f}"
          f"  R2={m['r2']:+.3f}{raw}  (n={m['n_pairs']}){fb_str}")
