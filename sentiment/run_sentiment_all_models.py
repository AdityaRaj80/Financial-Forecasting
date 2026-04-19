"""
run_sentiment_all_models.py
===========================
Trains and evaluates 8 models with LLM-derived sentiment scores as a drop-in
replacement for the authors' GPT-3.5 sentiment (apple-to-apple comparison).

Supports three sentiment sources (use --sentiment_tag):
  finbert        ProsusAI/finbert                              (default)
  finbert_tone   yiyanghkust/finbert-tone
  financialbert  ahmedrachid/FinancialBERT-Sentiment-Analysis

Models:  LSTM · GRU · RNN · CNN · Transformer · TimesNet · PatchTST · TFT
Groups:  G5 · G25 · G50  (training stock sets)
Eval:    KO · AMD · TSM · GOOG · WMT  (same 5 as original FNSPID paper)
Horizons: 3 · 10 · 50 · 100 · 200

Sentiment source (auto-resolved from --sentiment_tag, or override with --sentiment_dir)
  Default layout: sentiment/{tag}_sentiment_results/{ticker}_{tag}_daily.csv
  Column used:    avg_scaled  ∈ [0, 1]   (neutral=0.5, positive→1, negative→0)

Feature sets
  LSTM/GRU/RNN/CNN  [Close, Volume, avg_scaled]                   3 features
  Transformer       [Volume, Open, High, Low, Close, avg_scaled]  6 features
  TimesNet          [Volume, Open, Close, avg_scaled]              4 features
  PatchTST / TFT    [Volume, Open, High, Low, Close, avg_scaled]  6 features

Normalization (preserves apple-to-apple with FNSPID)
  LSTM/GRU/RNN/CNN  Per-window relative for Close+Volume; sentiment raw [0,1]
  Transformer       MinMaxScaler on price features; sentiment appended raw
  TimesNet          MinMaxScaler on price features; sentiment appended raw
  PatchTST / TFT    MinMaxScaler on price + RevIN inside model; sentiment raw

Usage
  # Default (FinBERT)
  python run_sentiment_all_models.py --group 5

  # FinBERT-Tone
  python run_sentiment_all_models.py --group 5 --sentiment_tag finbert_tone

  # FinancialBERT
  python run_sentiment_all_models.py --group 25 --sentiment_tag financialbert

  # Custom sentiment directory
  python run_sentiment_all_models.py --group 50 --sentiment_dir /path/to/dir --sentiment_tag mytag

  # Other options
  python run_sentiment_all_models.py --group 25 --models LSTM GRU RNN CNN
  python run_sentiment_all_models.py --group 50 --skip-train
  python run_sentiment_all_models.py --group 5 --models Transformer TimesNet
  python run_sentiment_all_models.py --group 5 --models PatchTST TFT --horizons 3 10
"""

from __future__ import annotations
import os, sys, time, argparse, warnings, math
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
    _gpu = torch.cuda.get_device_properties(0)
    print(f"GPU : {_gpu.name}  ({_gpu.total_memory / 1024**3:.1f} GB VRAM)")
else:
    print("Running on CPU (no CUDA device found)")

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════
_HERE       = os.path.dirname(os.path.abspath(__file__))
_ROOT       = os.path.abspath(os.path.join(_HERE, ".."))

PRICE_DIR   = os.path.join(
    _ROOT, "..", "FNSPID_Financial_News_Dataset",
    "dataset_test", "LSTM-for-Time-Series-Prediction", "data"
)
# Sentiment directory and tag are resolved at runtime from CLI args.
# These module-level names are set inside main() after arg parsing.
SENT_DIR    = None   # resolved in main()
SENT_TAG    = None   # resolved in main() — used to build daily CSV filenames
MODEL_DIR   = os.path.join(_HERE, "saved_models_sentiment")
RESULTS_DIR = os.path.join(_HERE, "results_sentiment")
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Valid sentiment tags (must match run_llm_sentiment.py MODEL_REGISTRY keys)
_VALID_TAGS = ("finbert", "finbert_tone", "financialbert")

def _default_sent_dir(tag: str) -> str:
    """Return the default sentiment-results directory for the given tag."""
    return os.path.join(_HERE, f"{tag}_sentiment_results")

# ══════════════════════════════════════════════════════════════════════════════
# STOCK LISTS  (identical to all existing BaselinesExtended scripts)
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
SEQ_LEN       = 50
SPLIT         = 0.85
# Authors use batch=32 for recurrent models; Transformer/TimesNet/PatchTST/TFT
# use 64 (larger batches stabilise the deeper architectures).
BATCH_SIZE_REC  = 32   # LSTM/GRU/RNN/CNN  — exact author value
BATCH_SIZE      = 64   # Transformer/TimesNet/PatchTST/TFT
HORIZONS_ALL  = [3, 10, 50, 100, 200]
MIN_WIN_MULT  = 2          # fallback: need >= 2×H test windows

# Per-model epochs (mirrors original FNSPID paper)
EPOCHS_RECURRENT    = 20   # × 3 rounds
ROUNDS_RECURRENT    = 3
EPOCHS_TRANSFORMER  = 100
EPOCHS_TIMESNET     = 50
EPOCHS_PATCHTST     = 100
EPOCHS_TFT          = 100

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════
# LSTM/GRU/RNN/CNN  ── per-window normalised, sentiment raw
REC_PRICE_COLS  = ["Close", "Volume"]          # indices 0,1 → normalised
REC_SENT_COL    = "avg_scaled"                 # index 2    → kept raw
REC_ALL_COLS    = REC_PRICE_COLS + [REC_SENT_COL]   # 3 features
REC_NORM_IDX    = {0, 1}                       # normalise only these

# Transformer  ── MinMaxScaler on price, sentiment raw appended
TRANS_PRICE_COLS  = ["Volume", "Open", "High", "Low", "Close"]
TRANS_CLOSE_IDX   = 4      # Close index in price cols (stays the same when sent appended at end)
TRANS_ALL_COLS    = TRANS_PRICE_COLS + ["avg_scaled"]   # 6

# TimesNet  ── MinMaxScaler on price, sentiment raw appended
TN_PRICE_COLS   = ["Volume", "Open", "Close"]
TN_CLOSE_IDX    = 2
TN_ALL_COLS     = TN_PRICE_COLS + ["avg_scaled"]       # 4

# PatchTST / TFT  ── MinMaxScaler on price + RevIN, sentiment raw
PT_PRICE_COLS   = TRANS_PRICE_COLS
PT_CLOSE_IDX    = TRANS_CLOSE_IDX
PT_ALL_COLS     = TRANS_ALL_COLS                        # 6
PT_N_FEAT       = len(PT_ALL_COLS)                      # 6

# Sentiment decay (mirrors FNSPID price_news_integrate.py)
DECAY_RATE      = 0.05
NEUTRAL_SENT    = 0.5      # our [0,1] neutral (authors used 3 in [1,5])


# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1 ─ DATA INTEGRATION
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _find_price_csv(stock: str) -> str:
    for v in [stock, stock.upper(), stock.lower()]:
        p = os.path.join(PRICE_DIR, f"{v}.csv")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No price CSV for '{stock}' in {PRICE_DIR}")


def _load_sentiment_daily(ticker: str) -> Optional[pd.DataFrame]:
    """Return DataFrame with columns [Date, avg_scaled], or None if missing.
    Resolves the daily CSV filename using the global SENT_TAG."""
    path = os.path.join(SENT_DIR, f"{ticker.lower()}_{SENT_TAG}_daily.csv")
    if not os.path.exists(path):
        # Graceful fallback: also try the legacy _finbert_daily.csv naming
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
    """
    Exponential decay toward NEUTRAL_SENT for NaN (no-news) dates.
    Mirrors FNSPID's price_news_integrate.py decay formula:
        s_t = NEUTRAL + (s_last - NEUTRAL) * exp(-DECAY_RATE * gap_days)
    """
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
    """
    Load OHLCV + FinBERT sentiment for one stock, merge on Date,
    fill gaps with exponential decay, return DataFrame with columns
    [*price_cols, 'avg_scaled'].

    Returns None if the price CSV is missing.
    """
    try:
        csv_path = _find_price_csv(stock)
    except FileNotFoundError:
        return None

    df_p = pd.read_csv(csv_path)
    df_p.columns = [c.strip() for c in df_p.columns]
    missing = [c for c in price_cols if c not in df_p.columns]
    if missing:
        return None

    # If no Date column, fall back to neutral sentiment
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
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2 ─ LSTM / GRU / RNN / CNN  (PyTorch, mirrors FNSPID Keras exactly)
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

class _RecurrentModel(nn.Module):
    """4-layer stacked recurrent model — exact FNSPID architecture, 3 features."""
    def __init__(self, cell: str = "LSTM", n_feat: int = 3):
        super().__init__()
        Cell = {"LSTM": nn.LSTM, "GRU": nn.GRU, "RNN": nn.RNN}[cell]
        self.r1   = Cell(n_feat, 100, batch_first=True)
        self.d1   = nn.Dropout(0.2)
        self.r2   = Cell(100, 100, batch_first=True)
        self.r3   = Cell(100, 100, batch_first=True)
        self.r4   = Cell(100, 100, batch_first=True)
        self.d2   = nn.Dropout(0.2)
        self.fc   = nn.Linear(100, 1)

    def forward(self, x):              # x: (B, 49, n_feat)
        o, _ = self.r1(x)
        o    = self.d1(o)
        o, _ = self.r2(o)
        o, _ = self.r3(o)
        o, _ = self.r4(o)
        return self.fc(self.d2(o[:, -1, :]))


class _CNNModel(nn.Module):
    """3-layer causal Conv1D — FNSPID architecture, 3 features."""
    def __init__(self, n_feat: int = 3):
        super().__init__()
        self.c1   = nn.Conv1d(n_feat, 64,  3, padding=1)
        self.c2   = nn.Conv1d(64,     64,  3, padding=1)
        self.c3   = nn.Conv1d(64,     128, 3, padding=1)
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.fc1  = nn.Linear(128, 64)
        self.drop = nn.Dropout(0.2)
        self.fc2  = nn.Linear(64, 1)

    def forward(self, x):              # x: (B, 49, n_feat)
        x = x.permute(0, 2, 1)        # → (B, n_feat, 49)
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        x = self.gap(x).squeeze(-1)
        return self.fc2(self.drop(F.relu(self.fc1(x))))


def _build_recurrent(name: str) -> nn.Module:
    n = len(REC_ALL_COLS)
    m = _CNNModel(n) if name == "CNN" else _RecurrentModel(name, n)
    return m.to(DEVICE)


# ── Per-window normalization (price only; sentiment kept raw) ─────────────────

def _norm_windows(windows: np.ndarray) -> np.ndarray:
    """
    windows : (N, SEQ_LEN, 3)  — [Close, Volume, avg_scaled]
    Normalise Close (col 0) and Volume (col 1) per-window.
    avg_scaled (col 2) is kept as-is.
    Mirrors FNSPID's normalise_selected_columns() exactly.
    """
    out = []
    for win in windows:
        nw = []
        for ci in range(win.shape[1]):
            if ci in REC_NORM_IDX:           # Close or Volume → relative normalise
                w0 = win[0, ci] if win[0, ci] != 0 else 1.0
                nw.append([(float(p) / float(w0)) - 1.0 for p in win[:, ci]])
            else:                            # sentiment → pass through
                nw.append(win[:, ci].tolist())
        out.append(np.array(nw).T)
    return np.array(out)


# ── Recurrent data loading ────────────────────────────────────────────────────

def _rec_load_train(stock: str) -> tuple[torch.Tensor, torch.Tensor]:
    df = build_merged_df(stock, REC_PRICE_COLS)
    if df is None:
        raise ValueError(f"{stock}: no data")
    vals = df[REC_ALL_COLS].values.astype(float)
    raw  = vals[:int(len(vals) * SPLIT)]
    tx, ty = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = _norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        tx.append(w[:-1])     # (49, 3)
        ty.append(w[-1, 0])   # Close at last step
    if not tx:
        raise ValueError(f"{stock}: no training windows")
    return (torch.tensor(np.array(tx), dtype=torch.float32),
            torch.tensor(np.array(ty), dtype=torch.float32))


def _rec_load_test(stock: str) -> tuple[np.ndarray, np.ndarray, int]:
    df = build_merged_df(stock, REC_PRICE_COLS)
    if df is None:
        raise ValueError(f"{stock}: no data")
    vals = df[REC_ALL_COLS].values.astype(float)
    raw  = vals[int(len(vals) * SPLIT):]
    xw, yw = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = _norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        xw.append(w[:-1])
        yw.append(w[-1, 0])
    n = len(xw)
    if n == 0:
        raise ValueError(f"{stock}: no test windows")
    return (np.array(xw, dtype=np.float32),
            np.array(yw, dtype=np.float32),
            n)


# ── Recurrent training ────────────────────────────────────────────────────────

def _train_one_stock_rec(model, tx, ty, opt, crit, scaler_amp):
    ds = TensorDataset(tx, ty.unsqueeze(-1))
    dl = DataLoader(ds, BATCH_SIZE_REC, shuffle=True,   # 32 — exact author value
                    pin_memory=USE_AMP, num_workers=0)
    model.train()
    for _ in range(EPOCHS_RECURRENT):
        for xb, yb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                loss = crit(model(xb), yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(opt)
            scaler_amp.update()



def train_recurrent(
    name: str,
    train_stocks: list[str],
    group: int,
    skip_train: bool,
) -> nn.Module:
    ckpt  = os.path.join(MODEL_DIR, f"{name}_sentiment_{SENT_TAG}_g{group}.pt")
    model = _build_recurrent(name)
    opt   = optim.Adam(model.parameters(), lr=1e-3)
    crit  = nn.MSELoss()
    amp_s = torch.amp.GradScaler(enabled=USE_AMP)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] {name} G{group}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  {name} G{group} | {n_params:,} params | "
          f"{ROUNDS_RECURRENT}R × {EPOCHS_RECURRENT}ep")

    for rnd in range(ROUNDS_RECURRENT):
        t0 = time.time()
        print(f"  Round {rnd+1}/{ROUNDS_RECURRENT}", end="", flush=True)
        for s in train_stocks:
            try:
                tx, ty = _rec_load_train(s)
                _train_one_stock_rec(model, tx, ty, opt, crit, amp_s)
                print(f" {s}✓", end="", flush=True)
            except Exception:
                print(f" {s}✗", end="", flush=True)
        print(f"  [{time.time()-t0:.0f}s]")

    torch.save(model.state_dict(), ckpt)
    print(f"  Saved → {os.path.basename(ckpt)}")
    model.eval()
    return model


# ── Recurrent rollout + eval ──────────────────────────────────────────────────

def _rollout_rec(model: nn.Module, x_windows: np.ndarray, H: int) -> np.ndarray:
    """
    Batched predict_sequences_multiple_modified for 3-feature sentiment input.
    Autoregression updates Close (col 0) only; Volume (col 1) and sentiment
    (col 2) are carried forward from the last observed step — identical to
    what FNSPID does for [Close, Volume] nonsentiment rollout.
    """
    model.eval()
    starts = list(range(0, len(x_windows), H))
    frames = torch.tensor(x_windows[starts], dtype=torch.float32, device=DEVICE)
    preds  = []
    with torch.no_grad():
        for _ in range(H):
            p = model(frames).squeeze(-1).cpu().numpy()
            preds.append(p)
            new_step           = frames[:, -1:, :].clone()   # carry last step
            new_step[:, 0, 0]  = torch.tensor(p, device=DEVICE)  # update Close only
            frames = torch.cat([frames[:, 1:, :], new_step], dim=1)
    return np.array(preds).T.flatten()


def _resolve_horizon(n_windows: int, H: int) -> tuple[int, bool, str]:
    if n_windows >= MIN_WIN_MULT * H:
        return H, False, ""
    for h in sorted([x for x in HORIZONS_ALL if x < H], reverse=True):
        if n_windows >= MIN_WIN_MULT * h:
            return h, True, f"{n_windows} windows → fallback {H}→{h}"
    return 3, True, f"{n_windows} windows → forced fallback to 3"


def eval_recurrent(
    model: nn.Module,
    stock: str,
    H: int,
    xw: np.ndarray,
    yw: np.ndarray,
    n_windows: int,
) -> dict:
    actual_h, fb, reason = _resolve_horizon(n_windows, H)
    preds = _rollout_rec(model, xw, actual_h)
    n  = min(len(preds), len(yw))
    p, t = preds[:n], yw[:n]
    return dict(
        actual_horizon=actual_h, fallback=fb, fallback_reason=reason,
        n_windows=n_windows, n_pairs=n,
        mae=float(mean_absolute_error(t, p)),
        mse=float(mean_squared_error(t, p)),
        r2=float(r2_score(t, p)) if n > 1 else float("nan"),
        mae_raw=None, mse_raw=None, r2_raw=None,
    )


# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3 ─ TST TRANSFORMER  (FNSPID replica, 6 features)
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
# All TST sub-classes are verbatim copies from run_transformer_timesnet.py;
# only d_input changes 5 → 6.

def _reg_PE(length: int, d_model: int, period: int = 24) -> torch.Tensor:
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    return torch.sin(pos * 2 * math.pi / period).repeat(1, d_model)


def _local_mask(sz: int, attn_sz: int, device) -> torch.BoolTensor:
    i, j = np.indices((sz, sz))
    return torch.BoolTensor(np.abs(i - j) > attn_sz).to(device)


class _MHA(nn.Module):
    def __init__(self, d, q, v, h, attn_size=None):
        super().__init__()
        self._h = h; self._as = attn_size
        self.Wq = nn.Linear(d, q*h); self.Wk = nn.Linear(d, q*h)
        self.Wv = nn.Linear(d, v*h); self.Wo = nn.Linear(h*v, d)

    def forward(self, q, k, v, mask=None):
        K = q.shape[1]
        Q = torch.cat(self.Wq(q).chunk(self._h, -1), 0)
        K_ = torch.cat(self.Wk(k).chunk(self._h, -1), 0)
        V = torch.cat(self.Wv(v).chunk(self._h, -1), 0)
        sc = torch.bmm(Q, K_.transpose(1, 2)) / math.sqrt(K)
        if self._as is not None:
            sc = sc.masked_fill(_local_mask(K, self._as, sc.device), float("-inf"))
        if mask == "subsequent":
            fm = torch.triu(torch.ones(K, K), diagonal=1).bool().to(sc.device)
            sc = sc.masked_fill(fm, float("-inf"))
        sc = F.softmax(sc, -1)
        return self.Wo(torch.cat(torch.bmm(sc, V).chunk(self._h, 0), -1))


class _PFF(nn.Module):
    def __init__(self, d, df=2048):
        super().__init__()
        self.l1 = nn.Linear(d, df); self.l2 = nn.Linear(df, d)
    def forward(self, x): return self.l2(F.relu(self.l1(x)))


class _TSTEncoder(nn.Module):
    def __init__(self, d, q, v, h, as_=None, dp=0.3):
        super().__init__()
        self.sa = _MHA(d, q, v, h, as_); self.ff = _PFF(d)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.dp = nn.Dropout(dp)
    def forward(self, x):
        x = self.n1(x + self.dp(self.sa(x, x, x)))
        return self.n2(x + self.dp(self.ff(x)))


class _TSTDecoder(nn.Module):
    def __init__(self, d, q, v, h, as_=None, dp=0.3):
        super().__init__()
        self.sa  = _MHA(d, q, v, h, as_); self.ca = _MHA(d, q, v, h, as_)
        self.ff  = _PFF(d)
        self.n1  = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.n3 = nn.LayerNorm(d)
        self.dp  = nn.Dropout(dp)
    def forward(self, x, mem):
        x = self.n1(x + self.dp(self.sa(x, x, x, mask="subsequent")))
        x = self.n2(x + self.dp(self.ca(x, mem, mem)))
        return self.n3(x + self.dp(self.ff(x)))


class FNSPIDTransformer(nn.Module):
    """
    FNSPID TST Transformer — 6 features (5 price + sentiment) → predicts Close only.

    FIX v2 (was: d_output = H × 6, predicting ALL features)
    ─────────────────────────────────────────────────────────
    Root cause of high Transformer error:
      • Old code set d_output = H × n_feat = H × 6 and trained with stride=H.
        For H=200 that gives only ~(len_train-250)/200 ≈ 10 training windows
        per stock — far too few to learn meaningful representations.
      • The H×6 output forces the model to predict Volume, Open, High, Low AND
        sentiment as well as Close; noise from irrelevant features pollutes the
        Close gradient.
    Fix:
      • d_output = H  (predict Close only).
      • Training uses stride=1  (same as TimesNet/PatchTST/TFT) giving ~100×
        more windows per stock.
      • Optimizer changed from SGD → Adam (faster convergence, especially for
        large H where the gradient signal is weak).
    """
    def __init__(self, d_input, d_model, d_output, q=8, v=8, h=8, N=4,
                 attn_size=50, dropout=0.1):
        super().__init__()
        self._dm = d_model
        self.enc = nn.ModuleList([_TSTEncoder(d_model,q,v,h,attn_size,dropout) for _ in range(N)])
        self.dec = nn.ModuleList([_TSTDecoder(d_model,q,v,h,attn_size,dropout) for _ in range(N)])
        self.emb = nn.Linear(d_input, d_model)
        self.lin = nn.Linear(d_model, d_output)   # d_output = H (Close only)

    def forward(self, x):              # x: (B, 50, d_input)
        K   = x.shape[1]
        pe  = _reg_PE(K, self._dm).to(x.device)
        enc = self.emb(x) + pe
        for layer in self.enc:
            enc = layer(enc)
        dec = enc + pe
        for layer in self.dec:
            dec = layer(dec, enc)
        return torch.sigmoid(self.lin(dec))[:, -1, :]   # (B, H)  — Close only


# ── Transformer data / training / eval ───────────────────────────────────────

def _pt_load_split(stock: str, price_cols: list[str]) -> tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    MinMaxScale price features on train, append raw sentiment.
    Returns train_data, test_data  with shape (N, n_price+1).
    """
    df = build_merged_df(stock, price_cols)
    if df is None or len(df) < SEQ_LEN + 10:
        raise ValueError(f"{stock}: insufficient data")
    p = df[price_cols].values.astype(float)
    s = df["avg_scaled"].values.astype(float).reshape(-1, 1)
    n  = int(len(p) * SPLIT)
    sc = MinMaxScaler().fit(p[:n])
    train = np.hstack([sc.transform(p[:n]), s[:n]]).astype(np.float32)
    test  = np.hstack([sc.transform(p[n:]),  s[n:]]).astype(np.float32)
    return train, test, sc


def _make_seqs(data, in_len, out_len, close_idx=None, stride=1):
    """Sliding-window sequence builder."""
    X, y = [], []
    for i in range(0, len(data) - in_len - out_len + 1, stride):
        X.append(data[i:i+in_len])
        future = data[i+in_len:i+in_len+out_len]
        y.append(future[:, close_idx] if close_idx is not None else future)
    return np.array(X, np.float32), np.array(y, np.float32)


def _inv_close(sc: MinMaxScaler, vals: np.ndarray, n_price: int, ci: int) -> np.ndarray:
    d = np.zeros((len(vals), n_price), np.float32)
    d[:, ci] = vals
    return sc.inverse_transform(d)[:, ci]


def train_transformer(
    train_stocks: list[str],
    group: int,
    horizon: int,
    skip_train: bool,
) -> FNSPIDTransformer:
    """
    Train FNSPID Transformer (v2) — Close-only prediction, stride=1, Adam.

    Changes vs v1
    ─────────────
    • d_output = horizon  (predict Close only; was horizon × 6)
    • stride = 1          (overlapping windows; was stride=horizon → ~10 windows)
    • Adam(lr=1e-3)       (was SGD; Adam converges faster for deep architectures)
    • y target = Close column only  (was all 6 features)
    • shuffle=True in DataLoader    (was False)
    """
    n_feat   = len(TRANS_ALL_COLS)                    # 6 input features
    d_output = horizon                                # Close only  ← FIX
    ckpt     = os.path.join(MODEL_DIR, f"Transformer_v2_sentiment_{SENT_TAG}_g{group}_H{horizon}.pt")

    model = FNSPIDTransformer(n_feat, 32, d_output, q=8, v=8, h=8,
                              N=4, attn_size=50, dropout=0.1).to(DEVICE)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] Transformer v2 G{group} H={horizon}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval(); return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    opt   = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)   # ← FIX: Adam
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_TRANSFORMER, eta_min=1e-5)
    crit  = nn.MSELoss()
    amp_s = torch.amp.GradScaler(enabled=USE_AMP)

    for stock in train_stocks:
        try:
            tr, _, _ = _pt_load_split(stock, TRANS_PRICE_COLS)
        except Exception:
            continue
        # stride=1: same as TimesNet/PatchTST → ~100× more windows than stride=H  ← FIX
        X, y = _make_seqs(tr, SEQ_LEN, horizon, close_idx=TRANS_CLOSE_IDX, stride=1)
        if len(X) == 0:
            continue
        Xt = torch.tensor(X)   # CPU, moved in loop
        yt = torch.tensor(y)   # (N, H) Close only  ← FIX
        ds = TensorDataset(Xt, yt)
        dl = DataLoader(ds, BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=USE_AMP)
        t0 = time.time()
        print(f"  Transformer v2 H={horizon} | {stock} | {len(X)} windows | {EPOCHS_TRANSFORMER}ep")
        for ep in range(EPOCHS_TRANSFORMER):
            model.train()
            for xb, yb in dl:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    pred = model(xb)                  # (B, H) Close only
                    loss = crit(pred, yb)
                amp_s.scale(loss).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp_s.step(opt); amp_s.update()
            sched.step()
            if (ep+1) % 25 == 0 or ep == EPOCHS_TRANSFORMER-1:
                lr_now = sched.get_last_lr()[0]
                print(f"    ep {ep+1}/{EPOCHS_TRANSFORMER}  lr={lr_now:.1e}  [{time.time()-t0:.0f}s]")
        torch.save(model.state_dict(), ckpt)

    model.eval(); return model


def eval_transformer(model: FNSPIDTransformer, stock: str, horizon: int) -> Optional[dict]:
    """
    Evaluate Transformer v2 — Close-only output, stride=1 (overlapping windows).
    """
    try:
        tr, te, sc = _pt_load_split(stock, TRANS_PRICE_COLS)
    except Exception:
        return None
    # stride=1, Close target  ← FIX (was stride=horizon, all-feature target)
    X, y = _make_seqs(te, SEQ_LEN, horizon, close_idx=TRANS_CLOSE_IDX, stride=1)
    if len(X) == 0:
        return None
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X).to(DEVICE)).cpu().numpy()   # (N, H)
    Pc = pred.flatten()
    Tc = y.flatten()
    mae = mean_absolute_error(Tc, Pc); mse = mean_squared_error(Tc, Pc)
    r2  = r2_score(Tc, Pc) if len(Tc) > 1 else float("nan")
    n_p = len(TRANS_PRICE_COLS)
    Tr  = _inv_close(sc, Tc, n_p, TRANS_CLOSE_IDX)
    Pr  = _inv_close(sc, np.clip(Pc, 0.0, 1.0), n_p, TRANS_CLOSE_IDX)
    return dict(n_windows=len(X), n_pairs=len(Pc),
                mae=mae, mse=mse, r2=r2,
                mae_raw=mean_absolute_error(Tr, Pr),
                mse_raw=mean_squared_error(Tr, Pr),
                r2_raw=r2_score(Tr, Pr))


# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4 ─ TIMESNET  (4-layer 1D CNN, FNSPID replica, 4 features)
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

class FNSPIDTimesNet(nn.Module):
    """
    FNSPID 'TimesNet' 4-layer 1D CNN — 4 features [Volume, Open, Close, sent].
    Input: (B, 4, 50)  channels-first.
    Output: (B, H)
    """
    def __init__(self, n_feat: int, horizon: int):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(n_feat if i == 0 else 64, 64, 3, padding=1)
            for i in range(4)
        ])
        self.flat  = nn.Flatten()
        self.fc    = nn.Linear(64 * SEQ_LEN, horizon)

    def forward(self, x):              # x: (B, 4, 50)
        for c in self.convs:
            x = F.relu(c(x))
        return self.fc(self.flat(x))


def train_timesnet(
    train_stocks: list[str],
    group: int,
    horizon: int,
    skip_train: bool,
) -> FNSPIDTimesNet:
    n_feat = len(TN_ALL_COLS)
    ckpt   = os.path.join(MODEL_DIR, f"TimesNet_sentiment_{SENT_TAG}_g{group}_H{horizon}.pt")
    model  = FNSPIDTimesNet(n_feat, horizon).to(DEVICE)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] TimesNet G{group} H={horizon}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval(); return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    opt  = optim.Adam(model.parameters(), lr=0.001)
    crit = nn.MSELoss()

    for stock in train_stocks:
        try:
            tr, _, _ = _pt_load_split(stock, TN_PRICE_COLS)
        except Exception:
            continue
        X, y = _make_seqs(tr, SEQ_LEN, horizon, close_idx=TN_CLOSE_IDX, stride=1)
        if len(X) == 0:
            continue
        Xt = torch.tensor(X).transpose(1, 2).to(DEVICE)  # channels-first
        yt = torch.tensor(y).to(DEVICE)
        n_batches = max(1, len(Xt) // BATCH_SIZE)
        t0 = time.time()
        print(f"  TimesNet H={horizon} | {stock} | {len(X)} windows | {EPOCHS_TIMESNET}ep")
        model.train()
        for ep in range(EPOCHS_TIMESNET):
            for b in range(n_batches):
                s, e = b*BATCH_SIZE, (b+1)*BATCH_SIZE
                pred = model(Xt[s:e])
                loss = crit(pred, yt[s:e])
                opt.zero_grad(); loss.backward(); opt.step()
            if (ep+1) % 25 == 0 or ep == EPOCHS_TIMESNET-1:
                print(f"    ep {ep+1}/{EPOCHS_TIMESNET}  [{time.time()-t0:.0f}s]")
        torch.save(model.state_dict(), ckpt)

    model.eval(); return model


def eval_timesnet(model: FNSPIDTimesNet, stock: str, horizon: int) -> Optional[dict]:
    try:
        _, te, sc = _pt_load_split(stock, TN_PRICE_COLS)
    except Exception:
        return None
    X, y = _make_seqs(te, SEQ_LEN, horizon, close_idx=TN_CLOSE_IDX, stride=1)
    if len(X) == 0:
        return None
    Xt = torch.tensor(X).transpose(1, 2).to(DEVICE)
    model.eval()
    with torch.no_grad():
        pred = model(Xt).cpu().numpy()
    Pc = pred.flatten(); Tc = y.flatten()
    n_p = len(TN_PRICE_COLS)
    Tr  = _inv_close(sc, Tc, n_p, TN_CLOSE_IDX)
    Pr  = _inv_close(sc, Pc, n_p, TN_CLOSE_IDX)
    return dict(n_windows=len(X), n_pairs=len(Pc),
                mae=mean_absolute_error(Tc, Pc),
                mse=mean_squared_error(Tc, Pc),
                r2=r2_score(Tc, Pc),
                mae_raw=mean_absolute_error(Tr, Pr),
                mse_raw=mean_squared_error(Tr, Pr),
                r2_raw=r2_score(Tr, Pr))


# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5 ─ PartialRevIN + PatchTST v3 + TFT v3
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
#
# KEY FIXES vs previous version
# ──────────────────────────────
# FIX-A  RevIN was normalising the sentiment channel (index 5), causing
#        instability when a 50-day window has near-constant sentiment (std≈0).
#        With G50 sequential training the affine gamma/beta parameters were
#        driven to extreme values, producing predictions far outside [0,1] for
#        evaluation stocks.
#        → Replaced with PartialRevIN: normalises only the 5 price channels;
#          sentiment (channel 5) is passed through raw and unchanged.
#          Affine parameters turned OFF (affine=False) so nothing can diverge
#          across 50 sequentially trained stocks.
#
# FIX-B  PatchTST and TFT produced near-identical results.
#        Root cause: in channel-independent PatchTST, the sentiment channel is
#        processed completely independently of Close; the prediction head only
#        reads the Close-channel representation, so sentiment had ZERO effect.
#        TFT's GRN VSN mixed all 6 channels identically after the same broken
#        RevIN → both models effectively ignored sentiment.
#        → PatchTST v3 adds a cross-channel attention step: after independent
#          encoding, the Close representation cross-attends to the sentiment
#          representation.  Sentiment patches now directly influence Close
#          predictions by teaching the model temporal correlations between
#          news tone and price direction.
#        → TFT v3 uses a DEDICATED EXOGENOUS SENTIMENT PATHWAY:
#          price (RevINed) and sentiment (raw) are projected separately,
#          sentiment is gated by a learnable scalar per timestep derived from
#          the price context, then concatenated before the LSTM.  This makes
#          TFT explicitly learn WHEN sentiment matters (time-varying gate) vs
#          PatchTST which learns WHICH sentiment patterns co-occur with price
#          movements (structural patch correlations).

N_PRICE_FEAT = 5   # channels 0-4: Volume, Open, High, Low, Close
# channel 5 : avg_scaled (sentiment) — kept raw in PartialRevIN


class PartialRevIN(nn.Module):
    """
    Instance normalisation for price channels ONLY (channels 0 : n_price).
    Sentiment channel is left unchanged.

    Why affine=False:
      With G50 sequential training the learnable gamma/beta parameters can
      absorb conflicting gradient directions from 50 different stocks and
      diverge toward zero or very large values, making denormalisation
      numerically unstable.  Removing the affine transform eliminates that
      risk; pure per-instance mean/std removal is sufficient for stability.
    """
    def __init__(self, n_price: int, eps: float = 1e-5):
        super().__init__()
        self.n_price = n_price
        self.eps     = eps
        self._mean: Optional[torch.Tensor] = None
        self._std:  Optional[torch.Tensor] = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C) — normalise first n_price channels, sentiment passthrough."""
        price = x[:, :, :self.n_price]
        rest  = x[:, :, self.n_price:]
        self._mean = price.mean(dim=1, keepdim=True)                        # (B,1,n_price)
        self._std  = (price.var(dim=1, keepdim=True, unbiased=False)
                      + self.eps).sqrt()                                     # (B,1,n_price)
        ph = (price - self._mean) / self._std
        return torch.cat([ph, rest], dim=-1)                                 # (B, L, C)

    def denormalize(self, y: torch.Tensor, ch: int) -> torch.Tensor:
        """y: (B, H) — reverse normalisation for price channel ch."""
        m = self._mean[:, 0, ch : ch + 1]   # (B,1)
        s = self._std[:,  0, ch : ch + 1]   # (B,1)
        return y * s + m


class _PatchEmbed(nn.Module):
    def __init__(self, seq_len, patch_len, stride, d_model):
        super().__init__()
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len, d_model)
        self.pos  = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self._pl = patch_len; self._st = stride

    def forward(self, x):
        return self.proj(x.unfold(-1, self._pl, self._st)) + self.pos


class _PatchBlock(nn.Module):
    def __init__(self, d, nh, dff, dp):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.at = nn.MultiheadAttention(d, nh, dropout=dp, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(dp), nn.Linear(dff, d))
        self.dp = nn.Dropout(dp)

    def forward(self, x):
        h = self.n1(x); a, _ = self.at(h, h, h, need_weights=False)
        x = x + self.dp(a)
        return x + self.dp(self.ff(self.n2(x)))


class PatchTST(nn.Module):
    """
    PatchTST v3 — channel-independent patches + cross-channel sentiment fusion.

    Architecture (vs v2 that ignored sentiment)
    ─────────────────────────────────────────────
    1. PartialRevIN: normalise price channels, sentiment stays raw.
    2. Channel-independent patching + encoder for ALL 6 channels.
    3. After encoding, Close representation CROSS-ATTENDS to sentiment
       representation:
           q = Close-channel patch tokens
           k = v = Sentiment-channel patch tokens
       The residual-connected output captures temporal correlations between
       sentiment patches and price direction — e.g. a sustained negative-
       sentiment patch co-occurring with a price dip.
    4. Prediction head on the fused Close representation → H steps.
    5. PartialRevIN denormalise back to MinMaxScaler [0,1] space.

    Why this is different from TFT
    ───────────────────────────────
    PatchTST captures STRUCTURAL temporal patterns: which sentiment patches
    co-occur with which price patch configurations over the 50-day window.
    TFT captures STATE-BASED gating: how much current sentiment MAGNITUDE
    should shift the LSTM's sequential prediction at each individual timestep.
    """
    def __init__(self, seq_len=50, horizon=3, n_feat=6, close_idx=4,
                 patch_len=8, stride=4, d_model=64, n_heads=4, d_ff=128,
                 n_layers=2, dropout=0.2):
        super().__init__()
        self.ci        = close_idx
        self.n_feat    = n_feat
        self.revin     = PartialRevIN(n_price=N_PRICE_FEAT)
        self.emb       = _PatchEmbed(seq_len, patch_len, stride, d_model)
        np_            = self.emb.n_patches
        self.enc       = nn.ModuleList([_PatchBlock(d_model, n_heads, d_ff, dropout)
                                        for _ in range(n_layers)])
        self.patch_norm = nn.LayerNorm(d_model)

        # Cross-channel attention: Close queries the sentiment channel
        # dim = n_patches × d_model  (flattened patch representation)
        self.cross_q_norm = nn.LayerNorm(np_ * d_model)
        self.cross_kv_norm = nn.LayerNorm(np_ * d_model)
        self.cross_attn   = nn.MultiheadAttention(
            embed_dim=np_ * d_model, num_heads=1,
            batch_first=True, dropout=dropout,
        )
        self.cross_norm   = nn.LayerNorm(np_ * d_model)

        self.hdp  = nn.Dropout(dropout)
        self.head = nn.Linear(np_ * d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C) — MinMaxScaler-scaled; returns (B, H) Close predictions."""
        B, L, C = x.shape

        # 1. Partial RevIN: normalise price, keep sentiment raw
        xn = self.revin.normalize(x)                                 # (B, L, C)

        # 2. Channel-independent patch encoding
        xc = xn.permute(0, 2, 1).reshape(B * C, L)                  # (B*C, L)
        xc = self.emb(xc)                                            # (B*C, np, dm)
        for blk in self.enc:
            xc = blk(xc)
        xc = self.patch_norm(xc).flatten(1).view(B, C, -1)          # (B, C, np*dm)

        # 3. Cross-channel attention: Close ← Sentiment
        close_repr = self.cross_q_norm(xc[:, self.ci, :]).unsqueeze(1)  # (B,1,np*dm)
        sent_repr  = self.cross_kv_norm(xc[:, -1, :]).unsqueeze(1)      # (B,1,np*dm)
        attn_out, _ = self.cross_attn(close_repr, sent_repr, sent_repr)  # (B,1,np*dm)
        fused = self.cross_norm(close_repr + attn_out).squeeze(1)        # (B, np*dm)

        # 4. Prediction head
        out = self.head(self.hdp(fused))                             # (B, H)

        # 5. Denormalise
        return self.revin.denormalize(out, self.ci)


class _GRN(nn.Module):
    def __init__(self, di, dh, do, dp=0.1):
        super().__init__()
        self.fc1  = nn.Linear(di, dh); self.fc2 = nn.Linear(dh, do)
        self.gate = nn.Linear(dh, do)
        self.skip = nn.Linear(di, do) if di != do else nn.Identity()
        self.norm = nn.LayerNorm(do);  self.dp  = nn.Dropout(dp)

    def forward(self, x):
        h = F.elu(self.fc1(x))
        return self.norm(self.skip(x) + self.dp(self.fc2(h) * torch.sigmoid(self.gate(h))))


class _TempAttn(nn.Module):
    def __init__(self, d, nh, dp):
        super().__init__()
        self.at = nn.MultiheadAttention(d, nh, dropout=dp, batch_first=True)
        self.n  = nn.LayerNorm(d); self.dp = nn.Dropout(dp)

    def forward(self, x):
        L    = x.size(1)
        mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h, _ = self.at(x, x, x, attn_mask=mask, need_weights=False)
        return self.n(x + self.dp(h))


class TFT(nn.Module):
    """
    TFT v3 — explicit exogenous sentiment gating (dedicated pathway).

    Architecture (vs v2 that mixed sentiment identically with price)
    ─────────────────────────────────────────────────────────────────
    Price path  : PartialRevIN → Linear(5, d_model) → GRN variable selection
    Sentiment   : raw [0,1] → Linear(1, d_sent) → GRN
                  × scalar gate σ(Linear(d_model, d_sent)) derived from price repr
                  → concatenated back into combined representation
    Combine     : Linear(d_model + d_sent, d_model) → LSTM → causal attention → head

    The gate is per-timestep: at each t the model learns WHEN sentiment
    matters (e.g. earnings-day spike) vs when price dynamics dominate.
    This is fundamentally different from PatchTST's structural patch-
    correlation approach.

    Why this produces different numbers from PatchTST
    ──────────────────────────────────────────────────
    • PatchTST: sentiment patches modify the Close representation via
      cross-attention — captures WHICH sentiment pattern shape predicts WHICH
      price pattern shape over a 50-day window.
    • TFT: a sigmoid gate on each day tells the LSTM "today's sentiment score
      of X should shift the hidden state by this much" — captures time-varying
      relevance of the current sentiment MAGNITUDE.
    These are orthogonal inductive biases → different predictions.
    """
    D_SENT = 16   # dedicated sentiment embedding dim (smaller = regularised)

    def __init__(self, seq_len=50, horizon=3, n_feat=6, close_idx=4,
                 d_model=64, n_heads=4, n_lstm=2, dropout=0.2):
        super().__init__()
        self.ci       = close_idx
        d_sent        = self.D_SENT

        self.revin    = PartialRevIN(n_price=N_PRICE_FEAT)

        # Price pathway
        self.price_proj = nn.Linear(N_PRICE_FEAT, d_model)
        self.vsn        = _GRN(d_model, d_model * 2, d_model, dropout)

        # Sentiment pathway — separate projection, no RevIN
        self.sent_proj  = nn.Linear(1, d_sent)
        self.sent_grn   = _GRN(d_sent, d_sent * 2, d_sent, dropout)

        # Gate: price context → scalar gate for sentiment (per timestep)
        self.sent_gate  = nn.Linear(d_model, d_sent)

        # Combine price + gated-sentiment → d_model for LSTM
        self.combine    = nn.Linear(d_model + d_sent, d_model)

        self.lstm = nn.LSTM(d_model, d_model, n_lstm, batch_first=True,
                            dropout=dropout if n_lstm > 1 else 0.0)
        self.post = _GRN(d_model, d_model * 2, d_model, dropout)
        self.attn = _TempAttn(d_model, n_heads, dropout)
        self.ff   = _GRN(d_model, d_model * 4, d_model, dropout)
        self.hn   = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C); returns (B, H) Close predictions in [0,1] space."""
        xn      = self.revin.normalize(x)           # price normalised, sentiment raw

        price_n = xn[:, :, :N_PRICE_FEAT]           # (B, L, 5)
        sent_r  = x[:, :, N_PRICE_FEAT:]            # (B, L, 1) — raw [0,1], NOT xn

        # Price pathway
        h_price = self.vsn(self.price_proj(price_n))   # (B, L, d_model)

        # Sentiment pathway with price-derived gate
        h_sent  = self.sent_grn(self.sent_proj(sent_r))           # (B, L, d_sent)
        gate    = torch.sigmoid(self.sent_gate(h_price))          # (B, L, d_sent)
        h_sent  = h_sent * gate                                   # gated sentiment

        # Combine and encode
        h = self.combine(torch.cat([h_price, h_sent], dim=-1))    # (B, L, d_model)
        h, _ = self.lstm(h)                                        # (B, L, d_model)
        h = self.attn(self.post(h))                                # (B, L, d_model)
        h = self.ff(h)                                             # (B, L, d_model)

        out = self.head(self.hn(h[:, -1, :]))                     # (B, H)
        return self.revin.denormalize(out, self.ci)


# ── PatchTST / TFT training / eval ───────────────────────────────────────────

def _train_patchtst_tft(
    model_name: str,
    model: nn.Module,
    train_stocks: list[str],
    group: int,
    horizon: int,
    skip_train: bool,
) -> nn.Module:
    """
    Train PatchTST v3 or TFT v3.

    Round-robin training for G25/G50 (fixes catastrophic forgetting)
    ─────────────────────────────────────────────────────────────────
    v2 trained 100 epochs sequentially on each stock. For G50 this means
    after stock 50, the model has almost forgotten stocks 1-45, so evaluation
    on KO/AMD/TSM/GOOG/WMT gives poor results if those stocks were early in
    the list.

    v3 uses round-robin: divide total epochs across N_ROUNDS passes through
    all stocks. The model sees each stock N_ROUNDS times with even spacing,
    preventing any single stock from dominating the final weights.

    N_ROUNDS schedule:
        G5  → 1 round  × 100 ep/stock  (small set, no forgetting risk)
        G25 → 3 rounds × 34  ep/stock
        G50 → 5 rounds × 20  ep/stock
    """
    ckpt = os.path.join(MODEL_DIR,
                        f"{model_name}_v3_sentiment_{SENT_TAG}_g{group}_H{horizon}.pt")

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] {model_name} v3 G{group} H={horizon}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval(); return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    ep_map  = {"PatchTST": EPOCHS_PATCHTST, "TFT": EPOCHS_TFT}
    total_ep = ep_map[model_name]

    # Round-robin schedule
    n_rounds_map = {5: 1, 25: 3, 50: 5}
    n_rounds  = n_rounds_map.get(group, 1)
    ep_per_rnd = max(1, total_ep // n_rounds)

    n_p = sum(p.numel() for p in model.parameters())
    print(f"\n  {model_name} v3 G{group} H={horizon} | {n_p:,} params | "
          f"{n_rounds} rounds × {ep_per_rnd} ep/stock")

    crit  = nn.MSELoss()
    amp_s = torch.amp.GradScaler(enabled=USE_AMP)

    # Pre-build datasets (reused across rounds)
    stock_datasets: list[tuple[str, DataLoader]] = []
    for stock in train_stocks:
        try:
            tr, _, _ = _pt_load_split(stock, PT_PRICE_COLS)
        except Exception:
            continue
        X, y = _make_seqs(tr, SEQ_LEN, horizon, close_idx=PT_CLOSE_IDX, stride=1)
        if len(X) == 0:
            continue
        ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        dl = DataLoader(ds, BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=USE_AMP)
        stock_datasets.append((stock, dl))

    if not stock_datasets:
        model.eval(); return model

    t_total = time.time()
    for rnd in range(n_rounds):
        print(f"  Round {rnd+1}/{n_rounds}", end="", flush=True)
        for stock, dl in stock_datasets:
            # Fresh cosine-annealed optimizer per (round, stock) — avoids
            # decayed lr giving no effective updates in later rounds
            opt   = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_per_rnd, eta_min=1e-5)
            t0 = time.time()
            for ep in range(ep_per_rnd):
                model.train()
                for xb, yb in dl:
                    xb = xb.to(DEVICE, non_blocking=True)
                    yb = yb.to(DEVICE, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                        loss = crit(model(xb), yb)
                    amp_s.scale(loss).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    amp_s.step(opt); amp_s.update()
                sched.step()
            print(f" {stock}✓({time.time()-t0:.0f}s)", end="", flush=True)
        print(f"  [round {rnd+1} done, total {(time.time()-t_total)/60:.1f}min]")
        torch.save(model.state_dict(), ckpt)

    print(f"    Saved → {os.path.basename(ckpt)}")

    model.eval(); return model


def _eval_patchtst_tft(model: nn.Module, stock: str, horizon: int) -> Optional[dict]:
    try:
        _, te, sc = _pt_load_split(stock, PT_PRICE_COLS)
    except Exception:
        return None
    X, y = _make_seqs(te, SEQ_LEN, horizon, close_idx=PT_CLOSE_IDX, stride=1)
    if len(X) == 0:
        return None
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X).to(DEVICE)).cpu().numpy()
    Pc = pred.flatten(); Tc = y.flatten()
    n_p = len(PT_PRICE_COLS)
    Tr  = _inv_close(sc, Tc,               n_p, PT_CLOSE_IDX)
    Pr  = _inv_close(sc, np.clip(Pc,0,1), n_p, PT_CLOSE_IDX)
    return dict(n_windows=len(X), n_pairs=len(Pc),
                mae=mean_absolute_error(Tc, Pc),
                mse=mean_squared_error(Tc, Pc),
                r2=r2_score(Tc, Pc),
                mae_raw=mean_absolute_error(Tr, Pr),
                mse_raw=mean_squared_error(Tr, Pr),
                r2_raw=r2_score(Tr, Pr))


# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6 ─ RESULTS HELPERS
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _row(group, model_name, stock, req_H, norm, m: Optional[dict],
         actual_H=None, fb=False, reason="") -> dict:
    base = dict(group=group, model=model_name, stock=stock,
                requested_horizon=req_H,
                actual_horizon=actual_H or req_H,
                fallback=fb, fallback_reason=reason,
                normalization=norm, sentiment="finbert_avg_scaled")
    if m is None:
        return {**base, **dict(n_windows=0, n_pairs=0,
                mae=None, mse=None, r2=None,
                mae_raw=None, mse_raw=None, r2_raw=None)}
    return {**base, **dict(
            n_windows=m["n_windows"], n_pairs=m["n_pairs"],
            mae=round(m["mae"],  8), mse=round(m["mse"],  8),
            r2=round(m["r2"],   6),
            mae_raw=round(m["mae_raw"],4) if m.get("mae_raw") is not None else None,
            mse_raw=round(m["mse_raw"],4) if m.get("mse_raw") is not None else None,
            r2_raw=round(m["r2_raw"],  6) if m.get("r2_raw")  is not None else None)}


def _print(mname, stock, H, m, fb_str=""):
    if m is None:
        print(f"  {stock} H={H:>3d}: SKIPPED {fb_str}")
        return
    raw = f"  MAE($)={m['mae_raw']:.3f}" if m.get("mae_raw") is not None else ""
    print(f"  {stock} H={H:>3d}: MAE={m['mae']:.5f}  MSE={m['mse']:.6f}"
          f"  R²={m['r2']:+.3f}{raw}  (n={m['n_pairs']}){fb_str}")


# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6 - RESULTS HELPERS
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _row(group, model_name, stock, req_H, norm, m: Optional[dict],
         actual_H=None, fb=False, reason="") -> dict:
    base = dict(group=group, model=model_name, stock=stock,
                requested_horizon=req_H,
                actual_horizon=actual_H or req_H,
                fallback=fb, fallback_reason=reason,
                normalization=norm, sentiment=f"{SENT_TAG}_avg_scaled")
    if m is None:
        return {**base, **dict(n_windows=0, n_pairs=0,
                mae=None, mse=None, r2=None,
                mae_raw=None, mse_raw=None, r2_raw=None)}
    return {**base, **dict(
            n_windows=m["n_windows"], n_pairs=m["n_pairs"],
            mae=round(m["mae"],  8), mse=round(m["mse"],  8),
            r2=round(m["r2"],   6),
            mae_raw=round(m["mae_raw"],4) if m.get("mae_raw") is not None else None,
            mse_raw=round(m["mse_raw"],4) if m.get("mse_raw") is not None else None,
            r2_raw=round(m["r2_raw"],  6) if m.get("r2_raw")  is not None else None)}


def _eval_patchtst_tft(model: nn.Module, stock: str, horizon: int) -> Optional[dict]:
    try:
        _, te, sc = _pt_load_split(stock, PT_PRICE_COLS)
    except Exception:
        return None
    X, y = _make_seqs(te, SEQ_LEN, horizon, close_idx=PT_CLOSE_IDX, stride=1)
    if len(X) == 0:
        return None
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X).to(DEVICE)).cpu().numpy()
    Pc = pred.flatten()
    Tc = y.flatten()
    n_p = len(PT_PRICE_COLS)
    Tr  = _inv_close(sc, Tc,               n_p, PT_CLOSE_IDX)
    Pr  = _inv_close(sc, np.clip(Pc, 0, 1), n_p, PT_CLOSE_IDX)
    return dict(n_windows=len(X), n_pairs=len(Pc),
                mae=mean_absolute_error(Tc, Pc),
                mse=mean_squared_error(Tc, Pc),
                r2=r2_score(Tc, Pc) if len(Tc) > 1 else float("nan"),
                mae_raw=mean_absolute_error(Tr, Pr),
                mse_raw=mean_squared_error(Tr, Pr),
                r2_raw=r2_score(Tr, Pr))


# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 7 - MAIN
# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

ALL_MODELS = ["LSTM", "GRU", "RNN", "CNN",
              "Transformer", "TimesNet", "PatchTST", "TFT"]

def main():
    global SENT_DIR, SENT_TAG   # set once from CLI, used throughout

    parser = argparse.ArgumentParser(
        description="LLM sentiment -- 8 models, 5 horizons, 3 groups"
    )
    parser.add_argument("--models",        nargs="+", default=ALL_MODELS,
                        choices=ALL_MODELS)
    parser.add_argument("--group",         type=int,  choices=[5, 25, 50], default=5)
    parser.add_argument("--horizons",      nargs="+", type=int, default=HORIZONS_ALL)
    parser.add_argument("--skip-train",    action="store_true",
                        help="Load saved checkpoints, skip training")
    parser.add_argument("--sentiment_tag", default="finbert",
                        choices=list(_VALID_TAGS),
                        help="Which LLM's daily sentiment CSVs to load  (default: finbert)")
    parser.add_argument("--sentiment_dir", default=None,
                        help="Override the sentiment results directory "
                             "(default: sentiment/<tag>_sentiment_results/)")
    args = parser.parse_args()

    # Resolve & expose sentiment globals
    SENT_TAG = args.sentiment_tag
    SENT_DIR = args.sentiment_dir if args.sentiment_dir else _default_sent_dir(SENT_TAG)
    os.makedirs(SENT_DIR, exist_ok=True)

    train_stocks = GROUP_STOCKS[args.group]
    horizons     = sorted(args.horizons)
    results      = []
    t_total      = time.time()

    print(f"\n{'='*70}")
    print(f"  LLM Sentiment Evaluation -- All Models")
    print(f"  Sentiment: {SENT_TAG}")
    print(f"  Group    : G{args.group}  ({len(train_stocks)} training stocks)")
    print(f"  Models   : {args.models}")
    print(f"  Horizons : {horizons}")
    print(f"  Device   : {DEVICE}")
    print(f"  Price dir: {PRICE_DIR}")
    print(f"  Sent dir : {SENT_DIR}")
    print(f"{'='*70}\n")

    # Verify data exists for eval stocks
    print("Checking eval-stock data availability:")
    for s in EVAL_STOCKS:
        try:
            _find_price_csv(s)
            sent_ok = (os.path.exists(os.path.join(SENT_DIR, f"{s.lower()}_{SENT_TAG}_daily.csv")) or
                       os.path.exists(os.path.join(SENT_DIR, f"{s.lower()}_finbert_daily.csv")))
            print(f"  {s}: price OK  sentiment {'OK' if sent_ok else 'MISSING (will use decay/neutral)'}")
        except FileNotFoundError:
            print(f"  {s}: price MISSING -- EVAL WILL BE SKIPPED")
    print()

    # =========================================================================
    # LSTM / GRU / RNN / CNN
    # =========================================================================
    recurrent_models = [m for m in args.models if m in ["LSTM", "GRU", "RNN", "CNN"]]
    if recurrent_models:
        rec_test = {}
        for s in EVAL_STOCKS:
            try:
                rec_test[s] = _rec_load_test(s)
            except Exception as e:
                print(f"  [warn] {s} test: {e}")

        for mname in recurrent_models:
            print(f"\n{'='*55}  {mname}  [G{args.group}]")
            model = train_recurrent(mname, train_stocks, args.group, args.skip_train)

            for stock in EVAL_STOCKS:
                if stock not in rec_test:
                    continue
                xw, yw, nw = rec_test[stock]
                for H in horizons:
                    m  = eval_recurrent(model, stock, H, xw, yw, nw)
                    fb_str = f" ->{m['actual_horizon']}" if m["fallback"] else ""
                    _print(mname, stock, H, m, fb_str)
                    results.append(_row(
                        args.group, mname, stock, H, "per_window+raw_sent",
                        {k: v for k, v in m.items() if k not in
                         ("actual_horizon", "fallback", "fallback_reason")},
                        actual_H=m["actual_horizon"],
                        fb=m["fallback"], reason=m["fallback_reason"],
                    ))

            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    # =========================================================================
    # TRANSFORMER v2  (Close-only prediction, stride=1, Adam)
    # =========================================================================
    if "Transformer" in args.models:
        print(f"\n{'='*55}  Transformer v2  [G{args.group}]")
        for H in horizons:
            model = train_transformer(train_stocks, args.group, H, args.skip_train)
            for stock in EVAL_STOCKS:
                m = eval_transformer(model, stock, H)
                _print("Transformer", stock, H, m)
                results.append(_row(args.group, "Transformer", stock, H,
                                    "MinMaxScaler+raw_sent_closeonly", m))
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    # =========================================================================
    # TIMESNET
    # =========================================================================
    if "TimesNet" in args.models:
        print(f"\n{'='*55}  TimesNet  [G{args.group}]")
        for H in horizons:
            model = train_timesnet(train_stocks, args.group, H, args.skip_train)
            for stock in EVAL_STOCKS:
                m = eval_timesnet(model, stock, H)
                _print("TimesNet", stock, H, m)
                results.append(_row(args.group, "TimesNet", stock, H,
                                    "MinMaxScaler+raw_sent", m))
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    # =========================================================================
    # PATCHTST v3  (PartialRevIN + cross-channel sentiment attention)
    # =========================================================================
    if "PatchTST" in args.models:
        print(f"\n{'='*55}  PatchTST v3  [G{args.group}]")
        for H in horizons:
            model = PatchTST(
                seq_len=SEQ_LEN, horizon=H, n_feat=PT_N_FEAT,
                close_idx=PT_CLOSE_IDX, patch_len=8, stride=4,
                d_model=64, n_heads=4, d_ff=128, n_layers=2, dropout=0.2,
            ).to(DEVICE)
            model = _train_patchtst_tft("PatchTST", model, train_stocks,
                                        args.group, H, args.skip_train)
            for stock in EVAL_STOCKS:
                m = _eval_patchtst_tft(model, stock, H)
                _print("PatchTST", stock, H, m)
                results.append(_row(args.group, "PatchTST", stock, H,
                                    "MinMaxScaler+PartialRevIN+xattn_sent", m))
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    # =========================================================================
    # TFT v3  (PartialRevIN + exogenous sentiment gating)
    # =========================================================================
    if "TFT" in args.models:
        print(f"\n{'='*55}  TFT v3  [G{args.group}]")
        for H in horizons:
            model = TFT(
                seq_len=SEQ_LEN, horizon=H, n_feat=PT_N_FEAT,
                close_idx=PT_CLOSE_IDX, d_model=64, n_heads=4,
                n_lstm=2, dropout=0.2,
            ).to(DEVICE)
            model = _train_patchtst_tft("TFT", model, train_stocks,
                                        args.group, H, args.skip_train)
            for stock in EVAL_STOCKS:
                m = _eval_patchtst_tft(model, stock, H)
                _print("TFT", stock, H, m)
                results.append(_row(args.group, "TFT", stock, H,
                                    "MinMaxScaler+PartialRevIN+gated_sent", m))
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    # =========================================================================
    # SAVE & SUMMARISE
    # =========================================================================
    df  = pd.DataFrame(results)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(RESULTS_DIR, f"sentiment_{SENT_TAG}_g{args.group}_{ts}.csv")
    df.to_csv(out, index=False)

    elapsed = (time.time() - t_total) / 60
    print(f"\n{'='*70}")
    print(f"  Results : {out}")
    print(f"  Total   : {elapsed:.1f} min")

    valid = df.dropna(subset=["mae"])
    if not valid.empty:
        pivot = (valid.groupby(["model", "requested_horizon"])["mae"]
                 .mean().unstack("requested_horizon"))
        pivot.columns = [f"H={c}" for c in pivot.columns]
        print(f"\nMean MAE (normalised space) across {EVAL_STOCKS}:")
        print(pivot.to_string(float_format=lambda x: f"{x:.6f}"))

        pivot_p = os.path.join(RESULTS_DIR, f"pivot_mae_{SENT_TAG}_g{args.group}_{ts}.csv")
        pivot.to_csv(pivot_p)
        print(f"Pivot -> {pivot_p}")

        valid_raw = valid.dropna(subset=["mae_raw"])
        if not valid_raw.empty:
            pivot_r = (valid_raw.groupby(["model", "requested_horizon"])["mae_raw"]
                       .mean().unstack("requested_horizon"))
            pivot_r.columns = [f"H={c}" for c in pivot_r.columns]
            print(f"\nMean MAE (raw $ Close) across {EVAL_STOCKS}:")
            print(pivot_r.to_string(float_format=lambda x: f"{x:.4f}"))

    print(f"{chr(61)*70}\n")


if __name__ == "__main__":
    main()
