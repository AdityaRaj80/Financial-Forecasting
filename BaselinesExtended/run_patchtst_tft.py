"""
PatchTST and TFT — FNSPID Extended Horizon Evaluation  (v2)
============================================================
v1 bugs fixed — see CHANGELOG below.

NORMALIZATION (same as FNSPID Transformer / TimesNet):
  - MinMaxScaler fit on training data, applied to test data
  - Metrics in MinMaxScaler [0,1] space AND raw dollar space

FEATURES (nonsentiment, same as FNSPID Transformer):
  - [Volume, Open, High, Low, Close]  →  5 features, Close at index 4

SEQUENCE LENGTH:  50  (same as FNSPID)
HORIZONS:         [3, 10, 50, 100, 200]
PRED_STOCKS:      ["KO", "AMD", "TSM", "GOOG", "WMT"]

─────────────────────────────────────────────────────────────────────────────
CHANGELOG v1 → v2
─────────────────────────────────────────────────────────────────────────────

BUG 1 — Pooled training (root cause of PatchTST MAE=1.14 for KO at H=10)
  v1 : all stocks' windows concatenated into one dataset before training.
       AMD's high-volatility gradients overwhelmed KO's stable patterns.
  v2 : per-stock SEQUENTIAL training (identical to FNSPID Transformer &
       TimesNet).  Each stock trains for `epochs` steps on its own data;
       the updated checkpoint is passed to the next stock.  By the end of
       the loop the model has been fine-tuned on every stock.

BUG 2 — PatchTST head mixed all 5 channels
  v1 : head = Linear(5 × n_patches × d_model → H)
       The 5-channel concatenation forced the head to mix Volume / Open /
       High / Low representations with Close, adding noise and bloating the
       weight matrix (7 040-wide input).
  v2 : channel-independent backbone is kept, but the prediction head reads
       ONLY the Close channel's patch representation → Linear(n_patches ×
       d_model → H).  This mirrors the original PatchTST paper's design
       (one head per target channel).  Model is also right-sized to avoid
       overfitting on per-stock data (~1 600 windows).

BUG 3 — No RevIN (distributional shift → out-of-range predictions)
  v1 : raw MinMaxScaler-scaled values fed directly to the model.
       When test prices exceed the training max (e.g. KO 2021 spike),
       the scaler produces values > 1, which the model never saw.
  v2 : RevIN (Kim et al., 2022 — "Reversible Instance Normalisation")
       is applied INSIDE the model before the encoder and reversed on the
       output.  RevIN subtracts the per-instance mean and divides by std,
       so the model always sees zero-mean, unit-variance windows regardless
       of absolute price level.  The output predictions are de-normalised
       back to [0, 1] MinMaxScaler space before loss / metric computation.

BUG 4 — TFT used a BiLSTM (minor)
  v1 : bidirectional=True.  While technically valid (only the input window
       is seen, no future leakage), unidirectional LSTM is more natural
       for causal time-series encoding and avoids doubling hidden state dim.
  v2 : unidirectional LSTM; d_model unchanged.

─────────────────────────────────────────────────────────────────────────────
EXPECTED IMPROVEMENT (vs v1 results)
─────────────────────────────────────────────────────────────────────────────
  H=3  : TFT was 0.029 vs TimesNet 0.022 → target ≤ 0.022 with per-stock
  H=10 : TFT was 0.050 vs TimesNet 0.033 → target ≤ 0.033
  H=50+: TFT already beats TimesNet (13–24 %); RevIN should widen the gap

Usage (from BaselinesExtended/ directory):
    python run_patchtst_tft.py                           # all models, all horizons
    python run_patchtst_tft.py --models PatchTST
    python run_patchtst_tft.py --models TFT --horizons 3 10 50
    python run_patchtst_tft.py --skip-train              # eval only (needs checkpoints)
    python run_patchtst_tft.py --epochs 150              # more training
"""

from __future__ import annotations

import os
import argparse
import warnings
import time
import math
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

# ─────────────────────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(
    _HERE, "..", "..",
    "FNSPID_Financial_News_Dataset",
    "dataset_test",
    "LSTM-for-Time-Series-Prediction",
    "data",
)
MODEL_SAVE_DIR = os.path.join(_HERE, "saved_models")
RESULTS_DIR    = os.path.join(_HERE, "results")

# ─────────────────────────────────────────────────────────────────────────────
# Global config
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_TEST_SPLIT = 0.85
SEQUENCE_LENGTH  = 50
BATCH_SIZE       = 64
EPOCHS           = 100
HORIZONS_TO_TRY  = [3, 10, 50, 100, 200]
PRED_STOCKS      = ["KO", "AMD", "TSM", "GOOG", "WMT"]

# ── Training stock lists (same as run_baselines_gpu.py) ───────────────────────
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

FEATURES   = ["Volume", "Open", "High", "Low", "Close"]
CLOSE_IDX  = 4
N_FEATURES = len(FEATURES)


# ══════════════════════════════════════════════════════════════════════════════
# DATA HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_and_split(stock: str):
    """85 / 15 chronological split; returns raw numpy arrays."""
    csv = os.path.join(DATA_DIR, f"{stock}.csv")
    if not os.path.exists(csv):
        raise FileNotFoundError(f"CSV not found: {csv}")
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    n = int(len(df) * TRAIN_TEST_SPLIT)
    return df[FEATURES].values[:n].astype(float), df[FEATURES].values[n:].astype(float)


def _create_sequences(data: np.ndarray, input_len: int, output_len: int, stride: int = 1):
    """
    Build (X, y) sliding-window pairs.

    Returns
    -------
    X : (N, input_len, n_features)  float32
    y : (N, output_len)             float32  — Close price only (CLOSE_IDX)
    """
    X, y = [], []
    for i in range(0, len(data) - input_len - output_len + 1, stride):
        X.append(data[i : i + input_len])
        y.append(data[i + input_len : i + input_len + output_len, CLOSE_IDX])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _inv_close(scaler: MinMaxScaler, vals: np.ndarray) -> np.ndarray:
    """Inverse-transform a flat array of Close values via the 5-feature scaler."""
    dummy = np.zeros((len(vals), N_FEATURES), dtype=np.float32)
    dummy[:, CLOSE_IDX] = vals
    return scaler.inverse_transform(dummy)[:, CLOSE_IDX]


# ══════════════════════════════════════════════════════════════════════════════
# RevIN  (Reversible Instance Normalisation)
# Kim et al. 2022 — https://openreview.net/pdf?id=cGDAkQo1C0p
#
# Normalises each input window by its own mean and std (per-channel).
# Denormalises predictions back to the original scale.
# Applied INSIDE the model so the encoder always sees zero-mean, unit-var input.
# ══════════════════════════════════════════════════════════════════════════════

class RevIN(nn.Module):
    """
    Reversible instance normalisation for time-series transformers.

    Usage in a model's forward():
        x_norm = self.revin.normalize(x)   # before encoder
        pred   = self.revin.denormalize(pred, CLOSE_IDX)  # after head
    """

    def __init__(self, n_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        if affine:
            self.gamma = nn.Parameter(torch.ones(n_channels))
            self.beta  = nn.Parameter(torch.zeros(n_channels))
        else:
            self.gamma = self.beta = None
        # Buffers filled during normalize(), used in denormalize()
        self._mean: Optional[torch.Tensor] = None
        self._std:  Optional[torch.Tensor] = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, L, C)  — time axis is dim 1
        Returns x̂ : (B, L, C)  zero-mean / unit-std per instance per channel.
        """
        self._mean = x.mean(dim=1, keepdim=True)                              # (B, 1, C)
        self._std  = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt()  # (B, 1, C)
        x_hat = (x - self._mean) / self._std
        if self.gamma is not None:
            x_hat = x_hat * self.gamma + self.beta
        return x_hat

    def denormalize(self, y: torch.Tensor, ch: int) -> torch.Tensor:
        """
        y   : (B, H)  — predictions for a single channel (ch)
        ch  : channel index (CLOSE_IDX = 4)
        Returns de-normalised predictions in original [0,1] MinMaxScaler space.
        """
        mean = self._mean[:, 0, ch : ch + 1]   # (B, 1)
        std  = self._std[:, 0,  ch : ch + 1]   # (B, 1)
        if self.gamma is not None:
            y = (y - self.beta[ch]) / (self.gamma[ch] + self.eps)
        return y * std + mean


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 : PatchTST  (v2)
# ══════════════════════════════════════════════════════════════════════════════

class _PatchEmbedding(nn.Module):
    """
    Channel-independent patch embedding.
    Input : (B*C, L)
    Output: (B*C, n_patches, d_model)
    """
    def __init__(self, seq_len: int, patch_len: int, stride: int, d_model: int):
        super().__init__()
        self.patch_len = patch_len
        self.stride    = stride
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.proj      = nn.Linear(patch_len, d_model)
        self.pos       = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unfold(-1, self.patch_len, self.stride)   # (B*C, n_patches, patch_len)
        x = self.proj(x) + self.pos
        return x


class _PatchTSTBlock(nn.Module):
    """Pre-norm Transformer encoder block."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        h = self.norm2(x)
        x = x + self.drop(self.ff(h))
        return x


class PatchTST(nn.Module):
    """
    Channel-independent PatchTST with RevIN — v2.

    Changes from v1
    ---------------
    • RevIN normalises each input window; predictions denormalised to [0,1].
    • Prediction head reads ONLY the Close channel's patch representation
      (n_patches × d_model → H).  Other channels act as context through
      the shared encoder weights but do not pollute the prediction head.
    • Smaller model (d_model=64, n_layers=2) to avoid overfitting with
      per-stock training data (~1 600 windows per stock).

    Architecture
    ------------
    RevIN → PatchEmbed (channel-ind.) → 2× TransformerBlock → FlattenHead
    → RevIN⁻¹  →  (B, H) predicted Close prices in [0,1] space
    """

    def __init__(
        self,
        seq_len:   int   = 50,
        horizon:   int   = 3,
        n_feat:    int   = 5,
        close_idx: int   = 4,
        patch_len: int   = 8,
        stride:    int   = 4,
        d_model:   int   = 64,
        n_heads:   int   = 4,
        d_ff:      int   = 128,
        n_layers:  int   = 2,
        dropout:   float = 0.2,
    ):
        super().__init__()
        self.horizon   = horizon
        self.close_idx = close_idx

        self.revin       = RevIN(n_feat, affine=True)
        self.patch_embed = _PatchEmbedding(seq_len, patch_len, stride, d_model)
        n_patches        = self.patch_embed.n_patches

        self.encoder = nn.ModuleList([
            _PatchTSTBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Prediction head: Close channel only → H steps
        self.head_drop = nn.Dropout(dropout)
        self.head      = nn.Linear(n_patches * d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, L, C)  MinMaxScaler-scaled
        out : (B, H)      predicted Close prices, back in MinMaxScaler [0,1] space
        """
        B, L, C = x.shape

        # RevIN normalise
        x_norm = self.revin.normalize(x)                          # (B, L, C)

        # Channel-independent reshape: (B, C, L) → (B*C, L)
        xc = x_norm.permute(0, 2, 1).contiguous().view(B * C, L)

        # Patch embed
        xc = self.patch_embed(xc)                                 # (B*C, n_patches, d_model)

        # Transformer encoder
        for blk in self.encoder:
            xc = blk(xc)
        xc = self.norm(xc)                                        # (B*C, n_patches, d_model)

        # Reshape to (B, C, n_patches * d_model)
        xc = xc.flatten(1).view(B, C, -1)

        # ── v2 fix: use ONLY Close channel representation ──────────────────
        close_repr = xc[:, self.close_idx, :]                     # (B, n_patches * d_model)
        out = self.head(self.head_drop(close_repr))               # (B, H)

        # RevIN de-normalise → back to [0,1] MinMaxScaler space
        out = self.revin.denormalize(out, self.close_idx)         # (B, H)
        return out


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 : TFT  (v2)
# ══════════════════════════════════════════════════════════════════════════════

class _GRN(nn.Module):
    """
    Gated Residual Network (GRN) — Lim et al. (2021) eq. 3.
    ELU(fc1(x)) ⊙ σ(gate(x))  +  LayerNorm(skip + dropout)
    """
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.fc1  = nn.Linear(d_in, d_hidden)
        self.fc2  = nn.Linear(d_hidden, d_out)
        self.gate = nn.Linear(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h   = F.elu(self.fc1(x))
        out = self.fc2(h) * torch.sigmoid(self.gate(h))
        return self.norm(self.skip(x) + self.drop(out))


class _TemporalAttn(nn.Module):
    """Multi-head temporal self-attention with causal mask."""
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L    = x.size(1)
        mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return self.norm(x + self.drop(h))


class TFT(nn.Module):
    """
    Temporal Fusion Transformer — v2.

    Changes from v1
    ---------------
    • RevIN added (same as PatchTST v2).
    • Unidirectional LSTM (was bidirectional).
    • Slightly larger hidden dim in GRN for better variable selection.

    Pipeline
    --------
    RevIN → Linear input proj → GRN variable selection →
    LSTM encoder → post-LSTM GRN →
    Causal temporal attention → GRN FF →
    Linear head [last timestep → H steps] → RevIN⁻¹ → (B, H)
    """

    def __init__(
        self,
        seq_len:       int   = 50,
        horizon:       int   = 3,
        n_feat:        int   = 5,
        close_idx:     int   = 4,
        d_model:       int   = 64,
        n_heads:       int   = 4,
        n_lstm_layers: int   = 2,
        dropout:       float = 0.2,
    ):
        super().__init__()
        self.horizon   = horizon
        self.close_idx = close_idx

        self.revin      = RevIN(n_feat, affine=True)
        self.input_proj = nn.Linear(n_feat, d_model)
        self.vsn        = _GRN(d_model, d_model * 2, d_model, dropout)

        # v2: unidirectional LSTM
        self.lstm = nn.LSTM(
            input_size  = d_model,
            hidden_size = d_model,
            num_layers  = n_lstm_layers,
            batch_first = True,
            dropout     = dropout if n_lstm_layers > 1 else 0.0,
            bidirectional = False,          # ← v2 fix
        )

        self.post_lstm = _GRN(d_model, d_model * 2, d_model, dropout)
        self.attn      = _TemporalAttn(d_model, n_heads, dropout)
        self.ff_grn    = _GRN(d_model, d_model * 4, d_model, dropout)
        self.head_norm = nn.LayerNorm(d_model)
        self.head      = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, L, C)
        out : (B, H)  Close predictions in [0,1] space
        """
        # RevIN normalise
        x_norm = self.revin.normalize(x)            # (B, L, C)

        h = self.input_proj(x_norm)                 # (B, L, d_model)
        h = self.vsn(h)                             # (B, L, d_model)
        h, _ = self.lstm(h)                         # (B, L, d_model)
        h = self.post_lstm(h)                       # (B, L, d_model)
        h = self.attn(h)                            # (B, L, d_model)
        h = self.ff_grn(h)                          # (B, L, d_model)

        last = self.head_norm(h[:, -1, :])          # (B, d_model)
        out  = self.head(last)                      # (B, H)

        # RevIN de-normalise
        out  = self.revin.denormalize(out, self.close_idx)  # (B, H)
        return out


# ══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _ckpt(model_name: str, horizon: int, group: int = 5) -> str:
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    return os.path.join(MODEL_SAVE_DIR, f"{model_name.lower()}_v2_g{group}_nonsentiment_H{horizon}.pt")


def _build_model(model_name: str, horizon: int) -> nn.Module:
    if model_name == "PatchTST":
        return PatchTST(
            seq_len=SEQUENCE_LENGTH, horizon=horizon, n_feat=N_FEATURES,
            close_idx=CLOSE_IDX, patch_len=8, stride=4,
            d_model=64, n_heads=4, d_ff=128, n_layers=2, dropout=0.2,
        ).to(DEVICE)
    else:
        return TFT(
            seq_len=SEQUENCE_LENGTH, horizon=horizon, n_feat=N_FEATURES,
            close_idx=CLOSE_IDX, d_model=64, n_heads=4,
            n_lstm_layers=2, dropout=0.2,
        ).to(DEVICE)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING  —  v2: per-stock SEQUENTIAL  (matches FNSPID Transformer / TimesNet)
# ══════════════════════════════════════════════════════════════════════════════

def train_model(
    model_name:  str,
    stock_names: list[str],
    horizon:     int,
    skip_train:  bool = False,
    epochs:      int  = EPOCHS,
    group:       int  = 5,
) -> nn.Module:
    """
    Train PatchTST or TFT using per-stock sequential updates.

    For each stock in `stock_names`:
      1. Scale that stock's training data with its own MinMaxScaler.
      2. Build overlapping (stride=1) training windows.
      3. Fine-tune the shared model for `epochs` steps on those windows.
      4. Save checkpoint; next stock resumes from it.

    stock_names = training stocks (G5/G25/G50); eval always on PRED_STOCKS.
    """
    ckpt  = _ckpt(model_name, horizon, group)
    model = _build_model(model_name, horizon)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] {model_name} v2 G{group} H={horizon}: loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        print(f"  Resuming {model_name} v2 G{group} H={horizon} from checkpoint")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  {model_name} v2 | G{group} | H={horizon} | {n_params:,} params | {epochs} epochs/stock")

    # ── v2: iterate over stocks sequentially ─────────────────────────────────
    for stock in stock_names:
        raw_train, _ = _load_and_split(stock)
        scaler       = MinMaxScaler().fit(raw_train)
        train_sc     = scaler.transform(raw_train)

        # Overlapping windows (stride=1) for maximum data
        X, y = _create_sequences(train_sc, SEQUENCE_LENGTH, horizon, stride=1)
        n_windows = len(X)
        if n_windows == 0:
            print(f"  [skip] {model_name} H={horizon} | {stock}: no windows")
            continue

        X_t = torch.tensor(X).to(DEVICE)
        y_t = torch.tensor(y).to(DEVICE)

        ds = TensorDataset(X_t, y_t)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                        drop_last=False, num_workers=0)

        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        loss_fn   = nn.MSELoss()

        print(f"  {model_name} | H={horizon} | {stock} | {n_windows} windows")
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            running = 0.0
            for xb, yb in dl:
                optimizer.zero_grad(set_to_none=True)
                pred = model(xb)                          # (B, H)
                loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                running += loss.item()
            scheduler.step()

            if (ep + 1) % 25 == 0 or ep == epochs - 1:
                lr_now   = scheduler.get_last_lr()[0]
                avg_loss = running / max(len(dl), 1)
                print(
                    f"    Epoch {ep+1:3d}/{epochs}  "
                    f"loss={avg_loss:.6f}  lr={lr_now:.1e}  [{time.time()-t0:.0f}s]"
                )

        torch.save(model.state_dict(), ckpt)

    print(f"    Saved → {ckpt}")
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def eval_model(model: nn.Module, stock: str, horizon: int) -> Optional[dict]:
    """
    Evaluate on a single stock at a given horizon.

    Evaluation protocol (matches TimesNet):
    - MinMaxScaler fit on raw_train (no test leakage).
    - Overlapping test windows (stride=1).
    - Metrics in [0,1] MinMaxScaler space AND raw dollar space.
    """
    raw_train, raw_test = _load_and_split(stock)
    scaler   = MinMaxScaler().fit(raw_train)
    test_sc  = scaler.transform(raw_test)

    X_te, y_te = _create_sequences(test_sc, SEQUENCE_LENGTH, horizon, stride=1)
    if len(X_te) == 0:
        return None

    X_t = torch.tensor(X_te).to(DEVICE)

    model.eval()
    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()    # (N, H)

    y_true_flat = y_te.flatten()
    y_pred_flat = y_pred.flatten()

    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    r2  = r2_score(y_true_flat, y_pred_flat)

    t_raw = _inv_close(scaler, y_true_flat)
    p_raw = _inv_close(scaler, y_pred_flat)
    mae_r = mean_absolute_error(t_raw, p_raw)
    mse_r = mean_squared_error(t_raw, p_raw)
    r2_r  = r2_score(t_raw, p_raw)

    return {
        "n_test_windows": len(X_te),
        "n_pairs":        len(y_true_flat),
        "mae":    mae,  "mse":    mse,  "r2":    r2,
        "mae_raw": mae_r, "mse_raw": mse_r, "r2_raw": r2_r,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PatchTST v2 & TFT v2 — FNSPID nonsentiment extended horizons"
    )
    parser.add_argument("--models",     nargs="+", choices=["PatchTST", "TFT"],
                        default=["PatchTST", "TFT"])
    parser.add_argument("--horizons",   nargs="+", type=int, default=HORIZONS_TO_TRY, metavar="H")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs",     type=int, default=EPOCHS)
    parser.add_argument("--group",      type=int, choices=[5, 25, 50], default=5,
                        help="Training stock group: 5/25/50 (default: 5). "
                             "Eval always on KO/AMD/TSM/GOOG/WMT.")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    train_stocks = GROUP_STOCKS[args.group]
    horizons     = sorted(args.horizons)
    results      = []

    print(f"\nGroup-{args.group}: training on {len(train_stocks)} stocks")
    print(f"Eval stocks: {PRED_STOCKS}")

    for model_name in args.models:
        for horizon in horizons:
            print("=" * 60)
            print(f"  {model_name} v2  |  G{args.group}  |  Horizon H={horizon}")
            print("=" * 60)

            model = train_model(
                model_name  = model_name,
                stock_names = train_stocks,
                horizon     = horizon,
                skip_train  = args.skip_train,
                epochs      = args.epochs,
                group       = args.group,
            )

            for stock in PRED_STOCKS:
                m = eval_model(model, stock, horizon)
                if m is None:
                    print(f"  {stock} H={horizon}: SKIPPED (insufficient test data)")
                    results.append({
                        "group": args.group,
                        "model": model_name, "stock": stock,
                        "requested_horizon": horizon, "actual_horizon": horizon,
                        "skipped": True,
                        "n_test_windows": 0, "n_pairs": 0,
                        "mae": None, "mse": None, "r2": None,
                        "mae_raw": None, "mse_raw": None, "r2_raw": None,
                        "normalization": "MinMaxScaler+RevIN",
                    })
                    continue

                print(
                    "  {:4s} H={:3d} | MAE(sc)={:.6f}  MSE={:.6f}  R2={:+.4f} | MAE($)={:.4f}  (n={})".format(
                        stock, horizon,
                        m["mae"], m["mse"], m["r2"],
                        m["mae_raw"], m["n_pairs"],
                    )
                )
                results.append({
                    "group":             args.group,
                    "model":             model_name,
                    "stock":             stock,
                    "requested_horizon": horizon,
                    "actual_horizon":    horizon,
                    "skipped":           False,
                    "n_test_windows":    m["n_test_windows"],
                    "n_pairs":           m["n_pairs"],
                    "mae":     round(m["mae"],     8),
                    "mse":     round(m["mse"],     8),
                    "r2":      round(m["r2"],      6),
                    "mae_raw": round(m["mae_raw"], 4),
                    "mse_raw": round(m["mse_raw"], 4),
                    "r2_raw":  round(m["r2_raw"],  6),
                    "normalization": "MinMaxScaler+RevIN",
                })

    # ── Save CSV ───────────────────────────────────────────────────────────
    df  = pd.DataFrame(results)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(RESULTS_DIR, f"patchtst_tft_g{args.group}_{ts}.csv")
    df.to_csv(out, index=False)
    print("\nResults -> " + out)

    # ── Summary pivot ─────────────────────────────────────────────────────
    valid = df[~df["skipped"]].copy()
    if not valid.empty:
        pivot = (
            valid.groupby(["model", "actual_horizon"])["mae"]
            .mean()
            .reset_index()
            .pivot(index="model", columns="actual_horizon", values="mae")
        )
        pivot.columns.name = None
        pivot_path = os.path.join(RESULTS_DIR, f"summary_pivot_patchtst_tft_g{args.group}_{ts}.csv")
        pivot.to_csv(pivot_path)
        print("\nMean MAE (scaled) across stocks:")
        print(pivot.to_string())
        print("Pivot -> " + pivot_path)

        import glob
        tn_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "transformer_timesnet_*.csv")))
        if tn_files:
            tn    = pd.read_csv(tn_files[-1])
            tn_v  = tn[~tn["skipped"]]
            tn_mn = tn_v[tn_v.model == "TimesNet"].groupby("actual_horizon")["mae"].mean()
            print("\n  Delta vs TimesNet MAE (negative = BETTER):")
            for h in horizons:
                for mn in valid["model"].unique():
                    mv  = valid[valid.model == mn].groupby("actual_horizon")["mae"].mean().get(h)
                    tnv = tn_mn.get(h)
                    if mv is not None and tnv is not None:
                        delta = mv - tnv
                        pct   = 100.0 * delta / tnv
                        tag   = "BETTER" if delta < 0 else "worse"
                        print("  {:8s} H={:3d}: {:+.6f} ({:+.1f}%)  [{}]".format(
                            mn, h, delta, pct, tag))


if __name__ == "__main__":
    main()
