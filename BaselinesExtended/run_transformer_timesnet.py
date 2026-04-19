"""
FNSPID Transformer and TimesNet — Extended Horizon Evaluation
=============================================================
Apple-to-apple replicas of the FNSPID Transformer and TimesNet
models evaluated across horizons H = [3, 10, 50, 100, 200].

TRANSFORMER — Exact replica of FNSPID's tst-based Transformer:
  - Custom TST architecture: embedding → 4 encoder layers → 4 decoder layers
    (decoder input = encoder output, not a separate target sequence)
  - d_input = 5 [Volume, Open, High, Low, Close] (nonsentiment)
  - d_model = 32, q = 8, v = 8, h = 8 heads, N = 4 layers
  - attention_size = 50 (local attention window), dropout = 0.1
  - pe = 'regular' (periodic positional encoding, period=24)
  - chunk_mode = None (standard full attention)
  - d_output = H × d_input (predicts all features for H steps)
  - Final: sigmoid activation, take last timestep output[:, -1, :]
  - Normalization: MinMaxScaler fit on train, applied to test
  - Sequences: stride = H (non-overlapping windows, exact original)
  - Optimizer: SGD(lr=0.001, momentum=0.9)
  - Training: 1 pass through PRED_STOCKS, 100 epochs per stock
  - Evaluation: Close price metrics in MinMaxScaler [0,1] space
                AND raw dollar space (inverse-transformed, clipped to [0,1])

TIMESNET — Exact replica of FNSPID's "TimesNet" (actually a 4-layer 1D CNN):
  - 4 × Conv1d(in_ch → 64, kernel=3, padding=1) + ReLU
  - Flatten → Linear(64 × 50, H)
  - d_input = 3 [Volume, Open, Close] (nonsentiment), Close at index 2
  - Normalization: MinMaxScaler fit on train, applied to test
  - Sequences: stride = 1 (overlapping windows, exact original)
  - Optimizer: Adam(lr=0.001)
  - Training: 1 round, 50 epochs per stock (exact original execution path*)
  - Evaluation: Close price metrics in MinMaxScaler [0,1] space

  * The original run.py has a `for i in range(3)` loop, but the `for name
    in names` block is indented UNDER `if i == 2`, meaning only the 3rd iteration
    (pred_flag=True → 50 epochs) actually trains.  Rounds 0 and 1 are no-ops.

Note: Both models train a SEPARATE checkpoint per horizon H because
d_output (Transformer) and the fc output size (TimesNet) depend on H.

Usage (from BaselinesExtended/ directory):
    python run_transformer_timesnet.py                      # all models, all horizons
    python run_transformer_timesnet.py --models Transformer
    python run_transformer_timesnet.py --models TimesNet --horizons 3 10
    python run_transformer_timesnet.py --skip-train         # eval only (needs checkpoints)
"""

from __future__ import annotations

import os
import sys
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

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ─────────────────────────────────────────────────────────────────────────────
# Paths  — same FNSPID integrated CSVs used by run_baselines_extended.py
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..",
    "FNSPID_Financial_News_Dataset",
    "dataset_test",
    "LSTM-for-Time-Series-Prediction",
    "data",
)
MODEL_SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")
RESULTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ─────────────────────────────────────────────────────────────────────────────
# Global config
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_TEST_SPLIT = 0.85
SEQUENCE_LENGTH  = 50        # look-back window (same as original FNSPID)
BATCH_SIZE       = 64        # same as FNSPID Transformer / TimesNet
HORIZONS_TO_TRY  = [3, 10, 50, 100, 200]
PRED_STOCKS      = ["KO", "AMD", "TSM", "GOOG", "WMT"]

# ── Training stock lists (mirrors run_baselines_gpu.py exactly) ───────────────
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

# Feature definitions (nonsentiment variants)
TRANSFORMER_FEATURES  = ["Volume", "Open", "High", "Low", "Close"]
TRANSFORMER_CLOSE_IDX = 4   # index of Close in TRANSFORMER_FEATURES

TIMESNET_FEATURES  = ["Volume", "Open", "Close"]
TIMESNET_CLOSE_IDX = 2      # index of Close in TIMESNET_FEATURES


# ══════════════════════════════════════════════════════════════════════════════
# TST MODULE
# Inline replica of FNSPID's tst/ package
# (multiHeadAttention.py, encoder.py, decoder.py,
#  positionwiseFeedForward.py, utils.py, transformer.py)
# ══════════════════════════════════════════════════════════════════════════════

# ── Utils ─────────────────────────────────────────────────────────────────────

def _generate_regular_PE(length: int, d_model: int, period: int = 24) -> torch.Tensor:
    """Periodic positional encoding (FNSPID's 'regular' PE).

    PE[pos, :] = sin(pos * 2π / period)  broadcast across all d_model dims.
    Shape: (length, d_model).
    """
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)   # (K, 1)
    PE  = torch.sin(pos * 2 * np.pi / period)                      # (K, 1)
    return PE.repeat(1, d_model)                                    # (K, d_model)


def _generate_local_map_mask(
    chunk_size: int,
    attention_size: int,
    mask_future: bool = False,
    device: torch.device = torch.device("cpu"),
) -> torch.BoolTensor:
    """Boolean mask: True where attention is blocked (outside local window)."""
    i, j = np.indices((chunk_size, chunk_size))
    if mask_future:
        local_map = (i - j > attention_size) ^ (j - i > 0)
    else:
        local_map = np.abs(i - j) > attention_size
    return torch.BoolTensor(local_map).to(device)


# ── Multi-Head Attention ───────────────────────────────────────────────────────

class _MultiHeadAttention(nn.Module):
    """Exact replica of FNSPID's tst/multiHeadAttention.py (base class).

    Projection dimensions:
        W_q, W_k : d_model → q * h
        W_v      : d_model → v * h
        W_o      : h * v   → d_model

    With FNSPID params (d_model=32, q=8, v=8, h=8):
        W_q/W_k : 32 → 64
        W_v     : 32 → 64
        W_o     : 64 → 32
    """

    def __init__(
        self,
        d_model: int,
        q: int,
        v: int,
        h: int,
        attention_size: Optional[int] = None,
    ):
        super().__init__()
        self._h              = h
        self._attention_size = attention_size
        self._W_q = nn.Linear(d_model, q * h)
        self._W_k = nn.Linear(d_model, q * h)
        self._W_v = nn.Linear(d_model, v * h)
        self._W_o = nn.Linear(h * v, d_model)
        self._scores: Optional[torch.Tensor] = None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[str] = None,
    ) -> torch.Tensor:
        """(batch, K, d_model) → (batch, K, d_model)."""
        K = query.shape[1]

        # Project and split heads by concatenating along batch dim
        queries = torch.cat(self._W_q(query).chunk(self._h, dim=-1), dim=0)
        keys    = torch.cat(self._W_k(key).chunk(self._h, dim=-1),   dim=0)
        values  = torch.cat(self._W_v(value).chunk(self._h, dim=-1), dim=0)

        # Scaled dot-product (note: divisor is sqrt(K), matching original)
        self._scores = torch.bmm(queries, keys.transpose(1, 2)) / np.sqrt(K)

        # Local attention mask
        if self._attention_size is not None:
            attn_mask = _generate_local_map_mask(
                K, self._attention_size, device=self._scores.device
            )
            self._scores = self._scores.masked_fill(attn_mask, float("-inf"))

        # Causal (future) mask
        if mask == "subsequent":
            future_mask = (
                torch.triu(torch.ones(K, K), diagonal=1)
                .bool()
                .to(self._scores.device)
            )
            self._scores = self._scores.masked_fill(future_mask, float("-inf"))

        self._scores = F.softmax(self._scores, dim=-1)
        attention    = torch.bmm(self._scores, values)

        # Re-merge heads
        attention_heads = torch.cat(attention.chunk(self._h, dim=0), dim=-1)
        return self._W_o(attention_heads)


# ── Feed-Forward ──────────────────────────────────────────────────────────────

class _PositionwiseFeedForward(nn.Module):
    """Exact replica of FNSPID's tst/positionwiseFeedForward.py.
    Two-layer MLP: d_model → d_ff → d_model, with ReLU.
    """

    def __init__(self, d_model: int, d_ff: int = 2048):
        super().__init__()
        self._linear1 = nn.Linear(d_model, d_ff)
        self._linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._linear2(F.relu(self._linear1(x)))


# ── Encoder ───────────────────────────────────────────────────────────────────

class _Encoder(nn.Module):
    """Exact replica of FNSPID's tst/encoder.py (chunk_mode=None variant)."""

    def __init__(
        self,
        d_model: int,
        q: int,
        v: int,
        h: int,
        attention_size: Optional[int] = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        self._selfAttention = _MultiHeadAttention(d_model, q, v, h, attention_size)
        self._feedForward   = _PositionwiseFeedForward(d_model)
        self._layerNorm1    = nn.LayerNorm(d_model)
        self._layerNorm2    = nn.LayerNorm(d_model)
        self._dropout       = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self._selfAttention(query=x, key=x, value=x)
        x = self._dropout(x)
        x = self._layerNorm1(x + residual)

        residual = x
        x = self._feedForward(x)
        x = self._dropout(x)
        x = self._layerNorm2(x + residual)
        return x


# ── Decoder ───────────────────────────────────────────────────────────────────

class _Decoder(nn.Module):
    """Exact replica of FNSPID's tst/decoder.py (chunk_mode=None variant)."""

    def __init__(
        self,
        d_model: int,
        q: int,
        v: int,
        h: int,
        attention_size: Optional[int] = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        self._selfAttention           = _MultiHeadAttention(d_model, q, v, h, attention_size)
        self._encoderDecoderAttention = _MultiHeadAttention(d_model, q, v, h, attention_size)
        self._feedForward             = _PositionwiseFeedForward(d_model)
        self._layerNorm1 = nn.LayerNorm(d_model)
        self._layerNorm2 = nn.LayerNorm(d_model)
        self._layerNorm3 = nn.LayerNorm(d_model)
        self._dropout    = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # Masked self-attention (decoder reads its own sequence causally)
        residual = x
        x = self._selfAttention(query=x, key=x, value=x, mask="subsequent")
        x = self._dropout(x)
        x = self._layerNorm1(x + residual)

        # Cross-attention to encoder memory
        residual = x
        x = self._encoderDecoderAttention(query=x, key=memory, value=memory)
        x = self._dropout(x)
        x = self._layerNorm2(x + residual)

        # Feed-forward
        residual = x
        x = self._feedForward(x)
        x = self._dropout(x)
        x = self._layerNorm3(x + residual)
        return x


# ── Transformer ───────────────────────────────────────────────────────────────

class FNSPIDTransformer(nn.Module):
    """
    Exact replica of FNSPID's Transformer (tst/transformer.py).

    Key implementation notes (from original source):
    ─────────────────────────────────────────────────
    1. Input  (B, K=50, d_input) → Linear embedding → (B, K, d_model)
    2. Add 'regular' positional encoding (sinusoidal with period=24)
    3. Pass through N=4 Encoder layers
    4. Decoder INPUT is set to encoder OUTPUT  (decoding = encoding)
       ← NOT a separate target sequence; this is the FNSPID design
    5. Add positional encoding to decoding again
    6. Pass through N=4 Decoder layers (self-attn + cross-attn to encoder)
    7. Linear: d_model → d_output  (d_output = H × d_input)
    8. Sigmoid activation
    9. Take LAST TIMESTEP: output[:, -1, :]  → (B, d_output)
   10. Training: reshape to (B, H, d_input), MSE loss vs. (B, H, d_input) targets
    """

    def __init__(
        self,
        d_input: int,
        d_model: int,
        d_output: int,
        q: int = 8,
        v: int = 8,
        h: int = 8,
        N: int = 4,
        attention_size: int = 50,
        dropout: float = 0.1,
    ):
        super().__init__()
        self._d_model = d_model

        self.layers_encoding = nn.ModuleList(
            [_Encoder(d_model, q, v, h, attention_size, dropout) for _ in range(N)]
        )
        self.layers_decoding = nn.ModuleList(
            [_Decoder(d_model, q, v, h, attention_size, dropout) for _ in range(N)]
        )
        self._embedding = nn.Linear(d_input, d_model)
        self._linear    = nn.Linear(d_model, d_output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, K, d_input)

        Returns
        -------
        (batch, d_output)  where d_output = H × d_input
        """
        K = x.shape[1]

        # ── Encode ───────────────────────────────────────────────────────────
        encoding = self._embedding(x)                        # (B, K, d_model)
        pe       = _generate_regular_PE(K, self._d_model).to(x.device)
        encoding = encoding + pe

        for layer in self.layers_encoding:
            encoding = layer(encoding)

        # ── Decode ───────────────────────────────────────────────────────────
        # FNSPID design: decoder starts from encoder output
        decoding = encoding
        pe       = _generate_regular_PE(K, self._d_model).to(x.device)
        decoding = decoding + pe

        for layer in self.layers_decoding:
            decoding = layer(decoding, encoding)

        # ── Output ───────────────────────────────────────────────────────────
        output = self._linear(decoding)        # (B, K, d_output)
        output = torch.sigmoid(output)
        return output[:, -1, :]               # (B, d_output) — last timestep


# ══════════════════════════════════════════════════════════════════════════════
# TIMESNET MODEL
# Inline replica of FNSPID's TimesNet (actually a 4-layer 1D CNN)
# ══════════════════════════════════════════════════════════════════════════════

class FNSPIDTimesNet(nn.Module):
    """
    Exact replica of FNSPID's "TimesNet" class (TimesNet-for-Time-Series-Prediction/run.py).

    Note: This is NOT the real TimesNet (Wu et al. 2023).
    It is a simple 4-layer 1D CNN relabeled as "TimesNet" in the FNSPID paper.

    Architecture:
        4 × Conv1d(in_ch → 64, kernel=3, padding=1) + ReLU
        Flatten
        Linear(64 × sequence_length, output_length)

    Input format: (batch, in_channels, sequence_length)  ← channels-first for Conv1d
    """

    def __init__(
        self,
        input_features: int,
        sequence_length: int,
        output_length: int,
        num_layers: int = 4,
    ):
        super().__init__()
        self.conv_layers = nn.ModuleList()
        for i in range(num_layers):
            in_ch = input_features if i == 0 else 64
            self.conv_layers.append(nn.Conv1d(in_ch, 64, kernel_size=3, padding=1))
        self.flatten = nn.Flatten()
        self.dense   = nn.Linear(64 * sequence_length, output_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, in_channels, sequence_length)  ← channels first

        Returns
        -------
        (batch, output_length)
        """
        for conv in self.conv_layers:
            x = F.relu(conv(x))
        x = self.flatten(x)       # (B, 64 * seq_len)
        return self.dense(x)      # (B, output_length)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def _load_and_split(stock: str, feature_cols: list[str]):
    """
    Load FNSPID integrated CSV for a stock, drop NaN rows,
    apply 85/15 chronological train/test split.

    Returns raw_train, raw_test  (numpy float64 arrays, unscaled).
    """
    csv_path = os.path.join(DATA_DIR, f"{stock}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=feature_cols).reset_index(drop=True)

    i_split   = int(len(df) * TRAIN_TEST_SPLIT)
    raw_train = df[feature_cols].values[:i_split].astype(float)
    raw_test  = df[feature_cols].values[i_split:].astype(float)
    return raw_train, raw_test


def _create_sequences(
    data: np.ndarray,
    input_length: int,
    output_length: int,
    close_idx: Optional[int] = None,
    stride: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) pairs by sliding a window over `data`.

    Parameters
    ----------
    data         : (N, n_features) — already MinMaxScaler-normalized
    input_length : look-back window size (50)
    output_length: prediction horizon H
    close_idx    : if given, y contains only this column (scalar per step);
                   otherwise y contains all features
    stride       : window step size.  Default = output_length (non-overlapping).

    Returns
    -------
    X : (n_windows, input_length, n_features)
    y : (n_windows, output_length) or (n_windows, output_length, n_features)
    """
    if stride is None:
        stride = output_length
    X, y = [], []
    for i in range(0, len(data) - input_length - output_length + 1, stride):
        X.append(data[i : i + input_length])
        future = data[i + input_length : i + input_length + output_length]
        if close_idx is not None:
            y.append(future[:, close_idx])   # (H,)
        else:
            y.append(future)                 # (H, n_features)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _transformer_ckpt(horizon: int, group: int = 5) -> str:
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    return os.path.join(MODEL_SAVE_DIR, f"transformer_g{group}_nonsentiment_H{horizon}.pt")


def _timesnet_ckpt(horizon: int, group: int = 5) -> str:
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    return os.path.join(MODEL_SAVE_DIR, f"timesnet_g{group}_nonsentiment_H{horizon}.pt")


# ══════════════════════════════════════════════════════════════════════════════
# TRANSFORMER TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def _build_transformer(horizon: int) -> FNSPIDTransformer:
    n_feat   = len(TRANSFORMER_FEATURES)
    d_output = horizon * n_feat
    return FNSPIDTransformer(
        d_input=n_feat, d_model=32, d_output=d_output,
        q=8, v=8, h=8, N=4, attention_size=50, dropout=0.1,
    ).to(DEVICE)


def train_transformer(
    stock_names: list[str],
    horizon: int,
    skip_train: bool = False,
    epochs: int = 100,
    group: int = 5,
) -> FNSPIDTransformer:
    """
    Train FNSPID Transformer at a given horizon.

    Mirrors original run.py (Transformer-for-Time-Series-Prediction):
    ─ 1 pass over all stocks in sequence  (original: for i in range(1,2))
    ─ 100 epochs per stock (pred_flag=True → epochs=100 in original)
    ─ SGD(lr=0.001, momentum=0.9)
    ─ Shared checkpoint loaded/saved between stocks
    ─ Non-overlapping input windows (stride = horizon)
    ─ Loss over all features × H future steps
    ─ stock_names = training stocks (G5/G25/G50); eval always on PRED_STOCKS
    """
    n_feat = len(TRANSFORMER_FEATURES)
    ckpt   = _transformer_ckpt(horizon, group)

    model = _build_transformer(horizon)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] Transformer H={horizon}: loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    # Resume from existing checkpoint if available
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        print(f"  Resuming Transformer H={horizon} from {ckpt}")

    loss_fn   = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    for stock in stock_names:
        raw_train, _ = _load_and_split(stock, TRANSFORMER_FEATURES)
        scaler        = MinMaxScaler().fit(raw_train)
        train_scaled  = scaler.transform(raw_train)

        # Non-overlapping windows: stride = horizon  (exact original)
        X_tr, y_tr = _create_sequences(
            train_scaled, SEQUENCE_LENGTH, horizon,
            close_idx=None,   # all features
            stride=horizon,
        )
        n_windows = len(X_tr)
        if n_windows == 0:
            print(f"  [skip train] Transformer | {stock} | H={horizon}: no windows")
            continue

        X_t = torch.tensor(X_tr).to(DEVICE)   # (N, 50, n_feat)
        y_t = torch.tensor(y_tr).to(DEVICE)   # (N, H, n_feat)

        ds = TensorDataset(X_t, y_t)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        model.train()
        print(f"  Transformer | H={horizon} | {stock} | {n_windows} windows | {epochs} epochs")
        t0 = time.time()
        for ep in range(epochs):
            running = 0.0
            for xb, yb in dl:
                optimizer.zero_grad()
                pred = model(xb)                              # (B, H*n_feat)
                pred_r = pred.view(pred.size(0), horizon, n_feat)  # (B, H, n_feat)
                loss = loss_fn(yb, pred_r)
                loss.backward()
                optimizer.step()
                running += loss.item()
            if (ep + 1) % 25 == 0 or ep == epochs - 1:
                elapsed = time.time() - t0
                print(f"    Epoch {ep+1:3d}/{epochs}  loss={running/max(len(dl),1):.6f}  [{elapsed:.1f}s]")

        torch.save(model.state_dict(), ckpt)
        print(f"    Saved → {ckpt}")

    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# TRANSFORMER EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def eval_transformer(
    model: FNSPIDTransformer,
    stock: str,
    horizon: int,
) -> Optional[dict]:
    """
    Evaluate Transformer on a single stock at a given horizon.

    Metrics returned:
    ─ mae_scaled / mse_scaled / r2_scaled : Close price, MinMaxScaler [0,1] space
    ─ mae_raw / mse_raw / r2_raw          : Close price, inverse-transformed dollars
      (predictions clipped to [0,1] before inverse_transform, per original)
    """
    n_feat = len(TRANSFORMER_FEATURES)

    raw_train, raw_test = _load_and_split(stock, TRANSFORMER_FEATURES)
    scaler       = MinMaxScaler().fit(raw_train)
    test_scaled  = scaler.transform(raw_test)

    X_te, y_te = _create_sequences(
        test_scaled, SEQUENCE_LENGTH, horizon,
        close_idx=None,   # all features
        stride=horizon,   # non-overlapping (exact original)
    )
    if len(X_te) == 0:
        return None

    ds = TensorDataset(torch.tensor(X_te).to(DEVICE))
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    model.eval()
    preds_list = []
    with torch.no_grad():
        for (xb,) in dl:
            p = model(xb)                                    # (B, H*n_feat)
            preds_list.append(p.cpu().numpy())

    preds = np.concatenate(preds_list, axis=0)               # (N, H*n_feat)
    preds = preds.reshape(-1, horizon, n_feat)               # (N, H, n_feat)

    # ── Scaled metrics (Close only) ───────────────────────────────────────────
    P_close_s = preds[:, :, TRANSFORMER_CLOSE_IDX].flatten()
    T_close_s = y_te[:, :, TRANSFORMER_CLOSE_IDX].flatten()

    mae_s = mean_absolute_error(T_close_s, P_close_s)
    mse_s = mean_squared_error(T_close_s,  P_close_s)
    r2_s  = r2_score(T_close_s,            P_close_s)

    # ── Raw metrics: inverse-transform, Close only (per FNSPID eval_model) ────
    P_flat    = preds.reshape(-1, n_feat)
    T_flat    = y_te.reshape(-1, n_feat)
    P_clipped = np.clip(P_flat, 0.0, 1.0)   # clip before inverse, per original

    raw_pred = scaler.inverse_transform(P_clipped)
    raw_true = scaler.inverse_transform(T_flat)

    P_close_r = raw_pred[:, TRANSFORMER_CLOSE_IDX]
    T_close_r = raw_true[:, TRANSFORMER_CLOSE_IDX]

    mae_r = mean_absolute_error(T_close_r, P_close_r)
    mse_r = mean_squared_error(T_close_r,  P_close_r)
    r2_r  = r2_score(T_close_r,            P_close_r)

    return {
        "n_test_windows": len(X_te),
        "n_pairs":        len(P_close_s),
        "mae_scaled":     mae_s,
        "mse_scaled":     mse_s,
        "r2_scaled":      r2_s,
        "mae_raw":        mae_r,
        "mse_raw":        mse_r,
        "r2_raw":         r2_r,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TIMESNET TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def _build_timesnet(horizon: int) -> FNSPIDTimesNet:
    n_feat = len(TIMESNET_FEATURES)
    return FNSPIDTimesNet(n_feat, SEQUENCE_LENGTH, horizon, num_layers=4).to(DEVICE)


def train_timesnet(
    stock_names: list[str],
    horizon: int,
    skip_train: bool = False,
    group: int = 5,
) -> FNSPIDTimesNet:
    """
    Train FNSPID TimesNet at a given horizon.

    Mirrors original run.py (TimesNet-for-Time-Series-Prediction) EXACTLY:
    ─ The original has `for i in range(3)` with `for name in names` indented
      UNDER `if i == 2` — so only the 3rd iteration actually runs.
    ─ In that iteration: pred_flag=True → epochs=50
    ─ Result: 1 round of 50 epochs per stock  (NOT 250 epochs).
    ─ Overlapping input windows (stride=1, exact original)
    ─ Adam(lr=0.001)
    ─ Loss on Close price only (index 2 of [Volume, Open, Close])
    ─ stock_names = training stocks (G5/G25/G50); eval always on PRED_STOCKS
    """
    epochs = 50  # exact original: pred_flag=True → 50 epochs
    model  = _build_timesnet(horizon)
    ckpt   = _timesnet_ckpt(horizon, group)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] TimesNet H={horizon}: loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    # Resume from existing checkpoint if available
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        print(f"  Resuming TimesNet H={horizon} from {ckpt}")

    loss_fn   = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"\n  TimesNet H={horizon} — 1 round ({epochs} epochs/stock, exact original)")

    for stock in stock_names:
        raw_train, _ = _load_and_split(stock, TIMESNET_FEATURES)
        scaler        = MinMaxScaler().fit(raw_train)
        train_scaled  = scaler.transform(raw_train)

        # Overlapping windows: stride=1  (exact original)
        X_tr, y_tr = _create_sequences(
            train_scaled, SEQUENCE_LENGTH, horizon,
            close_idx=TIMESNET_CLOSE_IDX,
            stride=1,
        )
        n_windows = len(X_tr)
        if n_windows == 0:
            print(f"  [skip train] TimesNet | {stock} | H={horizon}: no windows")
            continue

        # TimesNet Conv1d: transpose to channels-first (B, n_feat, seq_len)
        X_t = torch.tensor(X_tr).transpose(1, 2).to(DEVICE)  # (N, n_feat, 50)
        y_t = torch.tensor(y_tr).to(DEVICE)                   # (N, H)

        # Manual batching to match original (int division, drops remainder)
        n_batches = max(1, n_windows // BATCH_SIZE)

        model.train()
        print(f"  TimesNet | {stock} | {n_windows} windows | {epochs} ep")
        t0 = time.time()
        for ep in range(epochs):
            total_loss = 0.0
            for b in range(n_batches):
                s, e = b * BATCH_SIZE, (b + 1) * BATCH_SIZE
                xb = X_t[s:e]
                yb = y_t[s:e]
                pred = model(xb)
                loss = loss_fn(pred, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (ep + 1) % 25 == 0 or ep == epochs - 1:
                elapsed = time.time() - t0
                print(f"    Epoch {ep+1:3d}/{epochs}  loss={total_loss/n_batches:.6f}  [{elapsed:.1f}s]")

    torch.save(model.state_dict(), ckpt)
    print(f"  Saved → {ckpt}")

    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# TIMESNET EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def eval_timesnet(
    model: FNSPIDTimesNet,
    stock: str,
    horizon: int,
) -> Optional[dict]:
    """
    Evaluate TimesNet on a single stock at a given horizon.

    Metrics:
    ─ mae / mse / r2 : Close price in MinMaxScaler [0,1] space
    ─ mae_raw / mse_raw / r2_raw : Close price in dollars (inverse-transformed)

    Overlapping test windows (stride=1) following original eval.
    """
    raw_train, raw_test = _load_and_split(stock, TIMESNET_FEATURES)
    scaler       = MinMaxScaler().fit(raw_train)
    test_scaled  = scaler.transform(raw_test)

    X_te, y_te = _create_sequences(
        test_scaled, SEQUENCE_LENGTH, horizon,
        close_idx=TIMESNET_CLOSE_IDX,
        stride=1,   # overlapping (exact original)
    )
    if len(X_te) == 0:
        return None

    # channels-first
    X_t = torch.tensor(X_te).transpose(1, 2).to(DEVICE)

    model.eval()
    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()   # (N, H)

    y_test_flat = y_te.flatten()
    y_pred_flat = y_pred.flatten()

    mae = mean_absolute_error(y_test_flat, y_pred_flat)
    mse = mean_squared_error(y_test_flat,  y_pred_flat)
    r2  = r2_score(y_test_flat,            y_pred_flat)

    # Raw dollar metrics: inverse-transform via dummy full-feature array
    n_feat = len(TIMESNET_FEATURES)
    N_flat = len(y_test_flat)

    def _inv_close(vals: np.ndarray) -> np.ndarray:
        """Inverse-transform scalar Close values using the stock's scaler."""
        dummy              = np.zeros((len(vals), n_feat), dtype=np.float32)
        dummy[:, TIMESNET_CLOSE_IDX] = vals
        return scaler.inverse_transform(dummy)[:, TIMESNET_CLOSE_IDX]

    t_raw = _inv_close(y_test_flat)
    p_raw = _inv_close(y_pred_flat)

    mae_r = mean_absolute_error(t_raw, p_raw)
    mse_r = mean_squared_error(t_raw,  p_raw)
    r2_r  = r2_score(t_raw,            p_raw)

    return {
        "n_test_windows": len(X_te),
        "n_pairs":        N_flat,
        "mae":    mae,
        "mse":    mse,
        "r2":     r2,
        "mae_raw": mae_r,
        "mse_raw": mse_r,
        "r2_raw":  r2_r,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="FNSPID Transformer & TimesNet extended-horizon evaluation"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Transformer", "TimesNet"],
        choices=["Transformer", "TimesNet"],
        help="Which models to run (default: both)",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=HORIZONS_TO_TRY,
        help=f"Prediction horizons (default: {HORIZONS_TO_TRY})",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load existing checkpoints, skip training",
    )
    parser.add_argument(
        "--group",
        type=int,
        choices=[5, 25, 50],
        default=5,
        help="Training stock group size: 5/25/50 (default: 5). "
             "Training uses G5/G25/G50 stocks; evaluation always on KO/AMD/TSM/GOOG/WMT.",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR,    exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    train_stocks = GROUP_STOCKS[args.group]
    horizons     = sorted(args.horizons)
    results      = []

    print(f"\nGroup-{args.group}: training on {len(train_stocks)} stocks")
    print(f"Eval stocks: {PRED_STOCKS}")

    total_start = time.time()

    for model_name in args.models:
        print(f"\n{'='*65}")
        print(f"  MODEL: {model_name}  [Group-{args.group}]")
        print(f"{'='*65}")

        for horizon in horizons:
            print(f"\n{'-'*40}")
            print(f"  Horizon H = {horizon}")
            print(f"{'-'*40}")

            # ── Train ──────────────────────────────────────────────────────
            if model_name == "Transformer":
                model = train_transformer(
                    train_stocks, horizon,
                    skip_train=args.skip_train, group=args.group,
                )
            else:  # TimesNet
                model = train_timesnet(
                    train_stocks, horizon,
                    skip_train=args.skip_train, group=args.group,
                )

            # ── Evaluate ───────────────────────────────────────────────────
            for stock in PRED_STOCKS:
                if model_name == "Transformer":
                    m = eval_transformer(model, stock, horizon)
                else:
                    m = eval_timesnet(model, stock, horizon)

                if m is None:
                    print(f"  {stock} H={horizon}: SKIPPED (insufficient test windows)")
                    row = {
                        "group": args.group,
                        "model": model_name, "stock": stock,
                        "requested_horizon": horizon, "actual_horizon": horizon,
                        "skipped": True,
                        "n_test_windows": 0, "n_pairs": 0,
                        "mae": None, "mse": None, "r2": None,
                        "mae_raw": None, "mse_raw": None, "r2_raw": None,
                        "normalization": "MinMaxScaler",
                    }
                    results.append(row)
                    continue

                if model_name == "Transformer":
                    mae_sc, mse_sc, r2_sc = m["mae_scaled"], m["mse_scaled"], m["r2_scaled"]
                    mae_r,  mse_r,  r2_r  = m["mae_raw"],   m["mse_raw"],   m["r2_raw"]
                    print(
                        f"  {stock:4s} H={horizon:3d} | "
                        f"MAE(scaled)={mae_sc:.6f}  MSE={mse_sc:.6f}  R²={r2_sc:.4f} | "
                        f"MAE(raw $)={mae_r:.4f}  (n={m['n_pairs']})"
                    )
                else:
                    mae_sc, mse_sc, r2_sc = m["mae"], m["mse"], m["r2"]
                    mae_r,  mse_r,  r2_r  = m["mae_raw"], m["mse_raw"], m["r2_raw"]
                    print(
                        f"  {stock:4s} H={horizon:3d} | "
                        f"MAE(scaled)={mae_sc:.6f}  MSE={mse_sc:.6f}  R²={r2_sc:.4f} | "
                        f"MAE(raw $)={mae_r:.4f}  (n={m['n_pairs']})"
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
                    "mae":               round(mae_sc, 8),
                    "mse":               round(mse_sc, 8),
                    "r2":                round(r2_sc,  6),
                    "mae_raw":           round(mae_r,  4),
                    "mse_raw":           round(mse_r,  4),
                    "r2_raw":            round(r2_r,   6),
                    "normalization":     "MinMaxScaler",
                })

    # ── Save results ───────────────────────────────────────────────────────────
    df  = pd.DataFrame(results)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(RESULTS_DIR, f"transformer_timesnet_g{args.group}_{ts}.csv")
    df.to_csv(out, index=False)

    total_elapsed = time.time() - total_start
    print(f"\nResults saved → {out}")
    print(f"Total runtime: {total_elapsed/60:.1f} minutes")

    # ── Summary pivot ──────────────────────────────────────────────────────────
    valid_df = df[df["skipped"] == False].copy()
    if not valid_df.empty:
        print("\n" + "=" * 80)
        print("SUMMARY — Mean MAE (MinMaxScaler-normalized Close) across 5 stocks")
        print("=" * 80)
        pivot = (
            valid_df
            .groupby(["model", "requested_horizon"])["mae"]
            .mean()
            .unstack("requested_horizon")
        )
        print(pivot.to_string(float_format=lambda x: f"{x:.6f}"))

        pivot_path = os.path.join(RESULTS_DIR, f"summary_pivot_tf_tn_{ts}.csv")
        pivot.to_csv(pivot_path)
        print(f"\nPivot table saved → {pivot_path}")

        # Also print raw-dollar summary
        print("\n" + "=" * 80)
        print("SUMMARY — Mean MAE (raw $ Close price) across 5 stocks")
        print("=" * 80)
        pivot_raw = (
            valid_df
            .groupby(["model", "requested_horizon"])["mae_raw"]
            .mean()
            .unstack("requested_horizon")
        )
        print(pivot_raw.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
