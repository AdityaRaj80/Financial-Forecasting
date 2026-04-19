"""
PatchTST and TFT — FNSPID Extended Horizon Evaluation  (norevIN)
=================================================================
Identical to run_patchtst_tft.py (v2) EXCEPT RevIN is completely removed.
Models receive raw MinMaxScaler-scaled input directly — same as the FNSPID
authors' Transformer and TimesNet.  This is the apple-to-apple comparison:
can PatchTST / TFT beat TimesNet on architecture alone?

NORMALIZATION (identical to FNSPID Transformer / TimesNet):
  - MinMaxScaler fit on training data, applied to test data
  - No RevIN inside the models
  - Metrics in MinMaxScaler [0,1] space AND raw dollar space

FEATURES (nonsentiment, same as FNSPID Transformer):
  - [Volume, Open, High, Low, Close]  →  5 features, Close at index 4

SEQUENCE LENGTH:  50  (same as FNSPID)
HORIZONS:         [3, 10, 50, 100, 200]
PRED_STOCKS:      ["KO", "AMD", "TSM", "GOOG", "WMT"]

─────────────────────────────────────────────────────────────────────────────
DIFFERENCES from run_patchtst_tft.py (RevIN version)
─────────────────────────────────────────────────────────────────────────────
• RevIN class REMOVED entirely.
• PatchTST.forward: raw x fed directly to channel-independent reshape.
• TFT.forward: raw x fed directly to input_proj.
• Checkpoint names: {model}_norevIN_nonsentiment_H{horizon}.pt
• CSV normalization label: "MinMaxScaler"

Usage (from BaselinesExtended/ directory):
    python run_patchtst_tft_norevIN.py                           # all models, all horizons
    python run_patchtst_tft_norevIN.py --models PatchTST
    python run_patchtst_tft_norevIN.py --models TFT --horizons 3 10 50
    python run_patchtst_tft_norevIN.py --skip-train              # eval only (needs checkpoints)
    python run_patchtst_tft_norevIN.py --epochs 150              # more training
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
# MODEL 1 : PatchTST  (norevIN)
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
    Channel-independent PatchTST — norevIN version.

    Identical to v2 except RevIN is removed: raw MinMaxScaler-scaled
    input is fed directly to the patch embedding (same as FNSPID authors).

    Architecture
    ------------
    PatchEmbed (channel-ind.) → 2× TransformerBlock → FlattenHead → (B, H)
    Close channel prediction head: Linear(n_patches × d_model → H)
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

        # No RevIN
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
        x   : (B, L, C)  MinMaxScaler-scaled (raw, no RevIN)
        out : (B, H)      predicted Close prices in MinMaxScaler [0,1] space
        """
        B, L, C = x.shape

        # Channel-independent reshape: (B, C, L) → (B*C, L)  — raw input, no RevIN
        xc = x.permute(0, 2, 1).contiguous().view(B * C, L)

        # Patch embed
        xc = self.patch_embed(xc)                                 # (B*C, n_patches, d_model)

        # Transformer encoder
        for blk in self.encoder:
            xc = blk(xc)
        xc = self.norm(xc)                                        # (B*C, n_patches, d_model)

        # Reshape to (B, C, n_patches * d_model)
        xc = xc.flatten(1).view(B, C, -1)

        # Use ONLY Close channel representation
        close_repr = xc[:, self.close_idx, :]                     # (B, n_patches * d_model)
        out = self.head(self.head_drop(close_repr))               # (B, H)

        return out


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 : TFT  (norevIN)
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
    Temporal Fusion Transformer — norevIN version.

    Identical to v2 except RevIN is removed: raw MinMaxScaler-scaled
    input is fed directly to input_proj (same as FNSPID authors).

    Pipeline
    --------
    Linear input proj → GRN variable selection →
    LSTM encoder → post-LSTM GRN →
    Causal temporal attention → GRN FF →
    Linear head [last timestep → H steps] → (B, H)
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

        # No RevIN
        self.input_proj = nn.Linear(n_feat, d_model)
        self.vsn        = _GRN(d_model, d_model * 2, d_model, dropout)

        # Unidirectional LSTM
        self.lstm = nn.LSTM(
            input_size  = d_model,
            hidden_size = d_model,
            num_layers  = n_lstm_layers,
            batch_first = True,
            dropout     = dropout if n_lstm_layers > 1 else 0.0,
            bidirectional = False,
        )

        self.post_lstm = _GRN(d_model, d_model * 2, d_model, dropout)
        self.attn      = _TemporalAttn(d_model, n_heads, dropout)
        self.ff_grn    = _GRN(d_model, d_model * 4, d_model, dropout)
        self.head_norm = nn.LayerNorm(d_model)
        self.head      = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, L, C)  MinMaxScaler-scaled (raw, no RevIN)
        out : (B, H)      Close predictions in [0,1] space
        """
        h = self.input_proj(x)                      # (B, L, d_model) — raw input, no RevIN
        h = self.vsn(h)                             # (B, L, d_model)
        h, _ = self.lstm(h)                         # (B, L, d_model)
        h = self.post_lstm(h)                       # (B, L, d_model)
        h = self.attn(h)                            # (B, L, d_model)
        h = self.ff_grn(h)                          # (B, L, d_model)

        last = self.head_norm(h[:, -1, :])          # (B, d_model)
        out  = self.head(last)                      # (B, H)

        return out


# ══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _ckpt(model_name: str, horizon: int) -> str:
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    return os.path.join(MODEL_SAVE_DIR, f"{model_name.lower()}_norevIN_nonsentiment_H{horizon}.pt")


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
# TRAINING  —  per-stock SEQUENTIAL  (matches FNSPID Transformer / TimesNet)
# ══════════════════════════════════════════════════════════════════════════════

def train_model(
    model_name:  str,
    stock_names: list[str],
    horizon:     int,
    skip_train:  bool = False,
    epochs:      int  = EPOCHS,
) -> nn.Module:
    """
    Train PatchTST or TFT (norevIN) using per-stock sequential updates.

    For each stock in `stock_names`:
      1. Scale that stock's training data with its own MinMaxScaler.
      2. Build overlapping (stride=1) training windows.
      3. Fine-tune the shared model for `epochs` steps on those windows.
      4. Save checkpoint; next stock resumes from it.

    Identical in spirit to FNSPID's Transformer and TimesNet training loops.
    """
    ckpt  = _ckpt(model_name, horizon)
    model = _build_model(model_name, horizon)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip-train] {model_name} norevIN H={horizon}: loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        print(f"  Resuming {model_name} norevIN H={horizon} from checkpoint")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  {model_name} norevIN | H={horizon} | {n_params:,} params | {epochs} epochs/stock")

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
        description="PatchTST & TFT (norevIN) — FNSPID nonsentiment extended horizons"
    )
    parser.add_argument("--models",     nargs="+", choices=["PatchTST", "TFT"],
                        default=["PatchTST", "TFT"])
    parser.add_argument("--horizons",   nargs="+", type=int, default=HORIZONS_TO_TRY, metavar="H")
    parser.add_argument("--stocks",     nargs="+", default=PRED_STOCKS)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs",     type=int, default=EPOCHS)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    horizons = sorted(args.horizons)
    results  = []

    for model_name in args.models:
        for horizon in horizons:
            print("=" * 60)
            print(f"  {model_name} norevIN  |  Horizon H={horizon}")
            print("=" * 60)

            model = train_model(
                model_name  = model_name,
                stock_names = args.stocks,
                horizon     = horizon,
                skip_train  = args.skip_train,
                epochs      = args.epochs,
            )

            for stock in PRED_STOCKS:
                m = eval_model(model, stock, horizon)
                if m is None:
                    print(f"  {stock} H={horizon}: SKIPPED (insufficient test data)")
                    results.append({
                        "model": model_name, "stock": stock,
                        "requested_horizon": horizon, "actual_horizon": horizon,
                        "skipped": True,
                        "n_test_windows": 0, "n_pairs": 0,
                        "mae": None, "mse": None, "r2": None,
                        "mae_raw": None, "mse_raw": None, "r2_raw": None,
                        "normalization": "MinMaxScaler",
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
                    "normalization": "MinMaxScaler",
                })

    # ── Save CSV ───────────────────────────────────────────────────────────
    df  = pd.DataFrame(results)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(RESULTS_DIR, "patchtst_tft_norevIN_" + ts + ".csv")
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
        pivot_path = os.path.join(RESULTS_DIR, "summary_pivot_patchtst_tft_norevIN_" + ts + ".csv")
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
