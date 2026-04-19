"""
tft_model.py
============
Enhanced TFT v3 — designed to beat all 6 FNSPID author models.

6 features [Volume, Open, High, Low, Close, avg_scaled].
PartialRevIN (price channels only; sentiment raw [0,1]).

Key advantages over FNSPID baselines:
  1. DEDICATED EXOGENOUS SENTIMENT PATHWAY: price (RevINed) and sentiment
     (raw) are projected separately through their own GRN networks.
  2. Price-derived gating: a sigmoid gate per timestep controls how much
     sentiment influence flows into the combined representation. The model
     learns WHEN sentiment matters (e.g. earnings days) vs when price
     dynamics dominate.
  3. Variable Selection Network (GRN-based) for price features.
  4. Deeper LSTM (3 layers) with residual gating.
  5. Interpretable multi-head causal attention.
  6. Multi-horizon output with quantile-like robustness (though we use MSE
     for apple-to-apple comparison).

Training: round-robin for G25/G50, Adam + CosineAnnealing, grad clip=1.0.

Usage:
    python tft_model.py --group 5 --horizons 3 10 50 100 200
"""

from __future__ import annotations
import os, sys, time, argparse
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from shared_utils import (
    DEVICE, USE_AMP, CHECKPOINT_DIR,
    EVAL_STOCKS, GROUP_STOCKS, HORIZONS_ALL,
    SEQ_LEN, BATCH_SIZE, EPOCHS_TFT, N_PRICE_FEAT,
    PT_PRICE_COLS, PT_CLOSE_IDX, PT_N_FEAT,
    set_sentiment_config, pt_load_split, make_seqs, eval_direct,
    make_row, print_result,
)

MODEL_NAME = "TFT"


# ══════════════════════════════════════════════════════════════════════════════
# PARTIAL REVIN
# ══════════════════════════════════════════════════════════════════════════════

class PartialRevIN(nn.Module):
    def __init__(self, n_price: int, eps: float = 1e-5):
        super().__init__()
        self.n_price = n_price
        self.eps     = eps
        self._mean: Optional[torch.Tensor] = None
        self._std:  Optional[torch.Tensor] = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        price = x[:, :, :self.n_price]
        rest  = x[:, :, self.n_price:]
        self._mean = price.mean(dim=1, keepdim=True)
        self._std  = (price.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt()
        ph = (price - self._mean) / self._std
        return torch.cat([ph, rest], dim=-1)

    def denormalize(self, y: torch.Tensor, ch: int) -> torch.Tensor:
        m = self._mean[:, 0, ch : ch + 1]
        s = self._std[:,  0, ch : ch + 1]
        return y * s + m


# ══════════════════════════════════════════════════════════════════════════════
# GRN (Gated Residual Network) + Temporal Attention
# ══════════════════════════════════════════════════════════════════════════════

class _GRN(nn.Module):
    """Gated Residual Network — core TFT building block."""
    def __init__(self, di, dh, do, dp=0.1, context_dim=None):
        super().__init__()
        self.fc1  = nn.Linear(di, dh)
        self.fc2  = nn.Linear(dh, do)
        self.gate = nn.Linear(dh, do)
        self.skip = nn.Linear(di, do) if di != do else nn.Identity()
        self.norm = nn.LayerNorm(do)
        self.dp   = nn.Dropout(dp)
        # Optional context vector (for static enrichment)
        self.ctx  = nn.Linear(context_dim, dh, bias=False) if context_dim else None

    def forward(self, x, context=None):
        h = F.elu(self.fc1(x))
        if self.ctx is not None and context is not None:
            h = h + self.ctx(context)
        return self.norm(self.skip(x) + self.dp(self.fc2(h) * torch.sigmoid(self.gate(h))))


class _TempAttn(nn.Module):
    """Causal interpretable multi-head attention."""
    def __init__(self, d, nh, dp):
        super().__init__()
        self.at = nn.MultiheadAttention(d, nh, dropout=dp, batch_first=True)
        self.n  = nn.LayerNorm(d)
        self.dp = nn.Dropout(dp)

    def forward(self, x):
        L = x.size(1)
        mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h, _ = self.at(x, x, x, attn_mask=mask, need_weights=False)
        return self.n(x + self.dp(h))


# ══════════════════════════════════════════════════════════════════════════════
# MODEL — Enhanced TFT v3
# ══════════════════════════════════════════════════════════════════════════════

class TFT(nn.Module):
    """
    TFT v3 — explicit exogenous sentiment gating (dedicated pathway).

    Price path  : PartialRevIN -> Linear(5, d_model) -> GRN variable selection
    Sentiment   : raw [0,1] -> Linear(1, d_sent) -> GRN
                  x sigmoid gate sigma(Linear(d_model, d_sent)) from price repr
                  -> concatenated back into combined representation
    Combine     : Linear(d_model + d_sent, d_model) -> LSTM -> GRN -> causal attn -> head

    The gate is per-timestep: at each t the model learns WHEN sentiment
    matters (e.g. earnings-day spike) vs when price dynamics dominate.
    """
    D_SENT = 24   # dedicated sentiment embedding dim (slightly larger for richer repr)

    def __init__(self, seq_len=50, horizon=3, n_feat=6, close_idx=4,
                 d_model=96, n_heads=4, n_lstm=3, dropout=0.15):
        super().__init__()
        self.ci    = close_idx
        d_sent     = self.D_SENT

        self.revin = PartialRevIN(n_price=N_PRICE_FEAT)

        # Price pathway — variable selection via GRN
        self.price_proj = nn.Linear(N_PRICE_FEAT, d_model)
        self.vsn        = _GRN(d_model, d_model * 2, d_model, dropout)

        # Sentiment pathway — separate projection, no RevIN
        self.sent_proj  = nn.Linear(1, d_sent)
        self.sent_grn   = _GRN(d_sent, d_sent * 2, d_sent, dropout)

        # Bidirectional gate: price context -> scalar gate for sentiment (per timestep)
        self.sent_gate  = nn.Sequential(
            nn.Linear(d_model, d_sent * 2),
            nn.GELU(),
            nn.Linear(d_sent * 2, d_sent),
            nn.Sigmoid(),
        )

        # Combine price + gated-sentiment -> d_model for LSTM
        self.combine    = nn.Linear(d_model + d_sent, d_model)
        self.combine_norm = nn.LayerNorm(d_model)

        # Temporal processing: deeper LSTM with residual
        self.lstm = nn.LSTM(d_model, d_model, n_lstm, batch_first=True,
                            dropout=dropout if n_lstm > 1 else 0.0)
        self.lstm_gate = _GRN(d_model, d_model * 2, d_model, dropout)

        # Post-LSTM processing
        self.post = _GRN(d_model, d_model * 2, d_model, dropout)
        self.attn = _TempAttn(d_model, n_heads, dropout)

        # Final feed-forward with skip connection
        self.ff   = _GRN(d_model, d_model * 4, d_model, dropout)
        self.hn   = nn.LayerNorm(d_model)

        # Prediction head with intermediate layer for robustness
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.revin.normalize(x)

        price_n = xn[:, :, :N_PRICE_FEAT]           # (B, L, 5)
        sent_r  = x[:, :, N_PRICE_FEAT:]            # (B, L, 1) — raw [0,1], NOT xn

        # Price pathway
        h_price = self.vsn(self.price_proj(price_n))   # (B, L, d_model)

        # Sentiment pathway with price-derived gate
        h_sent = self.sent_grn(self.sent_proj(sent_r))           # (B, L, d_sent)
        gate   = self.sent_gate(h_price)                         # (B, L, d_sent)
        h_sent = h_sent * gate                                   # gated sentiment

        # Combine and encode
        h = self.combine_norm(self.combine(torch.cat([h_price, h_sent], dim=-1)))

        # LSTM with gated residual
        lstm_out, _ = self.lstm(h)
        h = self.lstm_gate(lstm_out) + h   # residual connection

        # Attention + FF
        h = self.attn(self.post(h))
        h = self.ff(h)

        # Prediction from last timestep
        out = self.head(self.hn(h[:, -1, :]))
        return self.revin.denormalize(out, self.ci)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING — round-robin for G25/G50
# ══════════════════════════════════════════════════════════════════════════════

def train(train_stocks, group, horizon, skip_train, sent_tag="finbert"):
    ckpt = os.path.join(CHECKPOINT_DIR,
                        f"{MODEL_NAME}_v3_sentiment_{sent_tag}_g{group}_H{horizon}.pt")

    model = TFT(
        seq_len=SEQ_LEN, horizon=horizon, n_feat=PT_N_FEAT,
        close_idx=PT_CLOSE_IDX, d_model=96, n_heads=4,
        n_lstm=3, dropout=0.15,
    ).to(DEVICE)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] {MODEL_NAME} v3 G{group} H={horizon}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval(); return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    # Round-robin schedule
    n_rounds_map = {5: 1, 25: 3, 50: 5}
    n_rounds   = n_rounds_map.get(group, 1)
    ep_per_rnd = max(1, EPOCHS_TFT // n_rounds)

    n_p = sum(p.numel() for p in model.parameters())
    print(f"\n  {MODEL_NAME} v3 G{group} H={horizon} | {n_p:,} params | "
          f"{n_rounds} rounds x {ep_per_rnd} ep/stock")

    crit  = nn.MSELoss()
    amp_s = torch.amp.GradScaler(enabled=USE_AMP)

    # Pre-build datasets
    stock_datasets = []
    for stock in train_stocks:
        try:
            tr, _, _ = pt_load_split(stock, PT_PRICE_COLS)
        except Exception:
            continue
        X, y = make_seqs(tr, SEQ_LEN, horizon, close_idx=PT_CLOSE_IDX, stride=1)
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
            print(f" {stock}ok({time.time()-t0:.0f}s)", end="", flush=True)
        print(f"  [round {rnd+1} done, total {(time.time()-t_total)/60:.1f}min]")
        torch.save(model.state_dict(), ckpt)

    print(f"    Saved -> {os.path.basename(ckpt)}")
    model.eval(); return model


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description=f"{MODEL_NAME} sentiment model")
    parser.add_argument("--group",         type=int, choices=[5, 25, 50], default=5)
    parser.add_argument("--horizons",      nargs="+", type=int, default=HORIZONS_ALL)
    parser.add_argument("--skip-train",    action="store_true")
    parser.add_argument("--sentiment_tag", default="finbert")
    parser.add_argument("--sentiment_dir", default=None)
    args = parser.parse_args()

    set_sentiment_config(args.sentiment_tag, args.sentiment_dir)
    train_stocks = GROUP_STOCKS[args.group]
    horizons     = sorted(args.horizons)
    results      = []

    print(f"\n{'='*55}  {MODEL_NAME} v3  [G{args.group}]")
    for H in horizons:
        model = train(train_stocks, args.group, H, args.skip_train, args.sentiment_tag)
        for stock in EVAL_STOCKS:
            m = eval_direct(model, stock, H, PT_PRICE_COLS, PT_CLOSE_IDX)
            print_result(MODEL_NAME, stock, H, m)
            results.append(make_row(args.group, MODEL_NAME, stock, H,
                                    "MinMaxScaler+PartialRevIN+gated_sent", m))
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results_sentiment")
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(results_dir, f"{MODEL_NAME}_sentiment_{args.sentiment_tag}_g{args.group}_{ts}.csv")
    df.to_csv(out, index=False)
    print(f"\n  Results -> {out}")
    return results


if __name__ == "__main__":
    main()
