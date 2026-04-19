"""
transformer_model.py
====================
Exact FNSPID TST Transformer replica with sentiment.
6 features [Volume, Open, High, Low, Close, avg_scaled].
MinMaxScaler on price features; sentiment appended raw [0,1].

Architecture: d_model=32, q=8, v=8, h=8 heads, N=4 encoder+decoder layers,
              attention_size=50, dropout=0.1, d_ff=2048.
              Periodic positional encoding (period=24).
              Output: d_output=H (Close only, NOT H*6).

Training: Adam(lr=1e-3, wd=1e-4), CosineAnnealing, 100 epochs/stock,
          stride=1, batch=64, MSELoss, grad clip=1.0.

Usage:
    python transformer_model.py --group 5 --horizons 3 10 50 100 200
"""

from __future__ import annotations
import os, sys, time, argparse, math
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
    SEQ_LEN, BATCH_SIZE, EPOCHS_TRANSFORMER,
    TRANS_PRICE_COLS, TRANS_CLOSE_IDX, TRANS_ALL_COLS,
    set_sentiment_config, pt_load_split, make_seqs, eval_direct,
    make_row, print_result,
)

MODEL_NAME = "Transformer"


# ══════════════════════════════════════════════════════════════════════════════
# SUB-MODULES — verbatim from FNSPID
# ══════════════════════════════════════════════════════════════════════════════

def _reg_PE(length: int, d_model: int, period: int = 24) -> torch.Tensor:
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    return torch.sin(pos * 2 * math.pi / period).repeat(1, d_model)


def _local_mask(sz: int, attn_sz: int, device) -> torch.BoolTensor:
    i, j = np.indices((sz, sz))
    return torch.BoolTensor(np.abs(i - j) > attn_sz).to(device)


class _MHA(nn.Module):
    """Multi-head attention — exact FNSPID implementation."""
    def __init__(self, d, q, v, h, attn_size=None):
        super().__init__()
        self._h = h; self._as = attn_size
        self.Wq = nn.Linear(d, q*h); self.Wk = nn.Linear(d, q*h)
        self.Wv = nn.Linear(d, v*h); self.Wo = nn.Linear(h*v, d)

    def forward(self, q, k, v, mask=None):
        K = q.shape[1]
        Q  = torch.cat(self.Wq(q).chunk(self._h, -1), 0)
        K_ = torch.cat(self.Wk(k).chunk(self._h, -1), 0)
        V  = torch.cat(self.Wv(v).chunk(self._h, -1), 0)
        sc = torch.bmm(Q, K_.transpose(1, 2)) / math.sqrt(K)
        if self._as is not None:
            sc = sc.masked_fill(_local_mask(K, self._as, sc.device), float("-inf"))
        if mask == "subsequent":
            fm = torch.triu(torch.ones(K, K), diagonal=1).bool().to(sc.device)
            sc = sc.masked_fill(fm, float("-inf"))
        sc = F.softmax(sc, -1)
        return self.Wo(torch.cat(torch.bmm(sc, V).chunk(self._h, 0), -1))


class _PFF(nn.Module):
    """Position-wise feed-forward — d_ff=2048."""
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
        self.sa = _MHA(d, q, v, h, as_); self.ca = _MHA(d, q, v, h, as_)
        self.ff = _PFF(d)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.n3 = nn.LayerNorm(d)
        self.dp = nn.Dropout(dp)
    def forward(self, x, mem):
        x = self.n1(x + self.dp(self.sa(x, x, x, mask="subsequent")))
        x = self.n2(x + self.dp(self.ca(x, mem, mem)))
        return self.n3(x + self.dp(self.ff(x)))


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

class FNSPIDTransformer(nn.Module):
    """
    FNSPID TST Transformer — 6 features -> d_output=H (Close only).
    Sigmoid output, last timestep taken.
    """
    def __init__(self, d_input=6, d_model=32, d_output=3, q=8, v=8, h=8, N=4,
                 attn_size=50, dropout=0.1):
        super().__init__()
        self._dm = d_model
        self.enc = nn.ModuleList([_TSTEncoder(d_model, q, v, h, attn_size, dropout) for _ in range(N)])
        self.dec = nn.ModuleList([_TSTDecoder(d_model, q, v, h, attn_size, dropout) for _ in range(N)])
        self.emb = nn.Linear(d_input, d_model)
        self.lin = nn.Linear(d_model, d_output)

    def forward(self, x):              # x: (B, 50, 6)
        K  = x.shape[1]
        pe = _reg_PE(K, self._dm).to(x.device)
        enc = self.emb(x) + pe
        for layer in self.enc:
            enc = layer(enc)
        dec = enc + pe
        for layer in self.dec:
            dec = layer(dec, enc)
        return torch.sigmoid(self.lin(dec))[:, -1, :]   # (B, H)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train(train_stocks, group, horizon, skip_train, sent_tag="finbert"):
    n_feat   = len(TRANS_ALL_COLS)
    d_output = horizon
    ckpt     = os.path.join(CHECKPOINT_DIR,
                            f"{MODEL_NAME}_v2_sentiment_{sent_tag}_g{group}_H{horizon}.pt")

    model = FNSPIDTransformer(n_feat, 32, d_output, q=8, v=8, h=8,
                              N=4, attn_size=50, dropout=0.1).to(DEVICE)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] {MODEL_NAME} v2 G{group} H={horizon}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval(); return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    opt   = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_TRANSFORMER, eta_min=1e-5)
    crit  = nn.MSELoss()
    amp_s = torch.amp.GradScaler(enabled=USE_AMP)

    for stock in train_stocks:
        try:
            tr, _, _ = pt_load_split(stock, TRANS_PRICE_COLS)
        except Exception:
            continue
        X, y = make_seqs(tr, SEQ_LEN, horizon, close_idx=TRANS_CLOSE_IDX, stride=1)
        if len(X) == 0:
            continue
        Xt = torch.tensor(X)
        yt = torch.tensor(y)
        ds = TensorDataset(Xt, yt)
        dl = DataLoader(ds, BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=USE_AMP)
        t0 = time.time()
        print(f"  {MODEL_NAME} v2 H={horizon} | {stock} | {len(X)} windows | {EPOCHS_TRANSFORMER}ep")
        for ep in range(EPOCHS_TRANSFORMER):
            model.train()
            for xb, yb in dl:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    pred = model(xb)
                    loss = crit(pred, yb)
                amp_s.scale(loss).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp_s.step(opt); amp_s.update()
            sched.step()
            if (ep+1) % 25 == 0 or ep == EPOCHS_TRANSFORMER - 1:
                lr_now = sched.get_last_lr()[0]
                print(f"    ep {ep+1}/{EPOCHS_TRANSFORMER}  lr={lr_now:.1e}  [{time.time()-t0:.0f}s]")
        torch.save(model.state_dict(), ckpt)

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

    print(f"\n{'='*55}  {MODEL_NAME} v2  [G{args.group}]")
    for H in horizons:
        model = train(train_stocks, args.group, H, args.skip_train, args.sentiment_tag)
        for stock in EVAL_STOCKS:
            m = eval_direct(model, stock, H, TRANS_PRICE_COLS, TRANS_CLOSE_IDX)
            print_result(MODEL_NAME, stock, H, m)
            results.append(make_row(args.group, MODEL_NAME, stock, H,
                                    "MinMaxScaler+raw_sent_closeonly", m))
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
