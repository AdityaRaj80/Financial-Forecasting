"""
timesnet_model.py
=================
Exact FNSPID 'TimesNet' replica — actually a 4-layer 1D CNN (NOT the real
TimesNet paper by Wu et al. 2023).

4 features [Volume, Open, Close, avg_scaled].
MinMaxScaler on price features; sentiment appended raw [0,1].
Input: (B, 4, 50) channels-first for Conv1d.
Output: (B, H).

Training: Adam(lr=0.001), 50 epochs/stock, stride=1, batch=64, MSELoss.

Usage:
    python timesnet_model.py --group 5 --horizons 3 10 50 100 200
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

sys.path.insert(0, os.path.dirname(__file__))
from shared_utils import (
    DEVICE, USE_AMP, CHECKPOINT_DIR,
    EVAL_STOCKS, GROUP_STOCKS, HORIZONS_ALL,
    SEQ_LEN, BATCH_SIZE, EPOCHS_TIMESNET,
    TN_PRICE_COLS, TN_CLOSE_IDX, TN_ALL_COLS,
    set_sentiment_config, pt_load_split, make_seqs, eval_direct,
    make_row, print_result,
)

MODEL_NAME = "TimesNet"


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

class FNSPIDTimesNet(nn.Module):
    """
    FNSPID 'TimesNet' 4-layer 1D CNN — 4 features [Volume, Open, Close, sent].
    Input: (B, 4, 50) channels-first.
    Output: (B, H).
    """
    def __init__(self, n_feat: int, horizon: int):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(n_feat if i == 0 else 64, 64, 3, padding=1)
            for i in range(4)
        ])
        self.flat = nn.Flatten()
        self.fc   = nn.Linear(64 * SEQ_LEN, horizon)

    def forward(self, x):              # x: (B, 4, 50)
        for c in self.convs:
            x = F.relu(c(x))
        return self.fc(self.flat(x))


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train(train_stocks, group, horizon, skip_train, sent_tag="finbert"):
    n_feat = len(TN_ALL_COLS)
    ckpt   = os.path.join(CHECKPOINT_DIR,
                          f"{MODEL_NAME}_sentiment_{sent_tag}_g{group}_H{horizon}.pt")
    model  = FNSPIDTimesNet(n_feat, horizon).to(DEVICE)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] {MODEL_NAME} G{group} H={horizon}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval(); return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    opt  = optim.Adam(model.parameters(), lr=0.001)
    crit = nn.MSELoss()

    for stock in train_stocks:
        try:
            tr, _, _ = pt_load_split(stock, TN_PRICE_COLS)
        except Exception:
            continue
        X, y = make_seqs(tr, SEQ_LEN, horizon, close_idx=TN_CLOSE_IDX, stride=1)
        if len(X) == 0:
            continue
        Xt = torch.tensor(X).transpose(1, 2).to(DEVICE)   # channels-first
        yt = torch.tensor(y).to(DEVICE)
        n_batches = max(1, len(Xt) // BATCH_SIZE)
        t0 = time.time()
        print(f"  {MODEL_NAME} H={horizon} | {stock} | {len(X)} windows | {EPOCHS_TIMESNET}ep")
        model.train()
        for ep in range(EPOCHS_TIMESNET):
            for b in range(n_batches):
                s, e = b * BATCH_SIZE, (b + 1) * BATCH_SIZE
                pred = model(Xt[s:e])
                loss = crit(pred, yt[s:e])
                opt.zero_grad(); loss.backward(); opt.step()
            if (ep+1) % 25 == 0 or ep == EPOCHS_TIMESNET - 1:
                print(f"    ep {ep+1}/{EPOCHS_TIMESNET}  [{time.time()-t0:.0f}s]")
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

    print(f"\n{'='*55}  {MODEL_NAME}  [G{args.group}]")
    for H in horizons:
        model = train(train_stocks, args.group, H, args.skip_train, args.sentiment_tag)
        for stock in EVAL_STOCKS:
            m = eval_direct(model, stock, H, TN_PRICE_COLS, TN_CLOSE_IDX,
                           channels_first=True)
            print_result(MODEL_NAME, stock, H, m)
            results.append(make_row(args.group, MODEL_NAME, stock, H,
                                    "MinMaxScaler+raw_sent", m))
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
