"""
lstm_model.py
=============
Exact FNSPID replica: 4-layer stacked LSTM, 3 features [Close, Volume, avg_scaled].
Per-window relative normalization for Close+Volume; sentiment raw [0,1].
3 rounds x 20 epochs, batch=32, Adam(lr=1e-3), MSELoss.
Autoregressive rollout for multi-step prediction.

Usage:
    python lstm_model.py --group 5 --horizons 3 10 50 100 200
    python lstm_model.py --group 5 --skip-train
"""

from __future__ import annotations
import os, sys, time, argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from shared_utils import (
    DEVICE, USE_AMP, CHECKPOINT_DIR,
    EVAL_STOCKS, GROUP_STOCKS, HORIZONS_ALL,
    SEQ_LEN, SPLIT, BATCH_SIZE_REC, EPOCHS_RECURRENT, ROUNDS_RECURRENT,
    REC_ALL_COLS, REC_PRICE_COLS,
    set_sentiment_config, rec_load_train, rec_load_test,
    eval_recurrent, make_row, print_result,
)

MODEL_NAME = "LSTM"


# ══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE — exact FNSPID replica
# ══════════════════════════════════════════════════════════════════════════════

class LSTMModel(nn.Module):
    """4-layer stacked LSTM — exact FNSPID architecture, 3 features."""
    def __init__(self, n_feat: int = 3):
        super().__init__()
        self.r1 = nn.LSTM(n_feat, 100, batch_first=True)
        self.d1 = nn.Dropout(0.2)
        self.r2 = nn.LSTM(100, 100, batch_first=True)
        self.r3 = nn.LSTM(100, 100, batch_first=True)
        self.r4 = nn.LSTM(100, 100, batch_first=True)
        self.d2 = nn.Dropout(0.2)
        self.fc = nn.Linear(100, 1)

    def forward(self, x):              # x: (B, 49, 3)
        o, _ = self.r1(x)
        o    = self.d1(o)
        o, _ = self.r2(o)
        o, _ = self.r3(o)
        o, _ = self.r4(o)
        return self.fc(self.d2(o[:, -1, :]))


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def _train_one_stock(model, tx, ty, opt, crit, scaler_amp):
    ds = TensorDataset(tx, ty.unsqueeze(-1))
    dl = DataLoader(ds, BATCH_SIZE_REC, shuffle=True,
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


def train(train_stocks, group, skip_train, sent_tag="finbert"):
    n_feat = len(REC_ALL_COLS)
    ckpt   = os.path.join(CHECKPOINT_DIR, f"{MODEL_NAME}_sentiment_{sent_tag}_g{group}.pt")
    model  = LSTMModel(n_feat).to(DEVICE)
    opt    = optim.Adam(model.parameters(), lr=1e-3)
    crit   = nn.MSELoss()
    amp_s  = torch.amp.GradScaler(enabled=USE_AMP)

    if skip_train and os.path.exists(ckpt):
        print(f"  [skip] {MODEL_NAME} G{group}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  {MODEL_NAME} G{group} | {n_params:,} params | "
          f"{ROUNDS_RECURRENT}R x {EPOCHS_RECURRENT}ep")

    for rnd in range(ROUNDS_RECURRENT):
        t0 = time.time()
        print(f"  Round {rnd+1}/{ROUNDS_RECURRENT}", end="", flush=True)
        for s in train_stocks:
            try:
                tx, ty = rec_load_train(s)
                _train_one_stock(model, tx, ty, opt, crit, amp_s)
                print(f" {s}ok", end="", flush=True)
            except Exception:
                print(f" {s}x", end="", flush=True)
        print(f"  [{time.time()-t0:.0f}s]")

    torch.save(model.state_dict(), ckpt)
    print(f"  Saved -> {os.path.basename(ckpt)}")
    model.eval()
    return model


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
    model = train(train_stocks, args.group, args.skip_train, args.sentiment_tag)

    # Evaluate
    rec_test = {}
    for s in EVAL_STOCKS:
        try:
            rec_test[s] = rec_load_test(s)
        except Exception as e:
            print(f"  [warn] {s} test: {e}")

    for stock in EVAL_STOCKS:
        if stock not in rec_test:
            continue
        xw, yw, nw = rec_test[stock]
        for H in horizons:
            m = eval_recurrent(model, stock, H, xw, yw, nw)
            fb_str = f" ->{m['actual_horizon']}" if m["fallback"] else ""
            print_result(MODEL_NAME, stock, H, m, fb_str)
            results.append(make_row(
                args.group, MODEL_NAME, stock, H, "per_window+raw_sent",
                {k: v for k, v in m.items() if k not in
                 ("actual_horizon", "fallback", "fallback_reason")},
                actual_H=m["actual_horizon"],
                fb=m["fallback"], reason=m["fallback_reason"],
            ))

    # Save results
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
