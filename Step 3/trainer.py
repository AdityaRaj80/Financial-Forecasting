"""
Step 3 Trainer — 3-Phase Experimental Pipeline
===============================================
Implements the conference-grade fair comparison design:

  Phase 1 — Global Pre-Training
    ALL 8 models trained on ~350 stocks, MSE loss.
    Checkpoint: {model}_global_MSE[.keras/.pt]

  Phase 2 — Local Fine-Tuning
    ALL 8 models fine-tuned on 5/25/50-stock groups, MSE loss.
    Loads Phase 1 checkpoint as starting point.
    Checkpoint: {model}_g{N}_MSE[.keras/.pt]

  Phase 3 — Sharpe Optimisation  (PatchTST & TFT only)
    Loads Phase 2 MSE checkpoint → swaps in multi-task heads.
    Trains with Custom Multi-Task Sharpe Loss + Regime Kill Switch.
    Checkpoint: {model}_g{N}_Sharpe.pt

Ablation variants (auto-produced during Phases 1-3):
  PatchTST_g{N}_local_MSE   : Phase 2 trained from scratch (no global pre-train)
  PatchTST_g{N}_MSE         : Phase 2 fine-tuned from global pre-train
  PatchTST_g{N}_Sharpe      : Phase 3 fine-tuned with Sharpe loss

Usage:
    python trainer.py --phase 1
    python trainer.py --phase 2 --group 50
    python trainer.py --phase 3 --group 5 --horizon 10
    python trainer.py --phase all --horizon 3
    python trainer.py --model PatchTST --phase 2 --group 25 --horizon 3
"""

from __future__ import annotations

import os
import sys
import argparse
import time
import math
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from config import (
    MODEL_SAVE_DIR, HORIZONS,
    PRED_STOCKS, ALL_350_TICKERS, GROUP_STOCKS, FINE_TUNE_GROUPS,
    SEQUENCE_LENGTH, TRAIN_TEST_SPLIT,
    BASELINE_FEATURES,
    TRANSFORMER_FEATURES, TRANSFORMER_CLOSE_IDX,
    TIMESNET_FEATURES, TIMESNET_CLOSE_IDX,
    # Phase 1 & 2 baseline config
    BASELINE_EPOCHS, BASELINE_BATCH_SIZE, BASELINE_NUM_ROUNDS,
    GLOBAL_PRETRAIN_ROUNDS, GLOBAL_PRETRAIN_EPOCHS,
    LOCAL_FINETUNE_ROUNDS, LOCAL_FINETUNE_EPOCHS, LOCAL_FINETUNE_LR_SCALE,
    # Transformer / TimesNet
    TRANSFORMER_EPOCHS, TRANSFORMER_BATCH_SIZE, TRANSFORMER_LR, TRANSFORMER_MOMENTUM,
    TIMESNET_EPOCHS, TIMESNET_BATCH_SIZE, TIMESNET_LR,
    # PatchTST / TFT MSE config
    PATCHTST_SEQ_LEN, PATCHTST_EPOCHS, PATCHTST_BATCH_SIZE,
    PATCHTST_LR, PATCHTST_WEIGHT_DECAY, PATCHTST_WARMUP_STEPS, PATCHTST_NUM_ROUNDS,
    TFT_SEQ_LEN, TFT_EPOCHS, TFT_BATCH_SIZE,
    TFT_LR, TFT_WEIGHT_DECAY, TFT_NUM_ROUNDS, TFT_QUANTILES,
    # Phase 3 Sharpe config
    SHARPE_EPOCHS, SHARPE_BATCH_SIZE, SHARPE_LR, SHARPE_WEIGHT_DECAY,
    SHARPE_NUM_ROUNDS, SHARPE_WARMUP_STEPS,
    MC_DROPOUT_SAMPLES,
    VARIANT_MSE, VARIANT_SHARPE,
)
from data_loader import (
    BaselineDataLoader, MinMaxDataLoader, AdvancedDataLoader
)
from models.lstm_model import build_lstm
from models.gru_model import build_gru
from models.rnn_model import build_rnn
from models.cnn_model import build_cnn
from models.transformer_model import FNSPIDTransformer
from models.timesnet_model import FNSPIDTimesNet
from models.patchtst_model import PatchTST, PatchTSTMultiTask
from models.tft_model import TemporalFusionTransformer, TFTMultiTask, QuantileLoss
from models.sharpe_loss import MultiTaskSharpeLoss, mc_dropout_uncertainty

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Trainer] Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def ckpt_path(model_name: str, group: str | int, variant: str,
              horizon: int | None = None, ext: str = ".pt") -> str:
    """
    Naming convention:
      {model}_{group}_{variant}_H{horizon}{ext}
      {model}_global_{variant}{ext}   (for Phase 1)

    Examples:
      LSTM_global_MSE.keras
      PatchTST_g50_MSE_H10.pt
      PatchTST_g5_Sharpe_H3.pt
      PatchTST_g50_local_MSE_H10.pt   (ablation: no global pre-train)
    """
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    h_tag = f"_H{horizon}" if horizon is not None else ""
    name  = f"{model_name}_{group}_{variant}{h_tag}{ext}"
    return os.path.join(MODEL_SAVE_DIR, name)


# ─────────────────────────────────────────────────────────────────────────────
# LR Scheduler — Warmup + Cosine Annealing
# ─────────────────────────────────────────────────────────────────────────────

class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, total_steps,
                 min_lr=1e-6, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch + 1
        if step < self.warmup_steps:
            scale = step / max(1, self.warmup_steps)
        else:
            progress = (step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps)
            scale = 0.5 * (1 + math.cos(math.pi * progress))
        return [max(self.min_lr, b * scale) for b in self.base_lrs]


# ─────────────────────────────────────────────────────────────────────────────
# FNSPID autoregressive rollout  (for baseline evaluation)
# ─────────────────────────────────────────────────────────────────────────────

def predict_autoregressive(model, x_test: np.ndarray,
                           window_size: int, pred_len: int) -> np.ndarray:
    """Exact replica of FNSPID's predict_sequences_multiple_modified in PyTorch."""
    model.eval()
    predictions = []
    for x in x_test:
        curr_frame = x.copy()
        pred_seq   = []
        for _ in range(pred_len):
            inp = curr_frame[np.newaxis]
            inp_t = torch.tensor(inp, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                p = float(model(inp_t).cpu().numpy()[0, 0])
            pred_seq.append(p)
            new_row    = curr_frame[-1].copy()
            new_row[0] = p                      # Close is index 0
            curr_frame = np.vstack([curr_frame[1:], new_row])
        predictions.append(pred_seq)
    return np.array(predictions)


# ─────────────────────────────────────────────────────────────────────────────
# Generic PyTorch epoch trainer
# ─────────────────────────────────────────────────────────────────────────────

def _torch_train_epoch(model, loader, opt, criterion,
                       scheduler=None, clip=1.0) -> float:
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        if clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if scheduler:
            scheduler.step()
        total += loss.item() * len(xb)
    return total / max(len(loader.dataset), 1)


def _make_dataloader(X: np.ndarray, y: np.ndarray,
                     batch_size: int, shuffle: bool = True) -> DataLoader:
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=(len(X) >= batch_size))


# ─────────────────────────────────────────────────────────────────────────────
# ── PHASE 1 & 2: Keras Baseline Training (LSTM / GRU / RNN / CNN)
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# ── PHASE 1 & 2: PyTorch Baseline Training (LSTM / GRU / RNN / CNN)
# ─────────────────────────────────────────────────────────────────────────────

def _baseline_train_stocks(model_name: str, stocks: list[str],
                            ckpt: str, epochs: int,
                            n_rounds: int, verbose: bool):
    """Sequential round-based PyTorch training (FNSPID-exact replica)."""
    builders = {"LSTM": build_lstm, "GRU": build_gru,
                "RNN": build_rnn,   "CNN": build_cnn}
    builder  = builders[model_name]

    # Initialize model with correct input dim
    n_feat = len(BASELINE_FEATURES)
    model  = builder(input_dim=n_feat).to(DEVICE)
    
    # Load persistent checkpoint if exists
    if os.path.exists(ckpt):
        try:
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
            if verbose: print(f"    Loaded existing checkpoint: {ckpt}")
        except:
            if verbose: print(f"    Checkpoint {ckpt} found but incompatible. Resetting.")

    opt  = torch.optim.Adam(model.parameters(), lr=0.001) # Standard Keras Adam defaults
    crit = nn.MSELoss()

    for rnd in range(n_rounds):
        if verbose:
            print(f"    Round {rnd+1}/{n_rounds}")
        for stock in stocks:
            try:
                loader = BaselineDataLoader(stock)
                x, y   = loader.get_train_data()
                if len(x) == 0: continue
                dl = _make_dataloader(x, y, BASELINE_BATCH_SIZE)
            except Exception as e:
                if verbose:
                    print(f"      [SKIP] {stock}: {e}")
                continue
            
            for _ in range(epochs):
                _torch_train_epoch(model, dl, opt, crit)
            
            # Save after every stock to ensure persistence (mimics Keras ModelCheckpoint)
            torch.save(model.state_dict(), ckpt)
            if verbose:
                print(f"      {stock}: {len(x)} windows")


def train_baseline_phase1(model_name: str, stocks: list[str],
                          verbose: bool = True) -> str:
    """Phase 1: global pre-train on all ~350 stocks."""
    ckpt = ckpt_path(model_name, "global", VARIANT_MSE, ext=".pt")
    print(f"\n  [{model_name}] Phase 1 — Global pre-train ({len(stocks)} stocks)")
    _baseline_train_stocks(model_name, stocks, ckpt,
                           GLOBAL_PRETRAIN_EPOCHS, GLOBAL_PRETRAIN_ROUNDS, verbose)
    print(f"  [{model_name}] Phase 1 done → {ckpt}")
    return ckpt


def train_baseline_phase2(model_name: str, group_size: int,
                          verbose: bool = True) -> str:
    """Phase 2: local fine-tune on group stocks (loads Phase 1 checkpoint)."""
    stocks   = GROUP_STOCKS[group_size]
    src_ckpt = ckpt_path(model_name, "global", VARIANT_MSE, ext=".pt")
    dst_ckpt = ckpt_path(model_name, f"g{group_size}", VARIANT_MSE, ext=".pt")

    # Seed fine-tuning from global checkpoint
    if os.path.exists(src_ckpt) and not os.path.exists(dst_ckpt):
        import shutil
        shutil.copy2(src_ckpt, dst_ckpt)

    print(f"\n  [{model_name}] Phase 2 — Local fine-tune g{group_size} ({len(stocks)} stocks)")
    _baseline_train_stocks(model_name, stocks, dst_ckpt,
                           LOCAL_FINETUNE_EPOCHS, LOCAL_FINETUNE_ROUNDS, verbose)
    print(f"  [{model_name}] Phase 2 done → {dst_ckpt}")
    return dst_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# ── PHASE 1 & 2: Transformer (FNSPID-exact) Training
# ─────────────────────────────────────────────────────────────────────────────

def _torch_train_transformer_stocks(stocks: list[str], horizon: int,
                                    ckpt: str, epochs: int, verbose: bool):
    d_input = len(TRANSFORMER_FEATURES)
    model   = FNSPIDTransformer(d_input=d_input, horizon=horizon).to(DEVICE)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))

    opt = torch.optim.SGD(model.parameters(),
                          lr=TRANSFORMER_LR, momentum=TRANSFORMER_MOMENTUM)
    crit = nn.MSELoss()

    for stock in stocks:
        try:
            loader = MinMaxDataLoader(stock, TRANSFORMER_FEATURES,
                                      TRANSFORMER_CLOSE_IDX)
            X, y   = loader.get_train_sequences(horizon, stride=horizon)
            if len(X) == 0:
                continue
            dl = _make_dataloader(X, y, TRANSFORMER_BATCH_SIZE)
        except Exception as e:
            if verbose:
                print(f"      [SKIP] {stock}: {e}")
            continue

        for _ in range(epochs):
            loss = _torch_train_epoch(model, dl, opt, crit)
        if verbose:
            print(f"      Transformer {stock} H={horizon}: loss={loss:.6f}")

    torch.save(model.state_dict(), ckpt)
    return model


def train_transformer_phase1(stocks: list[str], horizon: int,
                              verbose: bool = True) -> str:
    ckpt = ckpt_path("Transformer", "global", VARIANT_MSE, horizon)
    print(f"\n  [Transformer] Phase 1 — Global pre-train H={horizon} ({len(stocks)} stocks)")
    _torch_train_transformer_stocks(stocks, horizon, ckpt,
                                    TRANSFORMER_EPOCHS, verbose)
    print(f"  [Transformer] Phase 1 done → {ckpt}")
    return ckpt


def train_transformer_phase2(group_size: int, horizon: int,
                              verbose: bool = True) -> str:
    stocks   = GROUP_STOCKS[group_size]
    src_ckpt = ckpt_path("Transformer", "global", VARIANT_MSE, horizon)
    dst_ckpt = ckpt_path("Transformer", f"g{group_size}", VARIANT_MSE, horizon)

    if os.path.exists(src_ckpt) and not os.path.exists(dst_ckpt):
        import shutil; shutil.copy2(src_ckpt, dst_ckpt)

    print(f"\n  [Transformer] Phase 2 — Local fine-tune g{group_size} H={horizon}")
    # Fine-tune with lower LR
    d_input = len(TRANSFORMER_FEATURES)
    model   = FNSPIDTransformer(d_input=d_input, horizon=horizon).to(DEVICE)
    if os.path.exists(dst_ckpt):
        model.load_state_dict(torch.load(dst_ckpt, map_location=DEVICE))

    opt  = torch.optim.SGD(model.parameters(),
                           lr=TRANSFORMER_LR * LOCAL_FINETUNE_LR_SCALE,
                           momentum=TRANSFORMER_MOMENTUM)
    crit = nn.MSELoss()

    for rnd in range(LOCAL_FINETUNE_ROUNDS):
        for stock in stocks:
            try:
                loader = MinMaxDataLoader(stock, TRANSFORMER_FEATURES,
                                          TRANSFORMER_CLOSE_IDX)
                X, y   = loader.get_train_sequences(horizon, stride=horizon)
                if len(X) == 0:
                    continue
                dl = _make_dataloader(X, y, TRANSFORMER_BATCH_SIZE)
                for _ in range(LOCAL_FINETUNE_EPOCHS):
                    _torch_train_epoch(model, dl, opt, crit)
            except Exception as e:
                if verbose:
                    print(f"      [SKIP] {stock}: {e}")

    torch.save(model.state_dict(), dst_ckpt)
    print(f"  [Transformer] Phase 2 done → {dst_ckpt}")
    return dst_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# ── PHASE 1 & 2: TimesNet (FNSPID-exact) Training
# ─────────────────────────────────────────────────────────────────────────────

def _torch_train_timesnet_stocks(stocks: list[str], horizon: int,
                                  ckpt: str, epochs: int,
                                  lr: float, verbose: bool):
    n_feat = len(TIMESNET_FEATURES)
    model  = FNSPIDTimesNet(n_feat, SEQUENCE_LENGTH, horizon).to(DEVICE)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))

    opt  = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()

    for stock in stocks:
        try:
            loader = MinMaxDataLoader(stock, TIMESNET_FEATURES, TIMESNET_CLOSE_IDX)
            X, y   = loader.get_train_sequences(horizon, stride=1)
            if len(X) == 0:
                continue
            X_t = X.transpose(0, 2, 1)     # (B, C, T)
            dl  = _make_dataloader(X_t, y, TIMESNET_BATCH_SIZE)
        except Exception as e:
            if verbose:
                print(f"      [SKIP] {stock}: {e}")
            continue

        for _ in range(epochs):
            loss = _torch_train_epoch(model, dl, opt, crit)
        if verbose:
            print(f"      TimesNet {stock} H={horizon}: loss={loss:.6f}")

    torch.save(model.state_dict(), ckpt)
    return model


def train_timesnet_phase1(stocks: list[str], horizon: int,
                           verbose: bool = True) -> str:
    ckpt = ckpt_path("TimesNet", "global", VARIANT_MSE, horizon)
    print(f"\n  [TimesNet] Phase 1 — Global pre-train H={horizon} ({len(stocks)} stocks)")
    _torch_train_timesnet_stocks(stocks, horizon, ckpt,
                                  TIMESNET_EPOCHS, TIMESNET_LR, verbose)
    print(f"  [TimesNet] Phase 1 done → {ckpt}")
    return ckpt


def train_timesnet_phase2(group_size: int, horizon: int,
                           verbose: bool = True) -> str:
    stocks   = GROUP_STOCKS[group_size]
    src_ckpt = ckpt_path("TimesNet", "global", VARIANT_MSE, horizon)
    dst_ckpt = ckpt_path("TimesNet", f"g{group_size}", VARIANT_MSE, horizon)

    if os.path.exists(src_ckpt) and not os.path.exists(dst_ckpt):
        import shutil; shutil.copy2(src_ckpt, dst_ckpt)

    print(f"\n  [TimesNet] Phase 2 — Local fine-tune g{group_size} H={horizon}")
    _torch_train_timesnet_stocks(stocks, horizon, dst_ckpt,
                                  LOCAL_FINETUNE_EPOCHS,
                                  TIMESNET_LR * LOCAL_FINETUNE_LR_SCALE,
                                  verbose)
    print(f"  [TimesNet] Phase 2 done → {dst_ckpt}")
    return dst_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# ── PHASE 1 & 2: PatchTST MSE Training
# ─────────────────────────────────────────────────────────────────────────────

def _patchtst_train_stocks(stocks: list[str], horizon: int,
                            ckpt: str, n_rounds: int, epochs: int,
                            lr: float, verbose: bool,
                            ablation_local: bool = False):
    """
    Sequential round-based PatchTST training.
    If ablation_local=True, DO NOT load a pre-existing checkpoint
    (used for PatchTST-Local ablation variant).
    """
    model = PatchTST(horizon=horizon).to(DEVICE)
    if os.path.exists(ckpt) and not ablation_local:
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))

    opt  = torch.optim.AdamW(model.parameters(), lr=lr,
                              weight_decay=PATCHTST_WEIGHT_DECAY)
    crit = nn.HuberLoss()
    total_steps = n_rounds * len(stocks) * epochs
    sched = WarmupCosineScheduler(opt, PATCHTST_WARMUP_STEPS,
                                  max(total_steps, PATCHTST_WARMUP_STEPS + 1))

    for rnd in range(n_rounds):
        if verbose:
            print(f"    Round {rnd+1}/{n_rounds}")
        for stock in stocks:
            try:
                loader = AdvancedDataLoader(stock, PATCHTST_SEQ_LEN)
                X, y   = loader.get_train_sequences(horizon, stride=1)
                if len(X) < 4:
                    continue
                dl = _make_dataloader(X, y, PATCHTST_BATCH_SIZE)
            except Exception as e:
                if verbose:
                    print(f"      [SKIP] {stock}: {e}")
                continue
            for _ in range(epochs):
                loss = _torch_train_epoch(model, dl, opt, crit, sched)
            if verbose:
                print(f"      PatchTST {stock} H={horizon}: loss={loss:.6f}")
        torch.save(model.state_dict(), ckpt)

    return ckpt


def train_patchtst_phase1(stocks: list[str], horizon: int,
                           verbose: bool = True) -> str:
    ckpt = ckpt_path("PatchTST", "global", VARIANT_MSE, horizon)
    print(f"\n  [PatchTST] Phase 1 — Global pre-train H={horizon} ({len(stocks)} stocks)")
    _patchtst_train_stocks(stocks, horizon, ckpt,
                            PATCHTST_NUM_ROUNDS, PATCHTST_EPOCHS,
                            PATCHTST_LR, verbose)
    print(f"  [PatchTST] Phase 1 done → {ckpt}")
    return ckpt


def train_patchtst_phase2(group_size: int, horizon: int,
                           verbose: bool = True) -> tuple[str, str]:
    """
    Returns (global_finetune_ckpt, local_ablation_ckpt).
    The local ablation starts from random weights (no global pre-train).
    """
    stocks   = GROUP_STOCKS[group_size]
    src_ckpt = ckpt_path("PatchTST", "global", VARIANT_MSE, horizon)
    dst_ckpt = ckpt_path("PatchTST", f"g{group_size}", VARIANT_MSE, horizon)
    abl_ckpt = ckpt_path("PatchTST", f"g{group_size}", "local_MSE", horizon)

    # Seed fine-tuning from global checkpoint
    if os.path.exists(src_ckpt) and not os.path.exists(dst_ckpt):
        import shutil; shutil.copy2(src_ckpt, dst_ckpt)

    print(f"\n  [PatchTST] Phase 2 — Local fine-tune g{group_size} H={horizon}")
    _patchtst_train_stocks(stocks, horizon, dst_ckpt,
                            LOCAL_FINETUNE_ROUNDS, LOCAL_FINETUNE_EPOCHS,
                            PATCHTST_LR * LOCAL_FINETUNE_LR_SCALE, verbose)

    # Ablation: train from scratch on local data only
    print(f"\n  [PatchTST] Phase 2 — Ablation (local only) g{group_size} H={horizon}")
    _patchtst_train_stocks(stocks, horizon, abl_ckpt,
                            LOCAL_FINETUNE_ROUNDS, PATCHTST_EPOCHS,
                            PATCHTST_LR, verbose, ablation_local=True)

    print(f"  [PatchTST] Phase 2 done → {dst_ckpt}")
    print(f"  [PatchTST] Ablation done → {abl_ckpt}")
    return dst_ckpt, abl_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# ── PHASE 1 & 2: TFT MSE Training
# ─────────────────────────────────────────────────────────────────────────────

def _tft_train_stocks(stocks: list[str], horizon: int,
                       ckpt: str, n_rounds: int, epochs: int,
                       lr: float, verbose: bool,
                       ablation_local: bool = False):
    model = TemporalFusionTransformer(horizon=horizon).to(DEVICE)
    if os.path.exists(ckpt) and not ablation_local:
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))

    opt  = torch.optim.AdamW(model.parameters(), lr=lr,
                              weight_decay=TFT_WEIGHT_DECAY)
    crit = QuantileLoss(TFT_QUANTILES).to(DEVICE)
    total_steps = n_rounds * len(stocks) * epochs
    sched = WarmupCosineScheduler(opt, SHARPE_WARMUP_STEPS,
                                  max(total_steps, SHARPE_WARMUP_STEPS + 1))

    def _tft_epoch(model, dl, opt, sched):
        model.train()
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            q   = model(xb)         # (B, H, n_q)
            l   = crit(q, yb)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += l.item() * len(xb)
        return total / max(len(dl.dataset), 1)

    for rnd in range(n_rounds):
        if verbose:
            print(f"    Round {rnd+1}/{n_rounds}")
        for stock in stocks:
            try:
                loader = AdvancedDataLoader(stock, TFT_SEQ_LEN)
                X, y   = loader.get_train_sequences(horizon, stride=1)
                if len(X) < 4:
                    continue
                dl = _make_dataloader(X, y, TFT_BATCH_SIZE)
            except Exception as e:
                if verbose:
                    print(f"      [SKIP] {stock}: {e}")
                continue
            for _ in range(epochs):
                loss = _tft_epoch(model, dl, opt, sched)
            if verbose:
                print(f"      TFT {stock} H={horizon}: loss={loss:.6f}")
        torch.save(model.state_dict(), ckpt)

    return ckpt


def train_tft_phase1(stocks: list[str], horizon: int,
                      verbose: bool = True) -> str:
    ckpt = ckpt_path("TFT", "global", VARIANT_MSE, horizon)
    print(f"\n  [TFT] Phase 1 — Global pre-train H={horizon} ({len(stocks)} stocks)")
    _tft_train_stocks(stocks, horizon, ckpt,
                       TFT_NUM_ROUNDS, TFT_EPOCHS, TFT_LR, verbose)
    print(f"  [TFT] Phase 1 done → {ckpt}")
    return ckpt


def train_tft_phase2(group_size: int, horizon: int,
                      verbose: bool = True) -> tuple[str, str]:
    stocks   = GROUP_STOCKS[group_size]
    src_ckpt = ckpt_path("TFT", "global", VARIANT_MSE, horizon)
    dst_ckpt = ckpt_path("TFT", f"g{group_size}", VARIANT_MSE, horizon)
    abl_ckpt = ckpt_path("TFT", f"g{group_size}", "local_MSE", horizon)

    if os.path.exists(src_ckpt) and not os.path.exists(dst_ckpt):
        import shutil; shutil.copy2(src_ckpt, dst_ckpt)

    print(f"\n  [TFT] Phase 2 — Local fine-tune g{group_size} H={horizon}")
    _tft_train_stocks(stocks, horizon, dst_ckpt,
                       LOCAL_FINETUNE_ROUNDS, LOCAL_FINETUNE_EPOCHS,
                       TFT_LR * LOCAL_FINETUNE_LR_SCALE, verbose)

    print(f"\n  [TFT] Phase 2 — Ablation (local only) g{group_size} H={horizon}")
    _tft_train_stocks(stocks, horizon, abl_ckpt,
                       LOCAL_FINETUNE_ROUNDS, TFT_EPOCHS, TFT_LR, verbose,
                       ablation_local=True)
    return dst_ckpt, abl_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# ── PHASE 3: Sharpe Optimisation (PatchTST & TFT)
# ─────────────────────────────────────────────────────────────────────────────

def _sharpe_train_epoch_patchtst(model: PatchTSTMultiTask,
                                  loader: DataLoader,
                                  opt, criterion: MultiTaskSharpeLoss,
                                  sched, use_mc: bool = True) -> dict:
    model.train()
    agg = {}
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()

        # MC Dropout uncertainty on volatility
        mc_vol_unc = None
        if use_mc:
            _, mc_vol_unc = mc_dropout_uncertainty(model, xb,
                                                   MC_DROPOUT_SAMPLES, "vol")
            model.train()   # back to train mode after MC

        r_pred, v_pred, s_pred = model(xb)
        total, metrics = criterion(r_pred, v_pred, s_pred, yb, mc_vol_unc)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        for k, v in metrics.items():
            agg[k] = agg.get(k, 0.0) + v * len(xb)
    n = len(loader.dataset)
    return {k: v / n for k, v in agg.items()}


def _sharpe_train_epoch_tft(model: TFTMultiTask,
                             loader: DataLoader,
                             opt, criterion: MultiTaskSharpeLoss,
                             sched) -> dict:
    model.train()
    agg = {}
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        r_pred, v_pred, s_pred = model(xb)
        total, metrics = criterion(r_pred, v_pred, s_pred, yb)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        for k, v in metrics.items():
            agg[k] = agg.get(k, 0.0) + v * len(xb)
    n = len(loader.dataset)
    return {k: v / n for k, v in agg.items()}


def train_patchtst_phase3(group_size: int, horizon: int,
                           verbose: bool = True) -> str:
    """
    Phase 3: Load Phase 2 PatchTST checkpoint, add multi-task heads,
    fine-tune with Sharpe loss + Kill Switch.
    """
    src_ckpt = ckpt_path("PatchTST", f"g{group_size}", VARIANT_MSE, horizon)
    dst_ckpt = ckpt_path("PatchTST", f"g{group_size}", VARIANT_SHARPE, horizon)

    stocks   = GROUP_STOCKS[group_size]
    model    = PatchTSTMultiTask(horizon=horizon).to(DEVICE)

    if os.path.exists(src_ckpt):
        model.load_backbone_from(src_ckpt, DEVICE)
    else:
        print(f"  [WARNING] No Phase 2 checkpoint found at {src_ckpt}. Training from scratch.")

    # Freeze backbone for first round, then unfreeze
    criterion = MultiTaskSharpeLoss(horizon=horizon).to(DEVICE)
    opt_params = list(model.parameters()) + list(criterion.parameters())
    opt   = torch.optim.AdamW(opt_params, lr=SHARPE_LR,
                               weight_decay=SHARPE_WEIGHT_DECAY)
    total_steps = SHARPE_NUM_ROUNDS * len(stocks) * SHARPE_EPOCHS
    sched = WarmupCosineScheduler(opt, SHARPE_WARMUP_STEPS,
                                  max(total_steps, SHARPE_WARMUP_STEPS + 1))

    print(f"\n  [PatchTST-Sharpe] Phase 3 — g{group_size} H={horizon}")
    for rnd in range(SHARPE_NUM_ROUNDS):
        if verbose:
            print(f"    Round {rnd+1}/{SHARPE_NUM_ROUNDS}")
        # Freeze backbone in round 1; unfreeze from round 2 (gradual fine-tuning)
        if rnd == 0:
            model.freeze_backbone()
        elif rnd == 1:
            model.unfreeze_all()

        for stock in stocks:
            try:
                loader = AdvancedDataLoader(stock, PATCHTST_SEQ_LEN)
                X, y   = loader.get_train_sequences(horizon, stride=1)
                if len(X) < 4:
                    continue
                dl = _make_dataloader(X, y, SHARPE_BATCH_SIZE)
            except Exception as e:
                if verbose:
                    print(f"      [SKIP] {stock}: {e}")
                continue

            for _ in range(SHARPE_EPOCHS):
                metrics = _sharpe_train_epoch_patchtst(
                    model, dl, opt, criterion, sched, use_mc=(rnd >= 1)
                )
            if verbose:
                print(f"      {stock}: sharpe_loss={metrics.get('loss_sharpe',0):.4f} "
                      f"α={metrics.get('alpha',0):.3f} β={metrics.get('beta',0):.3f} "
                      f"γ={metrics.get('gamma',0):.3f} "
                      f"kill={metrics.get('kill_penalty',0):.4f}")

        torch.save(model.state_dict(), dst_ckpt)

    print(f"  [PatchTST-Sharpe] Phase 3 done → {dst_ckpt}")
    return dst_ckpt


def train_tft_phase3(group_size: int, horizon: int,
                      verbose: bool = True) -> str:
    src_ckpt = ckpt_path("TFT", f"g{group_size}", VARIANT_MSE, horizon)
    dst_ckpt = ckpt_path("TFT", f"g{group_size}", VARIANT_SHARPE, horizon)

    stocks = GROUP_STOCKS[group_size]
    model  = TFTMultiTask(horizon=horizon).to(DEVICE)

    if os.path.exists(src_ckpt):
        model.load_backbone_from(src_ckpt, DEVICE)

    criterion = MultiTaskSharpeLoss(horizon=horizon).to(DEVICE)
    opt_params = list(model.parameters()) + list(criterion.parameters())
    opt   = torch.optim.AdamW(opt_params, lr=SHARPE_LR,
                               weight_decay=SHARPE_WEIGHT_DECAY)
    total_steps = SHARPE_NUM_ROUNDS * len(stocks) * SHARPE_EPOCHS
    sched = WarmupCosineScheduler(opt, SHARPE_WARMUP_STEPS,
                                  max(total_steps, SHARPE_WARMUP_STEPS + 1))

    print(f"\n  [TFT-Sharpe] Phase 3 — g{group_size} H={horizon}")
    for rnd in range(SHARPE_NUM_ROUNDS):
        if verbose:
            print(f"    Round {rnd+1}/{SHARPE_NUM_ROUNDS}")
        if rnd == 0:
            model.freeze_backbone()
        elif rnd == 1:
            model.unfreeze_all()

        for stock in stocks:
            try:
                loader = AdvancedDataLoader(stock, TFT_SEQ_LEN)
                X, y   = loader.get_train_sequences(horizon, stride=1)
                if len(X) < 4:
                    continue
                dl = _make_dataloader(X, y, SHARPE_BATCH_SIZE)
            except Exception as e:
                if verbose:
                    print(f"      [SKIP] {stock}: {e}")
                continue

            for _ in range(SHARPE_EPOCHS):
                metrics = _sharpe_train_epoch_tft(model, dl, opt, criterion, sched)
            if verbose:
                print(f"      {stock}: sharpe_loss={metrics.get('loss_sharpe',0):.4f} "
                      f"kill={metrics.get('kill_penalty',0):.4f}")

        torch.save(model.state_dict(), dst_ckpt)

    print(f"  [TFT-Sharpe] Phase 3 done → {dst_ckpt}")
    return dst_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# ── Master Dispatchers
# ─────────────────────────────────────────────────────────────────────────────

ALL_MODELS    = ["LSTM", "GRU", "RNN", "CNN", "Transformer", "TimesNet", "PatchTST", "TFT"]
BASELINE_MODELS  = {"LSTM", "GRU", "RNN", "CNN"}
TORCH_BASE_MODELS = {"Transformer", "TimesNet"}
ADVANCED_MODELS  = {"PatchTST", "TFT"}


def run_phase1(models: list[str], stocks: list[str],
               horizons: list[int], verbose: bool = True):
    """Global pre-training — all 8 models on ~350 stocks."""
    print(f"\n{'='*65}")
    print(f"PHASE 1: Global Pre-Training — {len(stocks)} stocks")
    print(f"{'='*65}")
    for m in models:
        if m in BASELINE_MODELS:
            train_baseline_phase1(m, stocks, verbose)
        elif m == "Transformer":
            for h in horizons:
                train_transformer_phase1(stocks, h, verbose)
        elif m == "TimesNet":
            for h in horizons:
                train_timesnet_phase1(stocks, h, verbose)
        elif m == "PatchTST":
            for h in horizons:
                train_patchtst_phase1(stocks, h, verbose)
        elif m == "TFT":
            for h in horizons:
                train_tft_phase1(stocks, h, verbose)


def run_phase2(models: list[str], groups: list[int],
               horizons: list[int], verbose: bool = True):
    """Local fine-tuning — all 8 models on 5/25/50 groups."""
    print(f"\n{'='*65}")
    print(f"PHASE 2: Local Fine-Tuning — groups {groups}")
    print(f"{'='*65}")
    for m in models:
        for g in groups:
            if m in BASELINE_MODELS:
                train_baseline_phase2(m, g, verbose)
            elif m == "Transformer":
                for h in horizons:
                    train_transformer_phase2(g, h, verbose)
            elif m == "TimesNet":
                for h in horizons:
                    train_timesnet_phase2(g, h, verbose)
            elif m == "PatchTST":
                for h in horizons:
                    train_patchtst_phase2(g, h, verbose)
            elif m == "TFT":
                for h in horizons:
                    train_tft_phase2(g, h, verbose)


def run_phase3(models: list[str], groups: list[int], horizons: list[int],
               verbose: bool = True):
    """Sharpe optimisation — PatchTST & TFT only."""
    print(f"\n{'='*65}")
    print(f"PHASE 3: Sharpe Optimisation (PatchTST & TFT)")
    print(f"{'='*65}")
    for g in groups:
        for h in horizons:
            if "PatchTST" in models:
                train_patchtst_phase3(g, h, verbose)
            if "TFT" in models:
                train_tft_phase3(g, h, verbose)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 3 Trainer — 3-Phase Pipeline")
    parser.add_argument("--phase",   default="all",
                        choices=["1", "2", "3", "all"],
                        help="Training phase to run")
    parser.add_argument("--models",  nargs="+", default=None,
                        help="Models to train (default: all 8)")
    parser.add_argument("--horizon", type=int, default=None,
                        help="Single horizon (default: all 5 horizons)")
    parser.add_argument("--group",   type=int, default=None,
                        help="Single fine-tuning group (default: 5, 25, 50)")
    parser.add_argument("--stocks",  nargs="+", default=None,
                        help="Override global training stock list")
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    models   = args.models   or ALL_MODELS
    horizons = [args.horizon] if args.horizon else HORIZONS
    groups   = [args.group]   if args.group   else FINE_TUNE_GROUPS
    stocks   = args.stocks    or ALL_350_TICKERS

    if args.phase in ("1", "all"):
        run_phase1(models, stocks, horizons, args.verbose)
    if args.phase in ("2", "all"):
        run_phase2(models, groups, horizons, args.verbose)
    if args.phase in ("3", "all"):
        run_phase3(groups, horizons, args.verbose)
