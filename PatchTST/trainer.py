"""
Sequential trainer that mirrors FNSPID's 3-round shared-checkpoint scheme.

Mirrors LSTM-for-Time-Series-Prediction/run.py:
- One shared model checkpoint per (group_size) — i.e. one for the 5-stock run,
  one for the 25-stock run, one for the 50-stock run.
- For each round (3 total), iterate through every stock in the group, load the
  checkpoint if it exists, train for EPOCHS, then save it back.
- This is the "sequential continual learning" pattern that gives FNSPID its
  effective ~60 epochs per stock while still letting the model see the whole
  group's data.

Loss: MSE (matches FNSPID's LSTM nonsentiment_config.json).
Optimizer: Adam (matches FNSPID).
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, TensorDataset

from config import (
    SEQUENCE_LENGTH, N_FEATURES, PATCH_LEN, STRIDE,
    D_MODEL, N_HEADS, D_FF, N_LAYERS, DROPOUT,
    EPOCHS, BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY,
    NUM_TRAINING_ROUNDS, MODEL_SAVE_DIR,
)
from data_loader import FNSPIDDataLoader
from patchtst_model import PatchTST


def build_model(device: torch.device) -> PatchTST:
    """Build a PatchTST with FNSPID-mirrored input contract (seq_len-1 = 49)."""
    model = PatchTST(
        seq_len=SEQUENCE_LENGTH - 1,   # FNSPID feeds window[:-1] to the model
        n_features=N_FEATURES,
        patch_len=PATCH_LEN,
        stride=STRIDE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        d_ff=D_FF,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
        target_idx=0,                  # Close is column 0
    ).to(device)
    return model


def checkpoint_path(num_csvs: int, sentiment_type: str = "nonsentiment") -> str:
    """
    Mirrors FNSPID's saved_models/{model_name}_{sentiment_type}_{num_csvs}.h5
    naming convention. We use .pt for PyTorch.
    """
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    return os.path.join(
        MODEL_SAVE_DIR, f"patchtst_{sentiment_type}_{num_csvs}.pt"
    )


def train_one_stock(model: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module,
                    stock_name: str,
                    device: torch.device,
                    scaler: GradScaler,
                    epochs: int = EPOCHS,
                    batch_size: int = BATCH_SIZE,
                    verbose: bool = True) -> float:
    """
    Train an existing model on a single stock for `epochs` epochs.
    Uses AMP (automatic mixed precision) when on CUDA for 2-3x speedup.
    Returns the final-epoch average training loss.
    """
    loader = FNSPIDDataLoader(stock_name, pred_len=3)
    x, y = loader.get_train_data(seq_len=SEQUENCE_LENGTH, normalise=True)

    if len(x) == 0:
        if verbose:
            print(f"  [skip] {stock_name}: no training windows.")
        return float("nan")

    use_cuda = device.type == "cuda"
    x_t = torch.from_numpy(x).float()
    y_t = torch.from_numpy(y).float()
    dataset = TensorDataset(x_t, y_t)
    dl = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=use_cuda,        # faster host→GPU transfers
        num_workers=2 if use_cuda else 0,
        persistent_workers=use_cuda,
    )

    model.train()
    last_loss = float("nan")
    for epoch in range(epochs):
        total = 0.0
        n = 0
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)   # slightly faster than zero_grad()
            with autocast(enabled=use_cuda):
                pred = model(xb)                    # (B, 1)
                loss = loss_fn(pred, yb)            # MSE on normalized Close
            if use_cuda:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total += loss.item() * xb.size(0)
            n += xb.size(0)
        last_loss = total / max(n, 1)
        if verbose and (epoch == 0 or (epoch + 1) % 5 == 0 or epoch == epochs - 1):
            print(f"  {stock_name} epoch {epoch + 1}/{epochs}  loss={last_loss:.6f}")
    return last_loss


def train_group(stock_names, num_csvs: int,
                sentiment_type: str = "nonsentiment",
                num_rounds: int = NUM_TRAINING_ROUNDS,
                device: str = None,
                verbose: bool = True) -> str:
    """
    Mirrors FNSPID's outer loop: for round in [1..3] for stock in group.
    A single checkpoint is shared across all stocks in the group AND across rounds,
    just like FNSPID does with the .h5 file.

    Returns the final checkpoint path.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if verbose:
        if dev.type == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            print(f"\n=== Training group of {num_csvs} stocks on {dev} ({gpu_name}) ===")
        else:
            print(f"\n=== Training group of {num_csvs} stocks on {dev} ===")

    model = build_model(dev)
    ckpt_path = checkpoint_path(num_csvs, sentiment_type)

    # Resume from existing checkpoint (mirrors FNSPID's `if os.path.exists(model_path)`)
    if os.path.exists(ckpt_path):
        if verbose:
            print(f"Loading existing checkpoint: {ckpt_path}")
        state = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(state)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loss_fn = nn.MSELoss()
    # AMP scaler — active only on CUDA, no-op on CPU
    scaler = GradScaler(enabled=(dev.type == "cuda"))

    for round_idx in range(1, num_rounds + 1):
        if verbose:
            print(f"\n--- Round {round_idx}/{num_rounds} (group size {num_csvs}) ---")
        for stock in stock_names:
            t0 = time.time()
            try:
                final_loss = train_one_stock(
                    model, optimizer, loss_fn, stock, dev, scaler,
                    epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=verbose,
                )
                if verbose:
                    print(f"  [{stock}] done in {time.time() - t0:.1f}s "
                          f"(final loss {final_loss:.6f})")
            except Exception as e:
                print(f"  [error] {stock}: {e}")
                continue
            # Save checkpoint after each stock (matches FNSPID's per-stock save)
            torch.save(model.state_dict(), ckpt_path)

    if verbose:
        print(f"\nFinal checkpoint: {ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    # Quick manual test against the 5-stock group
    from config import NAMES_5
    train_group(NAMES_5, num_csvs=5)
