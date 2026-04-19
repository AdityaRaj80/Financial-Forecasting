"""
FNSPID Baseline Evaluation — CORRECTED architectures (exact authors' replication)
====================================================================================
Fixes vs original run_baselines_gpu.py:

  RNN  — was 4 layers, now 3 layers to match authors' nonsentiment_config.json:
          SimpleRNN(100, return_seq=True)  → Dropout(0.2)
          SimpleRNN(100, return_seq=True)
          SimpleRNN(100, return_seq=False) → Dropout(0.2) → Dense(1)

  CNN  — was Conv(64,64,128)+GlobalAvgPool, now matches authors' config exactly:
          Conv1D(64,k=3)+MaxPool(2)
          Conv1D(32,k=3)+MaxPool(2)
          Conv1D(32,k=3)+MaxPool(2)
          Conv1D(32,k=3)+MaxPool(2)
          → Dropout(0.2) → Flatten → Dense(1, linear)
          Final flatten dim: 32×1 = 32

  LSTM — 4 layers, unchanged (already matched authors exactly)
  GRU  — 4 layers, unchanged (already matched authors exactly)

Run from  D:\\Study\\FNSPID_v1\\FNSPID\\BaselinesExtended\\ :

    python run_baselines_corrected.py --group 5
    python run_baselines_corrected.py --group 25
    python run_baselines_corrected.py --group 50

    # Only certain models:
    python run_baselines_corrected.py --group 25 --models RNN CNN

    # Skip training, just evaluate saved checkpoints:
    python run_baselines_corrected.py --group 25 --skip-train

GPU is used automatically when CUDA is available.
Results saved as: results/corrected_baselines_g{group}_{timestamp}.csv
"""

import os, sys, time, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATA_DIR    = os.path.join(REPO_ROOT, "FNSPID_Financial_News_Dataset",
                           "dataset_test", "LSTM-for-Time-Series-Prediction", "data")
MODEL_DIR   = os.path.join(SCRIPT_DIR, "saved_models")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Stock lists (mirrors FNSPID exactly) ──────────────────────────────────────
EVAL_STOCKS = ["KO", "AMD", "TSM", "GOOG", "WMT"]

NAMES_5 = ["KO", "AMD", "TSM", "GOOG", "WMT"]

NAMES_25 = [
    "AAPL","ABBV","AMZN","BABA","C","COST","CVX","DIS","GE",
    "INTC","MSFT","nvda","pypl","QQQ","SBUX","T","TSLA","WFC",
    "KO","AMD","TSM","GOOG","WMT"
]

NAMES_50 = [
    "aal","AAPL","ABBV","AMD","amgn","AMZN","BABA",
    "bhp","bidu","biib","C","cat","cmcsa","cmg",
    "cop","COST","crm","CVX","dal","DIS","ebay","GE",
    "gild","gld","GOOG","gsk","INTC","KO","mrk","MSFT",
    "mu","nke","nvda","orcl","pep","pypl","qcom","QQQ",
    "SBUX","T","tgt","tm","TSLA","TSM","uso","v","WFC",
    "WMT","xlf"
]

GROUP_STOCKS = {5: NAMES_5, 25: NAMES_25, 50: NAMES_50}

# ── Hyperparameters (all match paper exactly) ─────────────────────────────────
SEQ_LEN  = 50          # total window length
IN_LEN   = SEQ_LEN - 1 # 49 input timesteps
N_FEAT   = 2           # Close + Volume
SPLIT    = 0.85        # 85% train, 15% test, chronological
EPOCHS   = 20          # paper: 20 epochs per round
ROUNDS   = 3           # paper: 3 continual-learning rounds
BATCH    = 32
LR       = 1e-3        # Adam default
HORIZONS = [3, 10, 50, 100, 200]
MIN_MULT = 2           # need >= 2×H test windows; else fall back

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--models",     nargs="+", default=["RNN","CNN"],
                    help="Models to run (LSTM GRU RNN CNN) — default: RNN CNN only")
parser.add_argument("--group",      type=int, choices=[5,25,50], default=5)
parser.add_argument("--horizons",   nargs="+", type=int, default=HORIZONS)
parser.add_argument("--epochs",     type=int, default=EPOCHS)
parser.add_argument("--rounds",     type=int, default=ROUNDS)
parser.add_argument("--skip-train", action="store_true",
                    help="Skip training; load saved checkpoints and evaluate only")
args = parser.parse_args()

TRAIN_STOCKS = GROUP_STOCKS[args.group]

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  GPU : {gpu_name}  ({vram:.1f} GB VRAM)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32  = True
    torch.backends.cudnn.benchmark   = True
else:
    print("  Running on CPU (no CUDA found)")


# ══════════════════════════════════════════════════════════════════════════════
# CORRECTED MODELS
# ══════════════════════════════════════════════════════════════════════════════

class LSTMModel(nn.Module):
    """
    LSTM — 4 stacked layers, matches authors' nonsentiment_config.json exactly.
    L1(return_seq=T) → Dropout(0.2) → L2(return_seq=T) → L3(return_seq=T)
    → L4(return_seq=F, use last timestep) → Dropout(0.2) → Dense(1)
    """
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(N_FEAT, 100, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(100,    100, batch_first=True)
        self.lstm3 = nn.LSTM(100,    100, batch_first=True)
        self.lstm4 = nn.LSTM(100,    100, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc    = nn.Linear(100, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out    = self.drop1(out)
        out, _ = self.lstm2(out)
        out, _ = self.lstm3(out)
        out, _ = self.lstm4(out)
        out    = out[:, -1, :]   # last timestep
        out    = self.drop2(out)
        return self.fc(out)


class GRUModel(nn.Module):
    """
    GRU — 4 stacked layers, matches authors' nonsentiment_config.json exactly.
    Same topology as LSTM above but with GRU cells.
    """
    def __init__(self):
        super().__init__()
        self.gru1  = nn.GRU(N_FEAT, 100, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.gru2  = nn.GRU(100,    100, batch_first=True)
        self.gru3  = nn.GRU(100,    100, batch_first=True)
        self.gru4  = nn.GRU(100,    100, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc    = nn.Linear(100, 1)

    def forward(self, x):
        out, _ = self.gru1(x)
        out    = self.drop1(out)
        out, _ = self.gru2(out)
        out, _ = self.gru3(out)
        out, _ = self.gru4(out)
        out    = out[:, -1, :]
        out    = self.drop2(out)
        return self.fc(out)


class RNNModel(nn.Module):
    """
    RNN — CORRECTED to 3 layers matching authors' RNN nonsentiment_config.json.

    Authors' config (verified from file):
      Layer 0: SimpleRNN(100, return_seq=True)
      Layer 1: Dropout(0.2)
      Layer 2: SimpleRNN(100, return_seq=True)
      Layer 3: SimpleRNN(100, return_seq=False)   ← last layer, use final timestep
      Layer 4: Dropout(0.2)
      Layer 5: Dense(1, linear)

    Previous version incorrectly had 4 RNN layers.
    """
    def __init__(self):
        super().__init__()
        self.rnn1  = nn.RNN(N_FEAT, 100, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.rnn2  = nn.RNN(100,    100, batch_first=True)
        self.rnn3  = nn.RNN(100,    100, batch_first=True)   # last RNN layer
        self.drop2 = nn.Dropout(0.2)
        self.fc    = nn.Linear(100, 1)

    def forward(self, x):
        out, _ = self.rnn1(x)
        out    = self.drop1(out)
        out, _ = self.rnn2(out)
        out, _ = self.rnn3(out)
        out    = out[:, -1, :]   # last timestep (return_seq=False equivalent)
        out    = self.drop2(out)
        return self.fc(out)


class CNNModel(nn.Module):
    """
    CNN — CORRECTED to match authors' CNN nonsentiment_config.json exactly.

    Authors' config (verified from file):
      Conv1D(64, k=3, relu) + MaxPool(2)   → (B, 64, 23)
      Conv1D(32, k=3, relu) + MaxPool(2)   → (B, 32, 10)
      Conv1D(32, k=3, relu) + MaxPool(2)   → (B, 32,  4)
      Conv1D(32, k=3, relu) + MaxPool(2)   → (B, 32,  1)
      Dropout(0.2)
      Flatten                               → (B, 32)
      Dense(1, linear)

    Input shape: (B, 49, 2).  Permuted to (B, 2, 49) for PyTorch Conv1d.
    No padding (matches Keras default 'valid').
    Flatten dim = 32 × 1 = 32.

    Previous version used Conv(64,64,128)+GlobalAvgPool+Dense(64) — different model.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(N_FEAT, 64, kernel_size=3)   # no padding = 'valid'
        self.conv2 = nn.Conv1d(64,     32, kernel_size=3)
        self.conv3 = nn.Conv1d(32,     32, kernel_size=3)
        self.conv4 = nn.Conv1d(32,     32, kernel_size=3)
        self.pool  = nn.MaxPool1d(kernel_size=2)
        self.drop  = nn.Dropout(0.2)
        # After 4× (conv k=3 valid + maxpool 2): 49→23→10→4→1; last dim = 32×1 = 32
        self.fc    = nn.Linear(32, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)                # (B, 49, 2) → (B, 2, 49)
        x = self.pool(F.relu(self.conv1(x)))   # (B, 64, 47) → (B, 64, 23)
        x = self.pool(F.relu(self.conv2(x)))   # (B, 32, 21) → (B, 32, 10)
        x = self.pool(F.relu(self.conv3(x)))   # (B, 32,  8) → (B, 32,  4)
        x = self.pool(F.relu(self.conv4(x)))   # (B, 32,  2) → (B, 32,  1)
        x = self.drop(x)
        x = x.flatten(1)                       # (B, 32)
        return self.fc(x)                      # (B, 1)


BUILDERS = {
    "LSTM": LSTMModel,
    "GRU":  GRUModel,
    "RNN":  RNNModel,
    "CNN":  CNNModel,
}

def build_model(name):
    return BUILDERS[name]().to(device)


# ── Data helpers ──────────────────────────────────────────────────────────────
def resolve_csv(stock):
    for n in [stock, stock.upper(), stock.lower()]:
        p = os.path.join(DATA_DIR, f"{n}.csv")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No CSV found for '{stock}' in {DATA_DIR}")

def norm_windows(windows):
    """Per-window relative normalisation: (value / value[0]) - 1  (matches paper exactly)"""
    out = []
    for win in windows:
        nw = []
        for ci in range(win.shape[1]):
            w0 = float(win[0, ci]) if win[0, ci] != 0 else 1.0
            nw.append([(float(p) / w0) - 1.0 for p in win[:, ci]])
        out.append(np.array(nw).T)
    return np.array(out)

def load_train(stock):
    df   = pd.read_csv(resolve_csv(stock))[["Close","Volume"]].dropna().reset_index(drop=True)
    vals = df.values.astype(float)
    raw  = vals[:int(len(vals) * SPLIT)]
    tx, ty = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        tx.append(w[:-1]); ty.append(w[-1, 0])
    return (torch.tensor(np.array(tx), dtype=torch.float32),
            torch.tensor(np.array(ty), dtype=torch.float32))

def load_test(stock):
    df   = pd.read_csv(resolve_csv(stock))[["Close","Volume"]].dropna().reset_index(drop=True)
    vals = df.values.astype(float)
    raw  = vals[int(len(vals) * SPLIT):]
    xw, yw = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        xw.append(w[:-1]); yw.append(w[-1, 0])
    return (np.array(xw, dtype=np.float32),
            np.array(yw, dtype=np.float32),
            len(raw) - SEQ_LEN)


# ── Training ──────────────────────────────────────────────────────────────────
def train_stock(model, tx, ty, optimizer, criterion, epochs, use_amp):
    ds     = TensorDataset(tx, ty.unsqueeze(-1))
    dl     = DataLoader(ds, batch_size=BATCH, shuffle=False,   # no shuffle — matches paper
                        pin_memory=(device.type == "cuda"), num_workers=0)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


# ── Evaluation rollout (mirrors predict_sequences_multiple_modified) ──────────
def rollout_batched(model, x_windows, H):
    """
    Exact replication of predict_sequences_multiple_modified:
      for i in range(0, len(data), H):
          curr_frame = data[i]
          for j in range(H):
              pred = model(curr_frame)
              curr_frame = shift_left(curr_frame) + [pred]
    Batches all starting frames → only H forward passes total.
    """
    model.eval()
    starts = list(range(0, len(x_windows), H))
    frames = torch.tensor(x_windows[starts], dtype=torch.float32, device=device)
    preds  = []
    with torch.no_grad():
        for _ in range(H):
            p = model(frames).squeeze(-1).cpu().numpy()     # (n_starts,)
            preds.append(p)
            new_col          = torch.zeros(len(frames), 1, N_FEAT, device=device)
            new_col[:, 0, 0] = torch.tensor(p, device=device)  # predicted close
            frames = torch.cat([frames[:, 1:, :], new_col], dim=1)
    return np.array(preds).T.flatten()   # shape: (n_starts × H,)


# ── Horizon fallback ──────────────────────────────────────────────────────────
def resolve_horizon(n_test, H):
    if n_test >= MIN_MULT * H:
        return H, False, ""
    for h in sorted([x for x in HORIZONS if x < H], reverse=True):
        if n_test >= MIN_MULT * h:
            return h, True, f"only {n_test} windows, fallback from H={H}"
    return 3, True, f"only {n_test} windows, fallback to H=3"

def evaluate(model, xw, yw, H, n_test):
    actual_h, fallback, reason = resolve_horizon(n_test, H)
    preds = rollout_batched(model, xw, actual_h)
    n = min(len(preds), len(yw))
    p, t = preds[:n], yw[:n]
    return dict(
        actual_horizon=actual_h, fallback=fallback, fallback_reason=reason,
        n_test_windows=n_test,   n_pairs_evaluated=n,
        mae=mean_absolute_error(t, p),
        mse=mean_squared_error(t, p),
        r2=r2_score(t, p) if n > 1 else float("nan"),
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    use_amp  = (device.type == "cuda")
    criterion = nn.MSELoss()

    print(f"\n{'='*68}")
    print(f"  CORRECTED ARCHITECTURES  |  Group-{args.group}")
    print(f"  {args.rounds}R × {args.epochs}E  |  Device: {device}")
    print(f"  Models : {args.models}")
    print(f"  Horizons: {args.horizons}")
    print(f"{'='*68}\n")

    # Pre-load all test data once
    eval_data = {}
    for s in EVAL_STOCKS:
        xw, yw, nw = load_test(s)
        eval_data[s] = (xw, yw, nw)
        print(f"  Test  {s}: {nw} windows")
    print()

    all_rows = []
    t_total  = time.time()

    for mname in args.models:
        print(f"\n{'─'*55}  {mname}  [Group-{args.group}]")
        # Separate checkpoint namespace so corrected models never clash with old ones
        ckpt = os.path.join(MODEL_DIR, f"{mname}_corrected_{args.group}_pt.pt")

        model     = build_model(mname)
        optimizer = optim.Adam(model.parameters(), lr=LR)

        if args.skip_train and os.path.exists(ckpt):
            print(f"  [skip-train] loading {os.path.basename(ckpt)}")
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        else:
            if os.path.exists(ckpt):
                print(f"  Resuming from {os.path.basename(ckpt)}")
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

            for rnd in range(args.rounds):
                rnd_t = time.time()
                print(f"  Round {rnd+1}/{args.rounds}  ({len(TRAIN_STOCKS)} stocks)",
                      end="", flush=True)
                for s in TRAIN_STOCKS:
                    try:
                        tx, ty = load_train(s)
                        train_stock(model, tx, ty, optimizer, criterion,
                                    args.epochs, use_amp)
                        print(f" {s}✓", end="", flush=True)
                    except Exception as e:
                        print(f" {s}✗({e})", end="", flush=True)
                print(f"  [{time.time()-rnd_t:.0f}s]")

            torch.save(model.state_dict(), ckpt)
            print(f"  Saved → {os.path.basename(ckpt)}")

        # ── Evaluation ──────────────────────────────────────────────────────
        print(f"\n  Evaluating {mname}...")
        model.eval()
        for s in EVAL_STOCKS:
            xw, yw, nw = eval_data[s]
            for H in args.horizons:
                t0  = time.time()
                res = evaluate(model, xw, yw, H, nw)
                fb  = f"  ⚠→{res['actual_horizon']}" if res['fallback'] else ""
                print(f"    {s} H={H:>3d}: MAE={res['mae']:.5f}  MSE={res['mse']:.6f}"
                      f"  R²={res['r2']:+.3f}  [{time.time()-t0:.2f}s]{fb}")
                all_rows.append(dict(
                    group=args.group, model=mname, stock=s,
                    requested_horizon=H, **res,
                ))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Save CSV ──────────────────────────────────────────────────────────────
    ts      = datetime.now().strftime("%Y%m%d_%H%M")
    out_csv = os.path.join(RESULTS_DIR, f"corrected_baselines_g{args.group}_{ts}.csv")
    df      = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    print(f"\n  Results → {out_csv}")

    pivot = df.groupby(["model","requested_horizon"])["mae"].mean().unstack("requested_horizon")
    pivot.columns = [f"H={c}" for c in pivot.columns]
    print(f"\n{'='*68}")
    print(f"  MEAN MAE — Group-{args.group}  (corrected architectures)")
    print(f"{'='*68}")
    print(pivot.to_string(float_format=lambda x: f"{x:.5f}"))
    print(f"\n  Total: {(time.time()-t_total)/60:.1f} min\n")


if __name__ == "__main__":
    main()
