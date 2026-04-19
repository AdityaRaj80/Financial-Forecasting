"""
FNSPID Baseline Evaluation — PyTorch GPU version
Models: LSTM, GRU, RNN, CNN
Groups: 5 / 25 / 50 stocks trained; always evaluate on KO, AMD, TSM, GOOG, WMT
Horizons: 3, 10, 50, 100, 200
Protocol: 20 epochs × 3 rounds  (exact paper replication)

Run from your FNSPID folder:
    python run_baselines_gpu.py --group 25
    python run_baselines_gpu.py --group 50
    python run_baselines_gpu.py --group 5 --models GRU RNN CNN

GPU is used automatically if CUDA is available.
"""

import os, sys, time, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ── Paths (relative to this script's location) ───────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATA_DIR    = os.path.join(REPO_ROOT, "FNSPID_Financial_News_Dataset",
                           "dataset_test", "LSTM-for-Time-Series-Prediction", "data")
MODEL_DIR   = os.path.join(SCRIPT_DIR, "saved_models")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Stock lists (mirrors FNSPID config.py exactly) ───────────────────────────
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

# ── Config ────────────────────────────────────────────────────────────────────
SEQ_LEN  = 50
IN_LEN   = SEQ_LEN - 1   # 49 timesteps input
N_FEAT   = 2             # Close + Volume
SPLIT    = 0.85
EPOCHS   = 20            # paper: 20 epochs per round
ROUNDS   = 3             # paper: 3 rounds of continual learning
BATCH    = 32
LR       = 1e-3
HORIZONS = [3, 10, 50, 100, 200]
MIN_MULT = 2             # fallback: need >= 2*H test windows

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--models",   nargs="+", default=["LSTM","GRU","RNN","CNN"])
parser.add_argument("--group",    type=int,  choices=[5,25,50], default=25)
parser.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
parser.add_argument("--epochs",   type=int,  default=EPOCHS)
parser.add_argument("--rounds",   type=int,  default=ROUNDS)
parser.add_argument("--skip-train", action="store_true")
args = parser.parse_args()

TRAIN_STOCKS = GROUP_STOCKS[args.group]

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  GPU: {gpu_name}  ({vram:.1f} GB VRAM)")
    # Allow memory growth (avoids pre-allocating all VRAM)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
else:
    print("  Running on CPU (no CUDA device found)")

# ── PyTorch Models ─────────────────────────────────────────────────────────
class RecurrentModel(nn.Module):
    """4 stacked recurrent layers — mirrors FNSPID Keras architecture exactly."""
    def __init__(self, cell_type="GRU"):
        super().__init__()
        Cell = {"LSTM": nn.LSTM, "GRU": nn.GRU, "RNN": nn.RNN}[cell_type]
        self.rnn1  = Cell(N_FEAT,   100, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.rnn2  = Cell(100, 100, batch_first=True)
        self.rnn3  = Cell(100, 100, batch_first=True)
        self.rnn4  = Cell(100, 100, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc    = nn.Linear(100, 1)

    def forward(self, x):
        # x: (B, 49, 2)
        out, _ = self.rnn1(x)          # (B, 49, 100)
        out    = self.drop1(out)
        out, _ = self.rnn2(out)         # (B, 49, 100)
        out, _ = self.rnn3(out)         # (B, 49, 100)
        out, _ = self.rnn4(out)         # (B, 49, 100)
        out    = out[:, -1, :]          # (B, 100) last timestep
        out    = self.drop2(out)
        return self.fc(out)             # (B, 1)


class CNNModel(nn.Module):
    """Conv1D(64)→Conv1D(64)→Conv1D(128)→GAP→Dense(64)→Dropout→Dense(1)"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(N_FEAT, 64,  kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64,     64,  kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64,     128, kernel_size=3, padding=1)
        self.gap   = nn.AdaptiveAvgPool1d(1)
        self.fc1   = nn.Linear(128, 64)
        self.drop  = nn.Dropout(0.2)
        self.fc2   = nn.Linear(64, 1)
        self.relu  = nn.ReLU()

    def forward(self, x):
        # x: (B, 49, 2) → permute → (B, 2, 49) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))   # (B, 64, 49)
        x = self.relu(self.conv2(x))   # (B, 64, 49)
        x = self.relu(self.conv3(x))   # (B, 128, 49)
        x = self.gap(x).squeeze(-1)    # (B, 128)
        x = self.relu(self.fc1(x))     # (B, 64)
        x = self.drop(x)
        return self.fc2(x)             # (B, 1)


def build_model(name):
    if name == "CNN":
        return CNNModel().to(device)
    return RecurrentModel(cell_type=name).to(device)

# ── Data helpers ──────────────────────────────────────────────────────────────
def resolve_csv(stock):
    for n in [stock, stock.upper(), stock.lower()]:
        p = os.path.join(DATA_DIR, f"{n}.csv")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No CSV for {stock} in {DATA_DIR}")

def norm_windows(windows):
    """Per-window relative normalisation: (price / price[0]) - 1"""
    out = []
    for win in windows:
        nw = []
        for ci in range(win.shape[1]):
            w0 = win[0, ci] if win[0, ci] != 0 else 1.0
            nw.append([(float(p) / float(w0)) - 1.0 for p in win[:, ci]])
        out.append(np.array(nw).T)
    return np.array(out)

def load_train(stock):
    df = pd.read_csv(resolve_csv(stock))[["Close","Volume"]].dropna().reset_index(drop=True)
    vals = df.values.astype(float)
    raw = vals[:int(len(vals) * SPLIT)]
    tx, ty = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        tx.append(w[:-1]); ty.append(w[-1, 0])
    return (torch.tensor(np.array(tx), dtype=torch.float32),
            torch.tensor(np.array(ty), dtype=torch.float32))

def load_test(stock):
    df = pd.read_csv(resolve_csv(stock))[["Close","Volume"]].dropna().reset_index(drop=True)
    vals = df.values.astype(float)
    raw = vals[int(len(vals) * SPLIT):]
    xw, yw = [], []
    for i in range(len(raw) - SEQ_LEN):
        w = norm_windows(raw[i:i+SEQ_LEN][np.newaxis])[0]
        xw.append(w[:-1]); yw.append(w[-1, 0])
    return (np.array(xw, dtype=np.float32),
            np.array(yw, dtype=np.float32),
            len(raw) - SEQ_LEN)

# ── Training ──────────────────────────────────────────────────────────────────
def train_stock(model, tx, ty, optimizer, criterion, epochs, use_amp):
    ds  = TensorDataset(tx, ty.unsqueeze(-1))
    dl  = DataLoader(ds, batch_size=BATCH, shuffle=True,
                     pin_memory=(device.type == "cuda"),
                     num_workers=0)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(xb)
                loss = criterion(pred, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

# ── Rollout (batched) ─────────────────────────────────────────────────────────
def rollout_batched(model, x_windows, H):
    """
    Mirrors predict_sequences_multiple_modified exactly.
    Batches all starting positions → H forward passes total (not H × n_starts).
    """
    model.eval()
    starts = list(range(0, len(x_windows), H))
    frames = torch.tensor(x_windows[starts], dtype=torch.float32, device=device)
    all_preds = []
    with torch.no_grad():
        for _ in range(H):
            p = model(frames).squeeze(-1).cpu().numpy()   # (B,)
            all_preds.append(p)
            new_rows = torch.zeros(len(frames), 1, N_FEAT, device=device)
            new_rows[:, 0, 0] = torch.tensor(p, device=device)
            frames = torch.cat([frames[:, 1:, :], new_rows], dim=1)
    return np.array(all_preds).T.flatten()

# ── Fallback ──────────────────────────────────────────────────────────────────
def resolve_horizon(n_test, H):
    if n_test >= MIN_MULT * H:
        return H, False, ""
    for h in sorted([x for x in HORIZONS if x < H], reverse=True):
        if n_test >= MIN_MULT * h:
            return h, True, f"only {n_test} windows → fallback from {H}"
    return 3, True, f"only {n_test} windows → fallback to 3"

def evaluate(model, xw, yw, H, n_test):
    actual_h, fallback, reason = resolve_horizon(n_test, H)
    preds = rollout_batched(model, xw, actual_h)
    n = min(len(preds), len(yw))
    p, t = preds[:n], yw[:n]
    return dict(
        actual_horizon=actual_h, fallback=fallback, fallback_reason=reason,
        n_test_windows=n_test, n_pairs_evaluated=n,
        mae=mean_absolute_error(t, p),
        mse=mean_squared_error(t, p),
        r2=r2_score(t, p) if n > 1 else float("nan")
    )

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    use_amp = (device.type == "cuda")
    criterion = nn.MSELoss()

    print(f"\n{'='*68}")
    print(f"  Group-{args.group}  |  {args.rounds}R × {args.epochs}E  |  Device: {device}")
    print(f"  Train stocks: {len(TRAIN_STOCKS)}  |  Models: {args.models}")
    print(f"{'='*68}\n")

    # Pre-load test data
    eval_data = {}
    for s in EVAL_STOCKS:
        xw, yw, nw = load_test(s)
        eval_data[s] = (xw, yw, nw)
        print(f"  Test  {s}: windows={nw}")
    print()

    all_rows = []
    t_total = time.time()

    for mname in args.models:
        print(f"\n{'─'*55}  {mname}  [Group-{args.group}]")
        ckpt = os.path.join(MODEL_DIR, f"{mname}_nonsentiment_{args.group}_pt.pt")

        model = build_model(mname)
        optimizer = optim.Adam(model.parameters(), lr=LR)

        if args.skip_train and os.path.exists(ckpt):
            print(f"  [skip-train] loading {ckpt}")
            model.load_state_dict(torch.load(ckpt, map_location=device))
        else:
            if os.path.exists(ckpt):
                print(f"  Resuming from {os.path.basename(ckpt)}")
                model.load_state_dict(torch.load(ckpt, map_location=device))

            for rnd in range(args.rounds):
                rnd_t = time.time()
                print(f"  Round {rnd+1}/{args.rounds}  ({len(TRAIN_STOCKS)} stocks)", end="", flush=True)
                for s in TRAIN_STOCKS:
                    try:
                        tx, ty = load_train(s)
                        train_stock(model, tx, ty, optimizer, criterion, args.epochs, use_amp)
                        print(f" {s}✓", end="", flush=True)
                    except Exception as e:
                        print(f" {s}✗({e})", end="", flush=True)
                print(f"  [{time.time()-rnd_t:.0f}s]")

            torch.save(model.state_dict(), ckpt)
            print(f"  Saved → {os.path.basename(ckpt)}")

        # ── Evaluation ──
        print(f"\n  Evaluating {mname} [Group-{args.group}]...")
        model.eval()
        for s in EVAL_STOCKS:
            xw, yw, nw = eval_data[s]
            for H in args.horizons:
                t0 = time.time()
                res = evaluate(model, xw, yw, H, nw)
                fb = f"  ⚠→{res['actual_horizon']}" if res['fallback'] else ""
                print(f"    {s} H={H:>3d}: MAE={res['mae']:.5f}  MSE={res['mse']:.6f}"
                      f"  R²={res['r2']:+.3f}  [{time.time()-t0:.2f}s]{fb}")
                all_rows.append(dict(group=args.group, model=mname, stock=s,
                                     requested_horizon=H, **res))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Save CSV ──
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_csv = os.path.join(RESULTS_DIR, f"gpu_baselines_g{args.group}_{ts}.csv")
    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    print(f"\n  Results → {out_csv}")

    pivot = df.groupby(["model","requested_horizon"])["mae"].mean().unstack("requested_horizon")
    pivot.columns = [f"H={c}" for c in pivot.columns]
    print(f"\n{'='*68}")
    print(f"  MEAN MAE — Group-{args.group}")
    print(f"{'='*68}")
    print(pivot.to_string(float_format=lambda x: f"{x:.5f}"))
    print(f"\n  Total: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
