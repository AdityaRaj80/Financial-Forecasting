"""
Step 3 Evaluator — Multi-Phase, Multi-Variant
=============================================
Evaluates all 8 models (Phases 1-3) on PRED_STOCKS across all horizons.

Model variants evaluated:
  {Model}_g{N}_MSE       — Phase 2 fine-tuned (global pre-train -> local MSE)
  {Model}_g{N}_local_MSE — Phase 2 ablation (local MSE only, no pre-train)
  PatchTST_g{N}_Sharpe   — Phase 3 (Sharpe + Kill Switch)
  TFT_g{N}_Sharpe        — Phase 3 (Sharpe + Kill Switch)

Metrics (all models):
  Normalised space : MAE, MSE, R2    (for fair cross-model comparison)
  Dollar space     : MAE, MSE         (absolute prediction error)

Metrics (Sharpe variants only):
  Predicted Sharpe ratio
  Max Drawdown (via simulated portfolio)
  Directional accuracy of Sharpe changes

Usage:
    python evaluator.py --phase 2 --group 50
    python evaluator.py --phase 3 --group 5 --horizon 3
    python evaluator.py --phase all --group 50
"""

from __future__ import annotations

import os
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from config import (
    MODEL_SAVE_DIR, RESULTS_DIR, PRED_STOCKS, HORIZONS,
    SEQUENCE_LENGTH, FINE_TUNE_GROUPS,
    TRANSFORMER_FEATURES, TRANSFORMER_CLOSE_IDX,
    TIMESNET_FEATURES, TIMESNET_CLOSE_IDX,
    PATCHTST_SEQ_LEN, TFT_SEQ_LEN,
    TFT_QUANTILES, MIN_WINDOWS_MULT,
    RISK_FREE_RATE_DAILY, VARIANT_MSE, VARIANT_SHARPE,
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
from models.tft_model import TemporalFusionTransformer, TFTMultiTask
from trainer import predict_autoregressive, ckpt_path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = y_true.ravel(), y_pred.ravel()
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2":  float(r2_score(y_true, y_pred)),
    }


def _horizon_ok(n: int, h: int) -> bool:
    return n >= MIN_WINDOWS_MULT * h


def _compute_sharpe_ratio(returns: np.ndarray,
                           rf: float = RISK_FREE_RATE_DAILY) -> float:
    excess = returns - rf
    if excess.std() < 1e-8:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(252))


def _compute_max_drawdown(equity_curve: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity_curve)
    dd   = (equity_curve - peak) / (peak + 1e-8)
    return float(dd.min())


def _simulated_sharpe(y_pred_h1: np.ndarray, y_true_h1: np.ndarray,
                       y_base: np.ndarray | None = None) -> dict:
    pred_signal  = np.sign(y_pred_h1)
    strategy_ret = pred_signal * y_true_h1
    equity_curve = np.cumprod(1 + strategy_ret)
    sharpe       = _compute_sharpe_ratio(strategy_ret)
    mdd          = _compute_max_drawdown(equity_curve)
    dir_acc      = float((np.sign(y_pred_h1) == np.sign(y_true_h1)).mean())
    return {
        "Sharpe_Ratio": sharpe,
        "Max_Drawdown": mdd,
        "Dir_Accuracy": dir_acc,
    }


# ---------------------------------------------------------------------------
# Per-model evaluators
# ---------------------------------------------------------------------------

def eval_baseline(model_name: str, stock: str, horizon: int,
                  group_size: int, variant: str = VARIANT_MSE) -> dict | None:
    """Evaluate LSTM/GRU/RNN/CNN models using PyTorch."""
    ckpt = ckpt_path(model_name, f"g{group_size}", variant, ext=".pt")
    if not os.path.exists(ckpt):
        return None
    
    builders = {"LSTM": build_lstm, "GRU": build_gru,
                "RNN": build_rnn,   "CNN": build_cnn}
    model = builders[model_name](input_dim=len(BASELINE_FEATURES)).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    try:
        loader = BaselineDataLoader(stock)
        x_test, y_test, y_base = loader.get_test_data()
    except Exception as e:
        print(f"  [SKIP] {model_name} {stock}: {e}")
        return None

    if not _horizon_ok(len(x_test), horizon):
        return None

    # Autoregressive rollout in PyTorch
    preds  = predict_autoregressive(model, x_test, SEQUENCE_LENGTH, horizon)
    y_pred = preds[:, -1]
    y_true = y_test[:, 0]

    m_norm   = _metrics(y_true, y_pred)
    y_t_dol  = y_base[:, 0] * (1 + y_true)
    y_p_dol  = y_base[:, 0] * (1 + y_pred)
    m_dollar = _metrics(y_t_dol, y_p_dol)
    fin_m    = _simulated_sharpe(y_pred, y_true)
    return {
        **{f"norm_{k}": v for k, v in m_norm.items()},
        **{f"dollar_{k}": v for k, v in m_dollar.items()},
        **fin_m,
    }


def _eval_torch_minmax(model_cls, model_kwargs: dict,
                        ckpt: str, stock: str, horizon: int,
                        feature_cols: list, close_idx: int,
                        stride: int | None = None,
                        channels_first: bool = False) -> dict | None:
    if not os.path.exists(ckpt):
        return None

    model = model_cls(**model_kwargs).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    try:
        loader = MinMaxDataLoader(stock, feature_cols, close_idx)
        X, y   = loader.get_test_sequences(horizon, stride=stride or horizon)
    except Exception as e:
        print(f"  [SKIP] {e}")
        return None

    if not _horizon_ok(len(X), horizon):
        return None

    if channels_first:
        X = X.transpose(0, 2, 1)

    with torch.no_grad():
        inp  = torch.tensor(X).to(DEVICE)
        out  = model(inp).cpu().numpy()

    if out.ndim == 2 and out.shape[1] == horizon * len(feature_cols):
        out = out.reshape(len(X), horizon, len(feature_cols))
        y_pred = out[:, :, close_idx]
    else:
        y_pred = out

    m     = _metrics(y[:, -1], y_pred[:, -1])
    y_t_d = loader.inverse_close(y[:, -1:]).ravel()
    y_p_d = loader.inverse_close(y_pred[:, -1:]).ravel()
    m_dol = _metrics(y_t_d, y_p_d)
    fin_m = _simulated_sharpe(y_pred[:, -1], y[:, -1])
    return {
        **{f"norm_{k}": v for k, v in m.items()},
        **{f"dollar_{k}": v for k, v in m_dol.items()},
        **fin_m,
    }


def eval_transformer(stock: str, horizon: int, group_size: int,
                      variant: str = VARIANT_MSE) -> dict | None:
    ckpt = ckpt_path("Transformer", f"g{group_size}", variant, horizon)
    d    = len(TRANSFORMER_FEATURES)
    return _eval_torch_minmax(
        FNSPIDTransformer,
        {"d_input": d, "horizon": horizon},
        ckpt, stock, horizon,
        TRANSFORMER_FEATURES, TRANSFORMER_CLOSE_IDX,
        stride=horizon,
    )


def eval_timesnet(stock: str, horizon: int, group_size: int,
                   variant: str = VARIANT_MSE) -> dict | None:
    ckpt   = ckpt_path("TimesNet", f"g{group_size}", variant, horizon)
    n_feat = len(TIMESNET_FEATURES)
    return _eval_torch_minmax(
        FNSPIDTimesNet,
        {"input_features": n_feat, "sequence_length": SEQUENCE_LENGTH,
         "output_length": horizon},
        ckpt, stock, horizon,
        TIMESNET_FEATURES, TIMESNET_CLOSE_IDX,
        stride=1, channels_first=True,
    )


def eval_patchtst(stock: str, horizon: int, group_size: int,
                   variant: str = VARIANT_MSE) -> dict | None:
    ckpt = ckpt_path("PatchTST", f"g{group_size}", variant, horizon)
    if not os.path.exists(ckpt):
        return None

    model = PatchTST(horizon=horizon).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    try:
        loader = AdvancedDataLoader(stock, PATCHTST_SEQ_LEN)
        X, y   = loader.get_test_sequences(horizon, stride=1)
    except Exception as e:
        print(f"  [SKIP] PatchTST {stock}: {e}")
        return None

    if not _horizon_ok(len(X), horizon):
        return None

    with torch.no_grad():
        y_pred = model(torch.tensor(X).to(DEVICE)).cpu().numpy()

    m     = _metrics(y[:, -1], y_pred[:, -1])
    y_t_d = loader.inverse_close(y[:, -1:]).ravel()
    y_p_d = loader.inverse_close(y_pred[:, -1:]).ravel()
    m_dol = _metrics(y_t_d, y_p_d)
    fin_m = _simulated_sharpe(y_pred[:, -1], y[:, -1])
    return {
        **{f"norm_{k}": v for k, v in m.items()},
        **{f"dollar_{k}": v for k, v in m_dol.items()},
        **fin_m,
    }


def eval_patchtst_sharpe(stock: str, horizon: int, group_size: int) -> dict | None:
    ckpt = ckpt_path("PatchTST", f"g{group_size}", VARIANT_SHARPE, horizon)
    if not os.path.exists(ckpt):
        return None

    model = PatchTSTMultiTask(horizon=horizon).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    try:
        loader = AdvancedDataLoader(stock, PATCHTST_SEQ_LEN)
        X, y   = loader.get_test_sequences(horizon, stride=1)
    except Exception as e:
        print(f"  [SKIP] PatchTST-Sharpe {stock}: {e}")
        return None

    if not _horizon_ok(len(X), horizon):
        return None

    with torch.no_grad():
        inp    = torch.tensor(X).to(DEVICE)
        r_pred, v_pred, s_pred = model(inp)
        r_pred = r_pred.cpu().numpy()

    m     = _metrics(y[:, -1], r_pred[:, -1])
    y_t_d = loader.inverse_close(y[:, -1:]).ravel()
    y_p_d = loader.inverse_close(r_pred[:, -1:]).ravel()
    m_dol = _metrics(y_t_d, y_p_d)
    fin_m = _simulated_sharpe(r_pred[:, -1], y[:, -1])
    return {
        **{f"norm_{k}": v for k, v in m.items()},
        **{f"dollar_{k}": v for k, v in m_dol.items()},
        **fin_m,
    }


def eval_tft(stock: str, horizon: int, group_size: int,
              variant: str = VARIANT_MSE) -> dict | None:
    ckpt = ckpt_path("TFT", f"g{group_size}", variant, horizon)
    if not os.path.exists(ckpt):
        return None

    model = TemporalFusionTransformer(horizon=horizon).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    try:
        loader = AdvancedDataLoader(stock, TFT_SEQ_LEN)
        X, y   = loader.get_test_sequences(horizon, stride=1)
    except Exception as e:
        print(f"  [SKIP] TFT {stock}: {e}")
        return None

    if not _horizon_ok(len(X), horizon):
        return None

    with torch.no_grad():
        y_pred = model.point_forecast(
            torch.tensor(X).to(DEVICE)
        ).cpu().numpy()

    m     = _metrics(y[:, -1], y_pred[:, -1])
    y_t_d = loader.inverse_close(y[:, -1:]).ravel()
    y_p_d = loader.inverse_close(y_pred[:, -1:]).ravel()
    m_dol = _metrics(y_t_d, y_p_d)
    fin_m = _simulated_sharpe(y_pred[:, -1], y[:, -1])
    return {
        **{f"norm_{k}": v for k, v in m.items()},
        **{f"dollar_{k}": v for k, v in m_dol.items()},
        **fin_m,
    }


def eval_tft_sharpe(stock: str, horizon: int, group_size: int) -> dict | None:
    ckpt = ckpt_path("TFT", f"g{group_size}", VARIANT_SHARPE, horizon)
    if not os.path.exists(ckpt):
        return None

    model = TFTMultiTask(horizon=horizon).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    try:
        loader = AdvancedDataLoader(stock, TFT_SEQ_LEN)
        X, y   = loader.get_test_sequences(horizon, stride=1)
    except Exception as e:
        print(f"  [SKIP] TFT-Sharpe {stock}: {e}")
        return None

    if not _horizon_ok(len(X), horizon):
        return None

    with torch.no_grad():
        inp    = torch.tensor(X).to(DEVICE)
        r_pred, v_pred, s_pred = model(inp)
        r_pred = r_pred.cpu().numpy()

    m     = _metrics(y[:, -1], r_pred[:, -1])
    y_t_d = loader.inverse_close(y[:, -1:]).ravel()
    y_p_d = loader.inverse_close(r_pred[:, -1:]).ravel()
    m_dol = _metrics(y_t_d, y_p_d)
    fin_m = _simulated_sharpe(r_pred[:, -1], y[:, -1])
    return {
        **{f"norm_{k}": v for k, v in m.items()},
        **{f"dollar_{k}": v for k, v in m_dol.items()},
        **fin_m,
    }


# ---------------------------------------------------------------------------
# Master evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(group_size: int, horizons: list,
                   stocks: list = None,
                   phases: list = None) -> "pd.DataFrame":
    if stocks is None:
        stocks = PRED_STOCKS
    if phases is None:
        phases = [2, 3]

    rows = []
    g    = group_size

    def _add(model, variant, stock, h, fn):
        print(f"  {model:20s} | {variant:12s} | H={h:3d} | {stock} ...", end=" ")
        res = fn()
        if res is None:
            print("SKIP")
            return
        rows.append({
            "Model": model, "Variant": variant,
            "Group": g, "Horizon": h, "Stock": stock,
            **res,
        })
        sharpe = res.get("Sharpe_Ratio", 0)
        mae    = res.get("norm_MAE", 0)
        print(f"MAE={mae:.6f} Sharpe={sharpe:.3f}")

    for h in horizons:
        for stock in stocks:
            if 2 in phases:
                _add("LSTM",        VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_baseline("LSTM",  s, hh, g))
                _add("GRU",         VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_baseline("GRU",   s, hh, g))
                _add("RNN",         VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_baseline("RNN",   s, hh, g))
                _add("CNN",         VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_baseline("CNN",   s, hh, g))
                _add("Transformer", VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_transformer(s, hh, g))
                _add("TimesNet",    VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_timesnet(s, hh, g))
                _add("PatchTST",    VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_patchtst(s, hh, g))
                _add("TFT",         VARIANT_MSE, stock, h,
                     lambda s=stock, hh=h: eval_tft(s, hh, g))
                # ablation: local-only fine-tune
                _add("PatchTST", "local_MSE", stock, h,
                     lambda s=stock, hh=h: eval_patchtst(s, hh, g, variant="local_MSE"))
                _add("TFT",      "local_MSE", stock, h,
                     lambda s=stock, hh=h: eval_tft(s, hh, g, variant="local_MSE"))

            if 3 in phases:
                _add("PatchTST", VARIANT_SHARPE, stock, h,
                     lambda s=stock, hh=h: eval_patchtst_sharpe(s, hh, g))
                _add("TFT",      VARIANT_SHARPE, stock, h,
                     lambda s=stock, hh=h: eval_tft_sharpe(s, hh, g))

    return pd.DataFrame(rows)


def save_and_print(df: "pd.DataFrame", group_size: int, tag: str = "") -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M")
    name = f"step3_g{group_size}_{tag}_{ts}.csv"
    path = os.path.join(RESULTS_DIR, name)
    df.to_csv(path, index=False)
    print(f"\nResults saved -> {path}")

    metric_cols = [c for c in
                   ["norm_MAE", "norm_MSE", "norm_R2",
                    "dollar_MAE", "Sharpe_Ratio", "Max_Drawdown"]
                   if c in df.columns]
    summary = (
        df.groupby(["Model", "Variant", "Horizon"])[metric_cols]
          .mean()
          .reset_index()
          .sort_values(["Horizon", "norm_MAE"])
    )
    print("\n" + "="*80)
    print(f"SUMMARY -- g{group_size} -- stocks: {', '.join(df['Stock'].unique())}")
    print("="*80)
    print(summary.to_string(index=False, float_format="%.5f"))
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 3 Evaluator")
    parser.add_argument("--phase",   default="all",
                        help="Phases to eval: 2, 3, or all")
    parser.add_argument("--group",   type=int, default=50)
    parser.add_argument("--horizon", type=int, default=None)
    args = parser.parse_args()

    phases   = [2, 3] if args.phase == "all" else [int(p) for p in args.phase.split(",")]
    horizons = [args.horizon] if args.horizon else HORIZONS

    df = run_evaluation(args.group, horizons, PRED_STOCKS, phases)
    if not df.empty:
        save_and_print(df, args.group, tag=f"phase{'_'.join(map(str, phases))}")
