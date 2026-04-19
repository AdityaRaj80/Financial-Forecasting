"""
make_patchtst_tft_comparison.py
================================
After running run_patchtst_tft.py, call this script to merge the new
PatchTST/TFT results with the existing Transformer/TimesNet results and
write a formatted Excel workbook for the paper.

Usage:
    python make_patchtst_tft_comparison.py
    python make_patchtst_tft_comparison.py --ptft results/patchtst_tft_20260415_1200.csv

Outputs:
    results/FNSPID_PatchTST_TFT_Comparison.xlsx
"""

import os
import glob
import argparse
import pandas as pd
import numpy as np

_HERE       = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_HERE, "results")
HORIZONS    = [3, 10, 50, 100, 200]

# Metrics to include
METRICS = [
    ("mae",     "MAE (scaled)",   ".6f"),
    ("mse",     "MSE (scaled)",   ".6f"),
    ("r2",      "R²  (scaled)",   ".4f"),
    ("mae_raw", "MAE (raw $)",    ".4f"),
    ("mse_raw", "MSE (raw $)",    ".2f"),
    ("r2_raw",  "R²  (raw $)",    ".4f"),
]


def _latest(pattern: str) -> str | None:
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, pattern)))
    return files[-1] if files else None


def _load_results(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[~df["skipped"]].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptft",  default=None,
                        help="Path to patchtst_tft CSV (auto-detect if omitted)")
    parser.add_argument("--tftn",  default=None,
                        help="Path to transformer_timesnet CSV (auto-detect if omitted)")
    args = parser.parse_args()

    ptft_path = args.ptft  or _latest("patchtst_tft_*.csv")
    tftn_path = args.tftn  or _latest("transformer_timesnet_*.csv")

    if ptft_path is None:
        raise FileNotFoundError(
            "No patchtst_tft_*.csv found. Run run_patchtst_tft.py first."
        )
    if tftn_path is None:
        raise FileNotFoundError(
            "No transformer_timesnet_*.csv found. Run run_transformer_timesnet.py first."
        )

    print(f"PatchTST/TFT results : {ptft_path}")
    print(f"Transformer/TimesNet : {tftn_path}")

    df_pt = _load_results(ptft_path)
    df_tt = _load_results(tftn_path)
    df    = pd.concat([df_tt, df_pt], ignore_index=True)

    all_models = df["model"].unique().tolist()

    out_path = os.path.join(RESULTS_DIR, "FNSPID_PatchTST_TFT_Comparison.xlsx")

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:

        # ── Sheet 1: Mean MAE (scaled) pivot ─────────────────────────────────
        pivot_mae = (
            df.groupby(["model", "actual_horizon"])["mae"]
            .mean()
            .reset_index()
            .pivot(index="model", columns="actual_horizon", values="mae")
        )
        pivot_mae.columns = [f"H={h}" for h in pivot_mae.columns]
        pivot_mae.index.name = "Model"
        pivot_mae.to_excel(writer, sheet_name="MAE_Scaled", float_format="%.6f")

        # ── Sheet 2: Mean MAE (raw $) pivot ──────────────────────────────────
        pivot_raw = (
            df.groupby(["model", "actual_horizon"])["mae_raw"]
            .mean()
            .reset_index()
            .pivot(index="model", columns="actual_horizon", values="mae_raw")
        )
        pivot_raw.columns = [f"H={h}" for h in pivot_raw.columns]
        pivot_raw.index.name = "Model"
        pivot_raw.to_excel(writer, sheet_name="MAE_Raw_Dollars", float_format="%.4f")

        # ── Sheet 3: All metrics pivot ────────────────────────────────────────
        rows = []
        for metric_col, metric_label, fmt in METRICS:
            if metric_col not in df.columns:
                continue
            piv = (
                df.groupby(["model", "actual_horizon"])[metric_col]
                .mean()
                .reset_index()
                .pivot(index="model", columns="actual_horizon", values=metric_col)
            )
            piv.columns = [f"H={h}" for h in piv.columns]
            piv.index.name = "Model"
            piv.insert(0, "Metric", metric_label)
            rows.append(piv)
        all_metrics_df = pd.concat(rows)
        all_metrics_df.to_excel(writer, sheet_name="All_Metrics_Pivot")

        # ── Sheet 4: Per-stock detail ─────────────────────────────────────────
        detail = df[["model", "stock", "actual_horizon", "mae", "mse", "r2",
                     "mae_raw", "mse_raw", "r2_raw", "n_pairs"]].copy()
        detail = detail.sort_values(["model", "actual_horizon", "stock"])
        detail.to_excel(writer, sheet_name="Per_Stock_Detail", index=False)

        # ── Sheet 5: Improvement over TimesNet (MAE scaled) ──────────────────
        tn_mae = (
            df[df["model"] == "TimesNet"]
            .groupby("actual_horizon")["mae"].mean()
        )
        improvement_rows = []
        for model in all_models:
            if model == "TimesNet":
                continue
            m_mae = df[df["model"] == model].groupby("actual_horizon")["mae"].mean()
            for h in HORIZONS:
                if h in tn_mae.index and h in m_mae.index:
                    delta = tn_mae[h] - m_mae[h]      # positive = better than TimesNet
                    pct   = 100 * delta / tn_mae[h]
                    improvement_rows.append({
                        "Model":     model,
                        "Horizon":   f"H={h}",
                        "TimesNet MAE": round(tn_mae[h], 6),
                        f"{model} MAE": round(m_mae[h], 6),
                        "Δ MAE (↓ better)": round(delta, 6),
                        "% Improvement":    round(pct, 2),
                    })
        if improvement_rows:
            imp_df = pd.DataFrame(improvement_rows)
            imp_df.to_excel(writer, sheet_name="Improvement_vs_TimesNet", index=False)

        # ── Sheet 6: Improvement over Transformer (MAE scaled) ───────────────
        tf_mae = (
            df[df["model"] == "Transformer"]
            .groupby("actual_horizon")["mae"].mean()
        )
        imp2_rows = []
        for model in all_models:
            if model == "Transformer":
                continue
            m_mae = df[df["model"] == model].groupby("actual_horizon")["mae"].mean()
            for h in HORIZONS:
                if h in tf_mae.index and h in m_mae.index:
                    delta = tf_mae[h] - m_mae[h]
                    pct   = 100 * delta / tf_mae[h]
                    imp2_rows.append({
                        "Model":      model,
                        "Horizon":    f"H={h}",
                        "Transformer MAE": round(tf_mae[h], 6),
                        f"{model} MAE":    round(m_mae[h], 6),
                        "Δ MAE (↓ better)": round(delta, 6),
                        "% Improvement":    round(pct, 2),
                    })
        if imp2_rows:
            imp2_df = pd.DataFrame(imp2_rows)
            imp2_df.to_excel(writer, sheet_name="Improvement_vs_Transformer", index=False)

        # ── Sheet 7: Raw data ─────────────────────────────────────────────────
        df.to_excel(writer, sheet_name="Raw_Data", index=False)

    print(f"\nComparison workbook → {out_path}")

    # Console summary
    print("\n=== Mean MAE (scaled) across KO/AMD/TSM/GOOG/WMT ===")
    print(pivot_mae.to_string(float_format=lambda x: f"{x:.6f}"))
    print("\n=== Mean MAE (raw $) ===")
    print(pivot_raw.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
