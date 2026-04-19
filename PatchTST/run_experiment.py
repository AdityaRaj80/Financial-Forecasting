"""
Top-level entry point for the PatchTST vs FNSPID comparison.

For each stock-group size in {5, 25, 50}:
  1. Sequentially train a single shared PatchTST checkpoint over the group
     for NUM_TRAINING_ROUNDS rounds (mirrors FNSPID's outer loop).
  2. Evaluate the resulting checkpoint on PRED_NAMES = [KO, AMD, TSM, GOOG, WMT]
     using the same per-window normalised metrics that FNSPID reports.
  3. Save per-group JSON results and a final aggregate CSV.

Usage (from PatchTST/ directory):
    python run_experiment.py                # all groups (5, 25, 50)
    python run_experiment.py --groups 5     # only the 5-stock group
    python run_experiment.py --groups 5 25  # 5 and 25
"""

import os
import csv
import json
import argparse

import torch

from config import (
    NAMES_5, NAMES_25, NAMES_50, PRED_NAMES, OUTPUT_DIR,
)
from trainer import train_group
from evaluator import evaluate_group


# Keys are the FNSPID "label" for each group (5 / 25 / 50).
# Values are (stock_list, actual_num_csvs) where actual_num_csvs = len(stock_list).
# FNSPID derives num_csvs = len(names) at runtime, so:
#   FNSPID label=5  → actual 5   (unchanged)
#   FNSPID label=25 → actual 24  (their list has 24, not 25, even in the original)
#   FNSPID label=50 → actual 50  (unchanged)
# We exclude BRK-B (not in Data/full_history/), so:
#   our label=5  → actual 5
#   our label=25 → actual 23  (FNSPID's 24 − BRK-B)
#   our label=50 → actual 49  (FNSPID's 50 − BRK-B)
GROUPS = {
    5:  (NAMES_5,  len(NAMES_5)),
    25: (NAMES_25, len(NAMES_25)),
    50: (NAMES_50, len(NAMES_50)),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, nargs="+", default=[5, 25, 50],
                        help="Which group sizes to run (subset of 5 25 50).")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, just evaluate existing checkpoints.")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device (cpu / cuda). Auto-detect if omitted.")
    args = parser.parse_args()

    device = args.device or "cuda"
    print(f"Device: {device}")
    print(f"Groups to run: {args.groups}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    aggregate = []

    for size in args.groups:
        if size not in GROUPS:
            print(f"Skipping unknown group size {size}")
            continue
        stocks, actual_n = GROUPS[size]
        print(f"\n############ GROUP label={size}, actual={actual_n} stocks ############")

        if not args.skip_train:
            train_group(stocks, num_csvs=actual_n, device=device)

        summary = evaluate_group(PRED_NAMES, num_csvs=actual_n, device=device)
        summary["group_label"] = size   # keep the FNSPID label for CSV output
        aggregate.append(summary)

    # Write a flat CSV of every (group, stock) row for easy comparison.
    csv_path = os.path.join(OUTPUT_DIR, "patchtst_nonsentiment_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_label", "actual_stocks", "stock", "n", "mae", "mse", "r2"])
        for s in aggregate:
            for r in s["per_stock"]:
                writer.writerow([
                    s.get("group_label", s["group_size"]),
                    s["group_size"],
                    r.get("stock", ""),
                    r.get("n", ""),
                    r.get("mae", ""),
                    r.get("mse", ""),
                    r.get("r2", ""),
                ])
    print(f"\nWrote aggregate CSV: {csv_path}")

    # And a tiny mean-of-means table
    print("\n=========== Mean metrics across PRED_NAMES ===========")
    print(f"{'label':>6}  {'actual_n':>8}  {'mean_mae':>12}  {'mean_mse':>12}  {'mean_r2':>10}")
    for s in aggregate:
        print(f"{s.get('group_label', s['group_size']):>6}  "
              f"{s['group_size']:>8}  "
              f"{(s['mean_mae'] or 0):>12.6f}  "
              f"{(s['mean_mse'] or 0):>12.6f}  "
              f"{(s['mean_r2'] or 0):>10.4f}")


if __name__ == "__main__":
    main()
