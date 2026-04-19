"""
Step 3 — Master Pipeline (Train + Evaluate)
==========================================
Executes the 3-phase conference-grade experimental design:

  Phase 1 — Global Pre-Training   : ALL 8 models × ~350 stocks × MSE
  Phase 2 — Local Fine-Tuning     : ALL 8 models × 5/25/50 groups × MSE
  Phase 3 — Sharpe Optimisation   : PatchTST & TFT × 5/25/50 × Sharpe loss

After each phase, runs evaluation on PRED_STOCKS and saves results CSV.

Quick start:
    python run_all.py                              # full 3-phase pipeline
    python run_all.py --phase 1                    # global pre-train only
    python run_all.py --phase 2 --group 50         # local fine-tune on g50
    python run_all.py --phase 3 --group 5          # Sharpe fine-tune on g5
    python run_all.py --skip-train --group 50      # eval only (needs checkpoints)
    python run_all.py --horizon 3                  # single horizon
"""

import argparse
import os
import sys
import time
from datetime import datetime

from config import HORIZONS, PRED_STOCKS, ALL_350_TICKERS, FINE_TUNE_GROUPS
from trainer import (
    ALL_MODELS, BASELINE_MODELS,
    run_phase1, run_phase2, run_phase3,
)
from evaluator import run_evaluation, save_and_print


def main():
    parser = argparse.ArgumentParser(description="Step 3 Master Pipeline")
    parser.add_argument("--phase",      default="all",
                        choices=["1", "2", "3", "all"],
                        help="Phase to run (default: all)")
    parser.add_argument("--models",     nargs="+", default=None,
                        help="Override model list for Phase 1 & 2")
    parser.add_argument("--group",      type=int, default=None,
                        help="Single fine-tuning group (default: 5, 25, 50)")
    parser.add_argument("--horizon",    type=int, default=None,
                        help="Single horizon (default: all 5)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, run evaluation only")
    parser.add_argument("--stocks",     nargs="+", default=None,
                        help="Override global training stock list")
    parser.add_argument("--eval-stocks", nargs="+", default=None,
                        help="Override evaluation stock list")
    args = parser.parse_args()

    models      = args.models      or ALL_MODELS
    groups      = [args.group]     if args.group   else FINE_TUNE_GROUPS
    horizons    = [args.horizon]   if args.horizon  else HORIZONS
    stocks      = args.stocks      or ALL_350_TICKERS
    eval_stocks = args.eval_stocks or PRED_STOCKS

    print(f"\n{'='*70}")
    print(f"STEP 3 — Multi-Horizon Financial Forecasting")
    print(f"{'='*70}")
    print(f"  Phase        : {args.phase}")
    print(f"  Models       : {', '.join(models)}")
    print(f"  Groups       : {groups}")
    print(f"  Horizons     : {horizons}")
    print(f"  Train stocks : {len(stocks)}")
    print(f"  Eval stocks  : {eval_stocks}")
    print(f"  Skip train   : {args.skip_train}")
    print(f"{'='*70}\n")

    t_start = time.time()

    # ── Training ─────────────────────────────────────────────────────────────
    if not args.skip_train:
        if args.phase in ("1", "all"):
            print("\n>>> PHASE 1: Global Pre-Training")
            try:
                run_phase1(models, stocks, horizons)
            except Exception as e:
                print(f"  [PHASE 1 ERROR] {e}")
                import traceback; traceback.print_exc()

        if args.phase in ("2", "all"):
            print("\n>>> PHASE 2: Local Fine-Tuning")
            try:
                run_phase2(models, groups, horizons)
            except Exception as e:
                print(f"  [PHASE 2 ERROR] {e}")
                import traceback; traceback.print_exc()

        if args.phase in ("3", "all"):
            print("\n>>> PHASE 3: Sharpe Optimisation")
            try:
                run_phase3(models, groups, horizons)
            except Exception as e:
                print(f"  [PHASE 3 ERROR] {e}")
                import traceback; traceback.print_exc()

    # ── Evaluation ────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"EVALUATION")
    print(f"{'='*70}")

    phases_to_eval = {
        "1": [],              # Phase 1 checkpoints named "global" — not typical eval target
        "2": [2],
        "3": [3],
        "all": [2, 3],
    }.get(args.phase, [2, 3])

    if not phases_to_eval:
        print("  Phase 1 produces only global checkpoints — run Phase 2 first to evaluate.")
        sys.exit(0)

    all_results = []
    for g in groups:
        df = run_evaluation(g, horizons, eval_stocks, phases_to_eval)
        if not df.empty:
            path = save_and_print(df, g, tag=f"phase{args.phase}")
            all_results.append((g, path))

    elapsed = (time.time() - t_start) / 60
    print(f"\n{'='*70}")
    print(f"✓ Pipeline complete in {elapsed:.1f} min")
    for g, path in all_results:
        print(f"  g{g} results → {path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
