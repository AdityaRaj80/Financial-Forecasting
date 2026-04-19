"""
run_all_sentiment_models.py
===========================
Unified runner that imports each model from its own file and runs
training + evaluation for all 8 models with sentiment.

Models: LSTM, GRU, RNN, CNN, Transformer, TimesNet, PatchTST, TFT
Groups: G5, G25, G50
Eval:   KO, AMD, TSM, GOOG, WMT
Horizons: 3, 10, 50, 100, 200

Usage:
    python run_all_sentiment_models.py --group 5
    python run_all_sentiment_models.py --group 5 --models LSTM GRU
    python run_all_sentiment_models.py --group 25 --models PatchTST TFT --horizons 3 10
    python run_all_sentiment_models.py --group 5 --skip-train
    python run_all_sentiment_models.py --group 50 --sentiment_tag finbert_tone
"""

from __future__ import annotations
import os, sys, time, argparse
from datetime import datetime

import pandas as pd
import torch

# Add models directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shared_utils import (
    DEVICE, USE_AMP, EVAL_STOCKS, GROUP_STOCKS, HORIZONS_ALL,
    TRANS_PRICE_COLS, TRANS_CLOSE_IDX,
    TN_PRICE_COLS, TN_CLOSE_IDX,
    PT_PRICE_COLS, PT_CLOSE_IDX,
    set_sentiment_config, rec_load_test,
    eval_recurrent, eval_direct,
    make_row, print_result,
)

# Import model modules
import lstm_model
import gru_model
import rnn_model
import cnn_model
import transformer_model
import timesnet_model
import patchtst_model
import tft_model

ALL_MODELS = ["LSTM", "GRU", "RNN", "CNN",
              "Transformer", "TimesNet", "PatchTST", "TFT"]

_VALID_TAGS = ("finbert", "finbert_tone", "financialbert")


def main():
    parser = argparse.ArgumentParser(
        description="LLM sentiment -- 8 models, 5 horizons, 3 groups (modular)"
    )
    parser.add_argument("--models",        nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--group",         type=int, choices=[5, 25, 50], default=5)
    parser.add_argument("--horizons",      nargs="+", type=int, default=HORIZONS_ALL)
    parser.add_argument("--skip-train",    action="store_true")
    parser.add_argument("--sentiment_tag", default="finbert", choices=list(_VALID_TAGS))
    parser.add_argument("--sentiment_dir", default=None)
    args = parser.parse_args()

    set_sentiment_config(args.sentiment_tag, args.sentiment_dir)

    train_stocks = GROUP_STOCKS[args.group]
    horizons     = sorted(args.horizons)
    results      = []
    t_total      = time.time()

    print(f"\n{'='*70}")
    print(f"  Modular Sentiment Evaluation -- All Models")
    print(f"  Sentiment: {args.sentiment_tag}")
    print(f"  Group    : G{args.group}  ({len(train_stocks)} training stocks)")
    print(f"  Models   : {args.models}")
    print(f"  Horizons : {horizons}")
    print(f"  Device   : {DEVICE}")
    print(f"{'='*70}\n")

    # =====================================================================
    # RECURRENT MODELS (LSTM / GRU / RNN / CNN)
    # =====================================================================
    rec_models = [m for m in args.models if m in ["LSTM", "GRU", "RNN", "CNN"]]
    if rec_models:
        rec_test = {}
        for s in EVAL_STOCKS:
            try: rec_test[s] = rec_load_test(s)
            except Exception as e: print(f"  [warn] {s} test: {e}")

        model_map = {
            "LSTM": lstm_model, "GRU": gru_model,
            "RNN": rnn_model, "CNN": cnn_model,
        }
        for mname in rec_models:
            print(f"\n{'='*55}  {mname}  [G{args.group}]")
            mod = model_map[mname]
            model = mod.train(train_stocks, args.group, args.skip_train, args.sentiment_tag)

            for stock in EVAL_STOCKS:
                if stock not in rec_test: continue
                xw, yw, nw = rec_test[stock]
                for H in horizons:
                    m = eval_recurrent(model, stock, H, xw, yw, nw)
                    fb_str = f" ->{m['actual_horizon']}" if m["fallback"] else ""
                    print_result(mname, stock, H, m, fb_str)
                    results.append(make_row(
                        args.group, mname, stock, H, "per_window+raw_sent",
                        {k: v for k, v in m.items() if k not in
                         ("actual_horizon", "fallback", "fallback_reason")},
                        actual_H=m["actual_horizon"],
                        fb=m["fallback"], reason=m["fallback_reason"],
                    ))

            del model
            if DEVICE.type == "cuda": torch.cuda.empty_cache()

    # =====================================================================
    # TRANSFORMER
    # =====================================================================
    if "Transformer" in args.models:
        print(f"\n{'='*55}  Transformer v2  [G{args.group}]")
        for H in horizons:
            model = transformer_model.train(train_stocks, args.group, H,
                                            args.skip_train, args.sentiment_tag)
            for stock in EVAL_STOCKS:
                m = eval_direct(model, stock, H, TRANS_PRICE_COLS, TRANS_CLOSE_IDX)
                print_result("Transformer", stock, H, m)
                results.append(make_row(args.group, "Transformer", stock, H,
                                        "MinMaxScaler+raw_sent_closeonly", m))
            del model
            if DEVICE.type == "cuda": torch.cuda.empty_cache()

    # =====================================================================
    # TIMESNET
    # =====================================================================
    if "TimesNet" in args.models:
        print(f"\n{'='*55}  TimesNet  [G{args.group}]")
        for H in horizons:
            model = timesnet_model.train(train_stocks, args.group, H,
                                         args.skip_train, args.sentiment_tag)
            for stock in EVAL_STOCKS:
                m = eval_direct(model, stock, H, TN_PRICE_COLS, TN_CLOSE_IDX,
                               channels_first=True)
                print_result("TimesNet", stock, H, m)
                results.append(make_row(args.group, "TimesNet", stock, H,
                                        "MinMaxScaler+raw_sent", m))
            del model
            if DEVICE.type == "cuda": torch.cuda.empty_cache()

    # =====================================================================
    # PATCHTST
    # =====================================================================
    if "PatchTST" in args.models:
        print(f"\n{'='*55}  PatchTST v3  [G{args.group}]")
        for H in horizons:
            model = patchtst_model.train(train_stocks, args.group, H,
                                         args.skip_train, args.sentiment_tag)
            for stock in EVAL_STOCKS:
                m = eval_direct(model, stock, H, PT_PRICE_COLS, PT_CLOSE_IDX)
                print_result("PatchTST", stock, H, m)
                results.append(make_row(args.group, "PatchTST", stock, H,
                                        "MinMaxScaler+PartialRevIN+xattn_sent", m))
            del model
            if DEVICE.type == "cuda": torch.cuda.empty_cache()

    # =====================================================================
    # TFT
    # =====================================================================
    if "TFT" in args.models:
        print(f"\n{'='*55}  TFT v3  [G{args.group}]")
        for H in horizons:
            model = tft_model.train(train_stocks, args.group, H,
                                    args.skip_train, args.sentiment_tag)
            for stock in EVAL_STOCKS:
                m = eval_direct(model, stock, H, PT_PRICE_COLS, PT_CLOSE_IDX)
                print_result("TFT", stock, H, m)
                results.append(make_row(args.group, "TFT", stock, H,
                                        "MinMaxScaler+PartialRevIN+gated_sent", m))
            del model
            if DEVICE.type == "cuda": torch.cuda.empty_cache()

    # =====================================================================
    # SAVE & SUMMARISE
    # =====================================================================
    df = pd.DataFrame(results)
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results_sentiment")
    os.makedirs(results_dir, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(results_dir, f"all_models_sentiment_{args.sentiment_tag}_g{args.group}_{ts}.csv")
    df.to_csv(out, index=False)

    elapsed = (time.time() - t_total) / 60
    print(f"\n{'='*70}")
    print(f"  Results : {out}")
    print(f"  Total   : {elapsed:.1f} min")

    valid = df.dropna(subset=["mae"])
    if not valid.empty:
        pivot = (valid.groupby(["model", "requested_horizon"])["mae"]
                 .mean().unstack("requested_horizon"))
        pivot.columns = [f"H={c}" for c in pivot.columns]
        print(f"\nMean MAE (normalised space) across {EVAL_STOCKS}:")
        print(pivot.to_string(float_format=lambda x: f"{x:.6f}"))

        pivot_p = os.path.join(results_dir, f"pivot_mae_all_{args.sentiment_tag}_g{args.group}_{ts}.csv")
        pivot.to_csv(pivot_p)

        valid_raw = valid.dropna(subset=["mae_raw"])
        if not valid_raw.empty:
            pivot_r = (valid_raw.groupby(["model", "requested_horizon"])["mae_raw"]
                       .mean().unstack("requested_horizon"))
            pivot_r.columns = [f"H={c}" for c in pivot_r.columns]
            print(f"\nMean MAE (raw $ Close) across {EVAL_STOCKS}:")
            print(pivot_r.to_string(float_format=lambda x: f"{x:.4f}"))

    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
