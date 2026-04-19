# PatchTST vs FNSPID — fair-comparison harness

This folder is a from-scratch PatchTST implementation that mirrors the
FNSPID paper's evaluation protocol exactly so that the metrics it produces are
directly comparable to the LSTM/GRU/CNN/RNN numbers reported in
`nonsentiment_results.csv`.

## What is mirrored from FNSPID

| FNSPID choice | Mirrored here |
|---|---|
| Per-window relative normalisation `(p / first_p) - 1` | `data_loader.FNSPIDDataLoader.normalise_selected_columns` |
| Sliding window: `x = window[:-1]`, `y = window[-1, [0]]` | `get_train_data` / `get_test_data` |
| 85 / 15 chronological train / test split | `TRAIN_TEST_SPLIT = 0.85` |
| Features = `[Close, Volume]` (nonsentiment mode) | `FEATURE_COLUMNS` |
| Sequential 3-round training, one shared checkpoint per group | `trainer.train_group` |
| 20 epochs/stock × 3 rounds = 60 effective epochs | `EPOCHS`, `NUM_TRAINING_ROUNDS` |
| Stock groups 5 / 25 / 50 (BRK-B excluded — not in our data) | `NAMES_5`, `NAMES_25`, `NAMES_50` |
| Evaluated on `KO, AMD, TSM, GOOG, WMT` only | `PRED_NAMES` |
| 3-step horizon via single-step model + autoregressive rollout | `evaluator.predict_sequences_multiple_modified` |
| Metrics computed on **normalised** data via sklearn MAE / MSE / R² | `evaluator.evaluate_stock` |

What is **not** mirrored (intentionally):
* RevIN normalisation — would double-normalise on top of FNSPID's per-window scaling.
* Multi-step direct heads — FNSPID's protocol is single-step + feedback, so we use
  the same.

## Files

```
config.py            Hyperparameters, stock lists, paths.
data_loader.py       Exact replica of FNSPID's DataLoader behavior.
patchtst_model.py    Channel-independent PatchTST (PyTorch).
trainer.py           Sequential 3-round shared-checkpoint trainer.
evaluator.py         Autoregressive 3-step prediction + sklearn metrics.
run_experiment.py    Top-level entry point — runs all 3 groups end-to-end.
```

## How to run (Windows)

From `D:\Study\FNSPID_v1\FNSPID\PatchTST`:

```bat
:: First time only — install deps
pip install torch numpy pandas scikit-learn

:: All three groups (5 → 25 → 50)
python run_experiment.py

:: Just the 5-stock group
python run_experiment.py --groups 5

:: Re-evaluate without retraining
python run_experiment.py --skip-train
```

Outputs land in:
* `saved_models/patchtst_nonsentiment_{5|25|50}.pt` — trained checkpoints
* `results/patchtst_nonsentiment_{5|25|50}.json` — per-group results
* `results/patchtst_nonsentiment_summary.csv` — flat aggregate of all (group, stock) rows

## Comparing to FNSPID

The numbers in `results/patchtst_nonsentiment_summary.csv` are in the **same
normalised space** as FNSPID's `nonsentiment_results.csv` for the
LSTM/GRU/CNN/RNN family, so they can be compared directly:

```
group_size, stock, mae, mse, r2          ← PatchTST
              vs.
group_size, stock, mae, mse, r2          ← FNSPID's reported LSTM/GRU/CNN/RNN
```

Apples-to-apples on input features, normalisation, train/test split, training
budget, evaluation horizon, and metric space.

## Notes

* The FNSPID Transformer and "TimesNet" baselines use a different normalisation
  (MinMaxScaler / raw dollars), so their numbers are **not** directly comparable
  to either FNSPID's own LSTM family or to this PatchTST run.
* `BRK-B` is excluded from `NAMES_25` / `NAMES_50` because the underlying CSV
  isn't present in `Data/full_history/`.
* Sentiment-mode comparison is a planned follow-up — this round is nonsentiment
  only, matching the user's request.
