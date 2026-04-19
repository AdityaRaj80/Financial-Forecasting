# FNSPID Baselines — Extended Horizon Evaluation

Runs the original FNSPID models (LSTM, GRU, RNN, CNN) at prediction
horizons of 3, 10, 50, 100, and 200 trading days.
Everything except the horizon length is identical to the original paper.

## Confirmed Fallback Map (from data audit)

| Stock | H=3 | H=10 | H=50 | H=100 | H=200 |
|-------|-----|------|------|-------|-------|
| KO    | OK  | OK   | OK   | OK    | OK    |
| AMD   | OK  | OK   | OK   | OK    | → 100 |
| TSM   | OK  | OK   | OK   | OK    | OK    |
| GOOG  | OK  | OK   | OK   | → 50  | → 50  |
| WMT   | OK  | OK   | OK   | → 50  | → 50  |

Fallback triggers when test windows < 2 × horizon. The actual horizon used
and the reason are recorded in every result row.

## Usage

```bat
cd D:\Study\FNSPID_v1\FNSPID\BaselinesExtended

:: Install dependencies (first time only)
pip install tensorflow scikit-learn pandas numpy

:: Run all 4 models at all 5 horizons
python run_baselines_extended.py

:: Run specific models only
python run_baselines_extended.py --models LSTM GRU

:: Run specific horizons only
python run_baselines_extended.py --horizons 3 10 50

:: Skip training, evaluate existing checkpoints
python run_baselines_extended.py --skip-train
```

## Output Files

All outputs land in `results/`:

| File | Content |
|------|---------|
| `baselines_extended_YYYYMMDD_HHMM.csv` | Full results: one row per (model, stock, horizon) |
| `summary_pivot_YYYYMMDD_HHMM.csv` | Mean MAE across 5 stocks, pivoted by model × horizon |

### Full CSV columns

| Column | Description |
|--------|-------------|
| model | LSTM / GRU / RNN / CNN |
| stock | KO / AMD / TSM / GOOG / WMT |
| requested_horizon | Horizon you asked for (3/10/50/100/200) |
| actual_horizon | Horizon actually used (may differ if fallback triggered) |
| fallback | True if a fallback was applied |
| fallback_reason | Why fallback triggered (e.g. "only 134 test windows") |
| n_test_windows | Total test windows available for this stock |
| n_pairs_evaluated | Pairs used for MAE/MSE/R² (after min_length truncation) |
| mae | Mean Absolute Error (normalised space) |
| mse | Mean Squared Error (normalised space) |
| r2 | R² score |

## What is mirrored from FNSPID

| Design choice | Source |
|---|---|
| Per-window relative normalisation `(p/p0)-1` | `data_processor.normalise_selected_columns` |
| x = window[:-1], y = window[-1, 0] | `data_processor.get_train_data` |
| 85/15 chronological split | `nonsentiment_config.json` |
| 3 rounds × 20 epochs, shared checkpoint | `run.py` outer loop |
| Batch size 32, Adam, MSE loss | `nonsentiment_config.json` |
| `predict_sequences_multiple_modified` autoregressive rollout | `LSTM_modified_model.py` |
| MAE/MSE/R² on normalised arrays via sklearn | `run.py lines 66-69` |
| Data source: FNSPID integrated CSVs | `data/` subfolder |

## Model Architectures

All use `input_shape=(49, 2)` (49 timesteps, 2 features: Close + Volume).

**LSTM / GRU / RNN**: 4 stacked layers (100 units each), Dropout(0.2) after layers 1 and 4, Dense(1, linear).  
**CNN**: Conv1D(64)→Conv1D(64)→Conv1D(128)→GlobalAvgPool→Dense(64)→Dropout(0.2)→Dense(1).
