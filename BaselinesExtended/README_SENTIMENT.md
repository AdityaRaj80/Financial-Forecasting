# FNSPID — FinBERT Sentiment Replication (apple-to-apple)

This directory extends the non-sentiment runners with **sentiment variants** of
all 8 models, using **FinBERT** in place of the authors' ChatGPT-3.5 sentiment.
Every other design choice — normalisation, splits, architectures, training
protocol, evaluation metric space — is bit-for-bit identical to the authors'.

## Apple-to-apple mapping

| Authors' pipeline                                | Our pipeline                                             |
| ------------------------------------------------ | -------------------------------------------------------- |
| Article summary (Sumy LSA, 3 sentences)          | Full article text (up to 512 tokens)                     |
| Sentiment model: **OpenAI GPT-3.5**              | Sentiment model: **ProsusAI FinBERT**                    |
| Score on 1–5 scale (integer)                     | Score as `composite = P(positive) − P(negative) ∈ [−1,1]` → mapped to 1–5 via `composite*2 + 3` |
| Daily mean                                       | Daily mean                                               |
| Exp-decay to 3 (neutral), rate = 0.05            | Exp-decay to 3 (neutral), rate = 0.05  (identical)       |
| Clamp to [1, 5]                                  | Clamp to [1, 5]                                          |
| Scale `(s − 0.9999) / 4`                         | Scale `(s − 0.9999) / 4`                                 |
| Reject stocks with < 333 rows                    | Reject stocks with < 333 rows                            |

## Per-model normalisation

| Model              | Normalisation                                   | Sentiment treated as                              |
| ------------------ | ----------------------------------------------- | ------------------------------------------------- |
| LSTM/GRU/RNN/CNN   | Per-window relative: `(x / x[0]) − 1`           | **Not normalised** — passed through as-is (already in [0, 1])  |
| Transformer        | `MinMaxScaler` fit on training data             | Scaled along with OHLCV to [0, 1]                 |
| TimesNet           | `MinMaxScaler` fit on training data             | Scaled along with [Volume, Open, Close]           |
| PatchTST / TFT     | `MinMaxScaler` + RevIN inside model             | Same as Transformer                               |

This mirrors the authors' own inconsistency (they also normalise sentiment
differently across models — see `FNSPID_Codebase_Deep_Analysis.md`).

## Feature sets

| Model          | Features (in order)                                               |
| -------------- | ----------------------------------------------------------------- |
| LSTM/GRU/RNN/CNN | `[Close, Volume, Scaled_sentiment]`                             |
| Transformer    | `[Volume, Open, High, Low, Close, Scaled_sentiment]`              |
| TimesNet       | `[Volume, Open, Close, Scaled_sentiment]`                         |
| PatchTST / TFT | `[Volume, Open, High, Low, Close, Scaled_sentiment]`              |

## Pipeline

```
 sentiment/finbert_scores/*_finbert_daily.csv       (already built)
                    +
 FNSPID_Financial_News_Dataset/.../data/*.csv      (authors' OHLCV)
                    ↓
 sentiment/build_finbert_integrated.py
                    ↓
 BaselinesExtended/data_finbert/*.csv              (new integrated CSVs)
                    ↓
   run_baselines_sentiment.py             → LSTM / GRU / RNN / CNN
   run_transformer_timesnet_sentiment.py  → Transformer / TimesNet
   run_patchtst_tft_sentiment.py          → PatchTST / TFT
                    ↓
 BaselinesExtended/results/*_sentiment_*.csv
```

## Quick start

```bat
cd D:\Study\FNSPID_v1\FNSPID\BaselinesExtended

:: One-shot — build data and run everything × 3 groups × 5 horizons × 8 models
run_all_sentiment.bat

:: Or step by step
python ..\sentiment\build_finbert_integrated.py
python run_baselines_sentiment.py            --group 5
python run_transformer_timesnet_sentiment.py --group 5
python run_patchtst_tft_sentiment.py         --group 5
```

## Output schema

`baselines_sentiment_g{G}_{ts}.csv` — one row per (model, stock, horizon):

| column              | meaning                                                        |
| ------------------- | -------------------------------------------------------------- |
| `group`             | 5 / 25 / 50 (training-stock group size)                        |
| `sentiment`         | always `"finbert"` in sentiment runs                           |
| `model`             | LSTM/GRU/RNN/CNN (or Transformer/TimesNet/PatchTST/TFT)        |
| `stock`             | one of KO/AMD/TSM/GOOG/WMT                                     |
| `requested_horizon` | 3 / 10 / 50 / 100 / 200                                        |
| `actual_horizon`    | falls back to smaller H if ≤ `2×H` test windows are available  |
| `mae`, `mse`, `r2`  | normalised-space (per-window or MinMax)                        |
| `mae_raw`, `r2_raw` | raw dollar space (Transformer / TimesNet / PatchTST / TFT)     |

## Comparing against non-sentiment

Pair each sentiment result with the corresponding non-sentiment CSV in the same
results/ directory (e.g. `corrected_baselines_g5_*.csv` vs.
`baselines_sentiment_g5_*.csv`) — the `stock`, `group`, `requested_horizon`,
and `model` columns are shared keys.

Use `make_patchtst_tft_comparison.py` (and siblings) to regenerate the Excel
comparison tables once the sentiment runs have finished.

## Checkpoint isolation

Sentiment checkpoints live in `saved_models/` alongside the non-sentiment ones,
distinguished by suffix:

```
…_sentiment_5_pt.pt                  ← LSTM/GRU/RNN/CNN sentiment
transformer_g5_sentiment_H{H}.pt     ← Transformer sentiment per horizon
timesnet_g5_sentiment_H{H}.pt        ← TimesNet sentiment per horizon
patchtst_v2_g5_sentiment_H{H}.pt     ← PatchTST sentiment per horizon
tft_v2_g5_sentiment_H{H}.pt          ← TFT sentiment per horizon
```

They never collide with the non-sentiment checkpoints, so you can re-run either
branch without clobbering the other.
