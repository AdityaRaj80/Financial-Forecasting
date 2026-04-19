# FNSPID Codebase: Complete Deep Analysis

## 1. High-Level Architecture

The FNSPID repo has three main components:

```
FNSPID_Financial_News_Dataset/
├── data_scraper/           # Raw data collection (Selenium + yfinance)
├── data_processor/         # 4-step pipeline: preprocess → summarize → GPT score → integrate
├── dataset_test/           # 6 model implementations + evaluation aggregation
│   ├── LSTM-for-Time-Series-Prediction/
│   ├── GRU-for-Time-Series-Prediction/
│   ├── CNN-for-Time-Series-Prediction/
│   ├── RNN-for-Time-Series-Prediction/
│   ├── Transformer-for-Time-Series-Prediction/
│   ├── TimesNet-for-Time-Series-Prediction/
│   ├── integrate_result.py      # Collects all model outputs
│   └── eval_output.py           # Merges sentiment vs nonsentiment
└── Download_dataset.py
```

---

## 2. Data Pipeline (data_processor/)

### Step 1: preprocess.py
- Standardizes dates from multiple formats (EDT, EST, ISO, etc.) to UTC
- Deduplicates and sorts chronologically

### Step 2: summarize.py
- Uses **Sumy LSA** algorithm to summarize full article text into **3 sentences**
- Weights sentences containing the stock symbol higher

### Step 3: score_by_gpt.py
- Calls **OpenAI GPT-3.5-turbo** to score each summary on a **1–5 scale**
  - 1 = Negative, 3 = Neutral, 5 = Positive
- Processes 4 articles per API call, retries on rate limits

### Step 4: price_news_integrate.py — THE CRITICAL FILE
This is where the dataset gets assembled for model consumption:

**A) Daily sentiment aggregation:**
```python
average_sentiment = news_df.groupby('Date')['Sentiment_gpt'].mean()
```

**B) Missing date fill — Exponential Decay toward neutral:**
```python
decayed_sentiment = 3 + (last_sentiment - 3) * exp(-0.05 * days_since_last_news)
```
- Decay rate = 0.05 (fixed, no tuning)
- On days with no news, sentiment decays toward 3.0 (neutral)
- This creates smooth, continuous sentiment even with sparse news coverage

**C) Sentiment clamping:** Values forced into [1, 5]

**D) Sentiment scaling for model input:**
```python
Scaled_sentiment = (Sentiment_gpt - 0.9999) / 4
# Maps [1, 5] → approximately [0, 1]
```

**E) Filtering:** Stocks with fewer than 333 data points are rejected

**Final output columns:** Date, Open, High, Low, Close, Adj_close, Volume, Sentiment_gpt, News_flag, Scaled_sentiment

---

## 3. Model Architectures

### 3.1 LSTM/GRU/CNN/RNN (Keras/TensorFlow)

All four share the **same code structure** (just different model files). Taking LSTM as the example:

**Architecture (from sentiment_config.json):**
```
LSTM(100, input=(49, 3), return_sequences=True)
→ Dropout(0.2)
→ LSTM(100, return_sequences=True)
→ LSTM(100, return_sequences=True)
→ LSTM(100, return_sequences=False)
→ Dropout(0.2)
→ Dense(1, activation='linear')
```

**Config parameters:**
- sequence_length: 50 (input window)
- prediction_length: 3
- train_test_split: 0.85
- batch_size: 32
- epochs: 20
- loss: MSE, optimizer: Adam

**Features:**
- Nonsentiment: [Close, Volume] — 2 features
- Sentiment: [Close, Volume, Scaled_sentiment] — 3 features

**Key detail:** `input_timesteps: 49` (not 50) because x = window[:-1] removes the last step; y = window[-1, [0]] is the target.

### 3.2 Transformer (PyTorch)

**Architecture:**
- d_input = 6 features: [Volume, Open, High, Low, Close, Scaled_sentiment]
- d_model = 32 (latent dimension)
- d_output = 18 (3 timesteps × 6 features)
- 8 attention heads, query/value dim = 8
- 4 encoder/decoder layers
- attention_size = 50, dropout = 0.1
- Optimizer: SGD (lr=0.001, momentum=0.9) — NOT Adam
- Epochs: 100 (general training) or 50 (particular training)

**Important difference:** The Transformer predicts ALL 6 features for 3 future steps, not just Close price.

### 3.3 TimesNet (PyTorch)

**Architecture:**
```
4 × Conv1d layers (input_channels → 64, kernel=3, padding=1)
→ Flatten
→ Linear(64 * 50, 3)  # outputs 3 Close prices
```

- Sentiment features: [Volume, Open, Close, Scaled_sentiment] — 4 inputs
- Nonsentiment features: [Volume, Open, Close] — 3 inputs
- Optimizer: Adam (lr=0.001)
- Epochs: 100 (general) or 50 (particular)

**Note:** This is NOT the actual TimesNet architecture from the literature. It's a simple 1D CNN relabeled as "TimesNet."

---

## 4. The Normalization — WHY the RMSE/MAE Values Are So Low

This is the most important section for understanding their metrics.

### 4.1 LSTM/GRU/CNN/RNN: Per-Window Relative Normalization

The normalization is defined in `core/data_processor.py`:

```python
def normalise_selected_columns(self, window_data, columns_to_normalise, single_window=False):
    for window in window_data:
        for col_i in range(window.shape[1]):
            if col_i in columns_to_normalise:
                w = window[0, col_i]       # first value in window
                if w == 0: w = 1
                normalised_col = [((float(p) / float(w)) - 1) for p in window[:, col_i]]
            else:
                normalised_col = window[:, col_i].tolist()  # keep as-is
```

**What this does:** For each 50-day window, every Close price is transformed as:
```
normalized = (price / first_price_in_window) - 1
```

**Example:** If a stock goes from $100 to $105 over the window:
- Raw value: 105
- Normalized value: (105/100) - 1 = 0.05

**The Scaled_sentiment column is NOT normalized** (column indices [0, 1] = Close, Volume are normalized, but Scaled_sentiment at index 2 is left as-is since it's already in [0, 1]).

### 4.2 Transformer & TimesNet: MinMaxScaler Normalization

```python
scaler = MinMaxScaler().fit(raw_train)    # fit on training data only
train_scaled = scaler.transform(raw_train)
test_scaled  = scaler.transform(raw_test)
```

This scales all features to approximately [0, 1] based on training set min/max.

### 4.3 Where MAE/MSE Is Calculated — THE KEY

**For LSTM/GRU/CNN/RNN (run.py lines 62-69):**
```python
# Truncate to same length
min_length = min(len(save_df['Predicted_Data']), len(save_df['True_Data']))
predicted_data = save_df['Predicted_Data'][:min_length]
true_data = save_df['True_Data'][:min_length]

# Calculate on NORMALIZED data
mae = mean_absolute_error(true_data, predicted_data)
mse = mean_squared_error(true_data, predicted_data)
r2 = r2_score(true_data, predicted_data)
```

**CRITICAL:** `True_Data` and `Predicted_Data` are the NORMALIZED values (the per-window relative changes). They are NOT the original dollar prices. The de-normalized values (`True_Data_origin`, `Predicted_Data_origin`) are saved to CSV but NEVER used for the eval metrics.

So when they report MAE = 0.02, that means 2% average error in terms of relative price change from window start, not $0.02 error.

**For Transformer (run.py eval_model):**
The Transformer is slightly different — it reports BOTH:
```python
# Scaled space [0,1]:
mse_scaled = mean_squared_error(T_flat, P_flat)
mae_scaled = mean_absolute_error(T_flat, P_flat)

# Raw space (inverse transformed):
raw_pred = scaler.inverse_transform(P_clipped)
raw_true = scaler.inverse_transform(T_flat)
mse_raw = mean_squared_error(raw_true, raw_pred)
mae_raw = mean_absolute_error(raw_true, raw_pred)
```

But the eval CSV saves the **raw** metrics: `eval_df = pd.DataFrame({'MAE': [mae_raw], 'MSE': [mse_raw], 'R2': [r2_raw]})`

**For TimesNet:**
```python
# Metrics on MinMaxScaler-normalized data
mse = mean_squared_error(y_test_flattened, y_pred_flattened)
mae = mean_absolute_error(y_test_flattened, y_pred_flattened)
```
These are in the MinMax-scaled [0, 1] space, not dollar values.

---

## 5. Evaluation Methodology

### 5.1 Train/Test Split
- **85% train / 15% test**, chronological (no shuffling)
- This is proper for time series — no future leakage from random shuffling

### 5.2 Training Strategy
The LSTM/GRU/CNN/RNN models run a peculiar 3-round training loop:
```python
for i in range(3):
    if_pred = False
    if i == 2:
        if_pred = True     # only predict on last round
    for name in names:
        main(configs, name, sentiment_type, if_pred, model_name, num_stocks)
```

This means each model is trained **3 times** on the same data before evaluation. The model is saved and reloaded between runs, so it effectively gets 60 epochs (3 × 20) of training. This is unusual and could lead to overfitting.

### 5.3 Stock Selection for Evaluation
Predictions are ONLY generated for 5 specific stocks: **KO, AMD, TSM, GOOG, WMT**

But models are trained on 5, 25, or 50 stocks (testing whether more training data helps).

### 5.4 Prediction Method (LSTM example)
```python
def predict_sequences_multiple_modified(self, data, window_size, prediction_len):
    # window_size = 50, prediction_len = 3
    for i in range(0, len(data), prediction_len):    # step by 3
        curr_frame = data[i]
        predicted = []
        for j in range(prediction_len):              # predict 3 steps
            predicted.append(model.predict(curr_frame))
            curr_frame = curr_frame[1:]              # shift window
            curr_frame = np.insert(curr_frame, [window_size - 2], predicted[-1])  # insert prediction
        prediction_seqs.append(predicted)
```

This is **autoregressive multi-step prediction**: predict one step, feed it back in, predict next step. Each prediction becomes input for the next. Only 3 steps ahead though, which keeps error accumulation minimal.

### 5.5 Result Aggregation
- `integrate_result.py` collects eval CSVs from all 6 model directories
- `eval_output.py` merges sentiment vs nonsentiment results into a final comparison table
- Final columns: Stock_symbol, If_sentiment, {Model}_MAE, {Model}_MSE, {Model}_R2 for all 6 models

---

## 6. Why the RMSE/MAE Numbers Are Low — Complete Explanation

### Factor 1: Normalization Space (~100x reduction)
The dominant factor. For LSTM/GRU/CNN/RNN, errors are computed on values like 0.05 instead of $5.00. A MAE of 0.02 in normalized space ≈ 2% MAPE on the original prices, which is actually quite reasonable but looks impressively small as a raw number.

### Factor 2: Short Prediction Horizon (3 steps)
Only predicting 3 days ahead means the model just needs to capture very short-term momentum. Stock prices are highly autocorrelated at this scale — tomorrow's price is usually very close to today's.

### Factor 3: Per-Window Normalization Creates Easy Targets
Each window is normalized independently to its first value. The model only needs to learn "how much does the price deviate from its starting point over 49 steps" — typically a very small number (±5-10% over ~50 trading days).

### Factor 4: Stock Selection Bias
- Only stocks with 333+ data points survive filtering (well-established, liquid stocks)
- Evaluation only on KO, AMD, TSM, GOOG, WMT — all major, relatively predictable large-caps
- No penny stocks, no volatile small-caps

### Factor 5: Triple Training (60 effective epochs for LSTM/GRU/CNN/RNN)
The 3-round training loop means models see the data 3× more than the config suggests.

### Factor 6: Exponential Decay Smoothing
The sentiment decay creates an artificially smooth feature that doesn't have sharp discontinuities, making it easier for models to fit.

---

## 7. Potential Issues and Gotchas

1. **Inconsistent metric spaces across models**: LSTM/GRU/CNN/RNN report metrics in per-window-normalized space; TimesNet reports in MinMaxScaler space; Transformer reports in raw dollar space. The `eval_output.py` merges them all into one table without correcting for this — **the metrics are NOT directly comparable across models**.

2. **TimesNet is mislabeled**: Their "TimesNet" is just a 4-layer 1D CNN. The real TimesNet (Wu et al., 2023) uses a fundamentally different architecture with periodic decomposition.

3. **No validation set**: Models are trained without a validation split for hyperparameter tuning. The LSTM uses ModelCheckpoint on `loss` (training loss), not validation loss.

4. **Transformer uses shuffle=False**: The training DataLoader doesn't shuffle batches, which could affect optimization.

5. **Model sharing across stocks**: For the Transformer, a single model is trained across all stocks and saved as one file (`_5_4layers.pt`). Individual stocks don't get individual models — this is actually a design choice for generalization.

6. **The `re_syn` function in integrate_result.py**: This function averages overlapping predictions from the TimesNet's 3-step outputs to get a single timeline. This is a post-processing step unique to TimesNet.

---

## 8. Data Flow Summary

```
Raw News (Nasdaq scraping)
    ↓
[preprocess.py] → UTC timestamps, dedup
    ↓
[summarize.py] → 3-sentence LSA summaries
    ↓
[score_by_gpt.py] → GPT-3.5 sentiment (1-5)
    ↓
[price_news_integrate.py]
    - Daily mean sentiment
    - Exponential decay fill (rate=0.05)
    - Scale: (sentiment - 0.9999) / 4 → [0, 1]
    - Filter: ≥333 data points
    ↓
Integrated CSV: Date, OHLCV, Sentiment_gpt, News_flag, Scaled_sentiment
    ↓
[Model DataLoader]
    - 85/15 chronological split
    - LSTM/GRU/CNN/RNN: per-window (price/first_price) - 1
    - Transformer/TimesNet: MinMaxScaler on training data
    - Sliding windows: 50 → 3 (or 50 → 1 for LSTM etc.)
    ↓
[Training]
    - LSTM/GRU/CNN/RNN: Keras, MSE loss, Adam, 20 epochs × 3 rounds
    - Transformer: PyTorch, MSE loss, SGD, 50-100 epochs
    - TimesNet: PyTorch, MSE loss, Adam, 50-100 epochs
    ↓
[Evaluation]
    - LSTM/GRU/CNN/RNN: MAE/MSE/R² on NORMALIZED predictions
    - Transformer: MAE/MSE/R² on inverse-transformed RAW predictions
    - TimesNet: MAE/MSE/R² on MinMaxScaler-normalized predictions
    ↓
[integrate_result.py] → Collects per-model evals
    ↓
[eval_output.py] → Final comparison: sentiment vs nonsentiment × 6 models × 5 stocks
```
