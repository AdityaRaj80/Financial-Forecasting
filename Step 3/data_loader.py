"""
Step 3 Data Loader
==================
Handles 350 stocks with FinBERT sentiment scores.

Supports two loading modes:
  1. Baseline mode  — FNSPID-exact per-window relative normalisation
                      (Close/Volume only, mirrors original paper)
  2. Advanced mode  — MinMaxScaler + full OHLCV + sentiment
                      (used by PatchTST and TFT)

Expected CSV columns (flexible, with fallback matching):
    Date, Open, High, Low, Close, Volume, scaled_sentiment [, ...]
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import (
    DATA_DIR, TRAIN_TEST_SPLIT, SEQUENCE_LENGTH,
    BASELINE_FEATURES, BASELINE_NORM_IDX,
    ADVANCED_FEATURES, ADVANCED_CLOSE_IDX,
    TRANSFORMER_FEATURES, TRANSFORMER_CLOSE_IDX,
    TIMESNET_FEATURES, TIMESNET_CLOSE_IDX,
    PATCHTST_SEQ_LEN, TFT_SEQ_LEN,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _find_csv(stock: str) -> str:
    """
    Locate the CSV for a given ticker inside DATA_DIR.
    Tries exact match, then case-insensitive glob.
    """
    # Direct match
    for name in [stock, stock.upper(), stock.lower()]:
        p = os.path.join(DATA_DIR, f"{name}.csv")
        if os.path.exists(p):
            return p
    # Glob fallback
    pattern = os.path.join(DATA_DIR, f"{stock.lower()}*.csv")
    matches = glob.glob(pattern)
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"No CSV found for '{stock}' in {DATA_DIR}. "
        f"Expected file like '{stock.lower()}.csv'"
    )


def _load_raw(stock: str) -> pd.DataFrame:
    """Load CSV, parse Date, sort ascending, normalise column names."""
    path = _find_csv(stock)
    df = pd.read_csv(path, low_memory=False)

    # Normalise column names: strip, title-case, replace spaces with underscores
    df.columns = [c.strip().title().replace(" ", "_") for c in df.columns]

    # Handle common column aliases (avoid duplicates)
    for old, new in {
        "Adj_Close": "Close", "Adj_close": "Close",
        "Scaled_Sentiment": "scaled_sentiment", "Avg_Scaled": "scaled_sentiment",
        "Avg_Composite": "composite_score", "Composite_Score": "composite_score",
    }.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
        elif old in df.columns and new in df.columns:
            df = df.drop(columns=[old])

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce")
        df = df.sort_values("Date").reset_index(drop=True)

    return df


def _extract_cols(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Extract columns from df with case-insensitive matching. Fills missing sentiment with 0."""
    result = []
    for col in cols:
        # Exact match first
        if col in df.columns:
            result.append(df[col].values)
            continue
        # Case-insensitive
        match = [c for c in df.columns if c.lower() == col.lower()]
        if match:
            result.append(df[match[0]].values)
            continue
        # Sentiment not present → fill with neutral (0.5 for scaled)
        if "sentiment" in col.lower():
            fill = 0.5 if "scaled" in col.lower() else 0.0
            print(f"  [WARNING] Column '{col}' not found — filling with {fill}")
            result.append(np.full(len(df), fill, dtype=float))
        else:
            raise ValueError(
                f"Column '{col}' not found in dataframe. "
                f"Available columns: {list(df.columns)}"
            )
    data = np.column_stack(result).astype(float)
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Baseline DataLoader  (FNSPID-exact, per-window relative normalisation)
# ─────────────────────────────────────────────────────────────────────────────

class BaselineDataLoader:
    """
    Mirrors FNSPID's core/data_processor.py exactly.
    Used for LSTM, GRU, RNN, CNN.

    Features : Close, Volume (BASELINE_FEATURES)
    Normalisation: per-window relative  (value/first_value - 1)
    """

    def __init__(self, stock: str, split: float = TRAIN_TEST_SPLIT,
                 seq_len: int = SEQUENCE_LENGTH):
        df = _load_raw(stock)
        data = _extract_cols(df, BASELINE_FEATURES)

        # Drop NaN rows
        mask = ~np.any(np.isnan(data), axis=1)
        data = data[mask]

        i_split = int(len(data) * split)
        self.data_train = data[:i_split]
        self.data_test  = data[i_split:]
        self.seq_len    = seq_len
        self.stock      = stock
        self.n_features = len(BASELINE_FEATURES)
        self.cols_to_norm = BASELINE_NORM_IDX

    def _normalise_windows(self, window_data, single_window=False):
        normalised_data = []
        windows = [window_data] if single_window else window_data
        for window in windows:
            norm_window = []
            for col_i in range(window.shape[1]):
                if col_i in self.cols_to_norm:
                    w = window[0, col_i] or 1.0
                    norm_col = [(float(p) / float(w)) - 1 for p in window[:, col_i]]
                else:
                    norm_col = window[:, col_i].tolist()
                norm_window.append(norm_col)
            normalised_data.append(np.array(norm_window).T)
        return np.array(normalised_data)

    def get_train_data(self):
        data_x, data_y = [], []
        n = len(self.data_train)
        for i in range(n - self.seq_len):
            window = self._normalise_windows(
                self.data_train[i:i + self.seq_len], single_window=True
            )[0]
            data_x.append(window[:-1])
            data_y.append(window[-1, [0]])
        return np.array(data_x, dtype=np.float32), np.array(data_y, dtype=np.float32)

    def get_test_data(self):
        windows = np.array([
            self.data_test[i:i + self.seq_len]
            for i in range(len(self.data_test) - self.seq_len)
        ], dtype=float)
        y_base = windows[:, 0, [0]]   # first Close of each window (for de-norm)
        windows_norm = self._normalise_windows(windows, single_window=False)
        x = windows_norm[:, :-1, :]
        y = windows_norm[:, -1,  [0]]
        return (
            x.astype(np.float32),
            y.astype(np.float32),
            y_base.astype(np.float32),
        )

    def generate_train_batch(self, batch_size=32):
        """Generator — mirrors FNSPID's generate_train_batch."""
        i = 0
        n = len(self.data_train)
        while i < (n - self.seq_len):
            x_batch, y_batch = [], []
            for _ in range(batch_size):
                if i >= (n - self.seq_len):
                    yield np.array(x_batch, dtype=np.float32), np.array(y_batch, dtype=np.float32)
                    i = 0
                window = self._normalise_windows(
                    self.data_train[i:i + self.seq_len], single_window=True
                )[0]
                x_batch.append(window[:-1])
                y_batch.append(window[-1, [0]])
                i += 1
            yield np.array(x_batch, dtype=np.float32), np.array(y_batch, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# MinMax DataLoader  (for Transformer & TimesNet — exact FNSPID variant)
# ─────────────────────────────────────────────────────────────────────────────

class MinMaxDataLoader:
    """
    MinMaxScaler-based loader used by Transformer and TimesNet (FNSPID exact).
    Supports stride parameter: Transformer uses stride=H, TimesNet uses stride=1.
    """

    def __init__(self, stock: str, feature_cols: list[str],
                 close_idx: int, split: float = TRAIN_TEST_SPLIT,
                 seq_len: int = SEQUENCE_LENGTH):
        df = _load_raw(stock)
        data = _extract_cols(df, feature_cols)
        mask = ~np.any(np.isnan(data), axis=1)
        data = data[mask]

        i_split = int(len(data) * split)
        raw_train = data[:i_split]
        raw_test  = data[i_split:]

        self.scaler = MinMaxScaler()
        self.train  = self.scaler.fit_transform(raw_train).astype(np.float32)
        self.test   = self.scaler.transform(raw_test).astype(np.float32)
        self.seq_len    = seq_len
        self.close_idx  = close_idx
        self.n_features = len(feature_cols)
        self.stock      = stock

    def get_sequences(self, data: np.ndarray, horizon: int,
                      stride: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if stride is None:
            stride = horizon
        X, y = [], []
        for i in range(0, len(data) - self.seq_len - horizon + 1, stride):
            X.append(data[i : i + self.seq_len])
            future = data[i + self.seq_len : i + self.seq_len + horizon]
            y.append(future[:, self.close_idx])
        return (
            np.array(X, dtype=np.float32),
            np.array(y, dtype=np.float32),
        )

    def get_train_sequences(self, horizon: int, stride: int | None = None):
        return self.get_sequences(self.train, horizon, stride)

    def get_test_sequences(self, horizon: int, stride: int | None = None):
        return self.get_sequences(self.test, horizon, stride)

    def inverse_close(self, y_norm: np.ndarray) -> np.ndarray:
        """Inverse-transform normalised Close values back to dollars."""
        dummy = np.zeros((y_norm.size, self.n_features), dtype=np.float32)
        dummy[:, self.close_idx] = y_norm.ravel()
        inv = self.scaler.inverse_transform(dummy)
        return inv[:, self.close_idx].reshape(y_norm.shape)


# ─────────────────────────────────────────────────────────────────────────────
# Advanced DataLoader  (PatchTST & TFT — full OHLCV + sentiment)
# ─────────────────────────────────────────────────────────────────────────────

class AdvancedDataLoader:
    """
    Full-featured loader for PatchTST and TFT.

    - Features : Open, High, Low, Close, Volume, scaled_sentiment (6 total)
    - Normalisation: MinMaxScaler fit on train, applied to test
    - Lookback : 252 trading days (1 year)
    - Returns  : (X, y) where y is Close-only, shape (N, H)
    - Also returns y_dollar for dollar-space metrics

    Also provides rolling-window train generator for multi-stock sequential training.
    """

    def __init__(self, stock: str, seq_len: int,
                 split: float = TRAIN_TEST_SPLIT,
                 feature_cols: list[str] | None = None,
                 close_idx: int = ADVANCED_CLOSE_IDX):
        self.seq_len   = seq_len
        self.close_idx = close_idx
        self.stock     = stock
        if feature_cols is None:
            feature_cols = ADVANCED_FEATURES
        self.feature_cols = feature_cols

        df = _load_raw(stock)
        data = _extract_cols(df, feature_cols)
        mask = ~np.any(np.isnan(data), axis=1)
        data = data[mask]

        if len(data) < seq_len + 10:
            raise ValueError(
                f"[{stock}] Too few rows ({len(data)}) for seq_len={seq_len}"
            )

        i_split = int(len(data) * split)
        raw_train = data[:i_split]
        raw_test  = data[i_split:]

        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.train  = self.scaler.fit_transform(raw_train).astype(np.float32)
        self.test   = self.scaler.transform(raw_test).astype(np.float32)

        self.n_features = len(feature_cols)
        self.n_train    = len(self.train)
        self.n_test     = len(self.test)

    # ── Sequence builders ────────────────────────────────────────────────────

    def _make_sequences(self, data: np.ndarray,
                        horizon: int, stride: int = 1
                        ) -> tuple[np.ndarray, np.ndarray]:
        """Sliding window (stride=1 by default — maximum data usage)."""
        X, y = [], []
        for i in range(0, len(data) - self.seq_len - horizon + 1, stride):
            X.append(data[i : i + self.seq_len])
            y.append(data[i + self.seq_len : i + self.seq_len + horizon, self.close_idx])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def get_train_sequences(self, horizon: int, stride: int = 1):
        return self._make_sequences(self.train, horizon, stride)

    def get_test_sequences(self, horizon: int, stride: int = 1):
        return self._make_sequences(self.test, horizon, stride)

    def inverse_close(self, y_norm: np.ndarray) -> np.ndarray:
        dummy = np.zeros((y_norm.size, self.n_features), dtype=np.float32)
        dummy[:, self.close_idx] = y_norm.ravel()
        inv = self.scaler.inverse_transform(dummy)
        return inv[:, self.close_idx].reshape(y_norm.shape)

    # ── Multi-stock pooled loader (used for pre-training) ────────────────────

    @staticmethod
    def pool_stocks(tickers: list[str], seq_len: int,
                    horizon: int, split: float = TRAIN_TEST_SPLIT
                    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Load, normalise, and concatenate (X, y) from multiple stocks.
        Each stock is normalised independently (no data leakage across tickers).
        """
        all_X, all_y = [], []
        for ticker in tickers:
            try:
                loader = AdvancedDataLoader(ticker, seq_len, split)
                X, y = loader.get_train_sequences(horizon)
                if len(X) > 0:
                    all_X.append(X)
                    all_y.append(y)
            except Exception as e:
                print(f"  [SKIP] {ticker}: {e}")
        if not all_X:
            raise RuntimeError("No usable stocks found for pooled loading.")
        return np.concatenate(all_X), np.concatenate(all_y)
