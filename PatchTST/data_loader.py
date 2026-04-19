"""
DataLoader that mirrors FNSPID's exact normalization and windowing.

This replicates the behavior of:
  FNSPID/dataset_test/LSTM-for-Time-Series-Prediction/core/data_processor.py

Key behaviors preserved:
1. Per-window relative normalization: (price / first_price_in_window) - 1
2. Only specified columns are normalized (Close and Volume), others kept as-is
3. 85/15 chronological train/test split
4. Sliding window creation with x = window[:-1], y = window[-1, [0]]
5. Test data also returns y_base (first Close of each window) for de-normalization
"""

import numpy as np
import pandas as pd
import os
from config import (
    DATA_DIR, FEATURE_COLUMNS, COLUMNS_TO_NORMALISE,
    TRAIN_TEST_SPLIT, STOCK_FILE_MAP
)


class FNSPIDDataLoader:
    """
    Mirrors FNSPID's DataLoader exactly for fair comparison.
    """

    def __init__(self, stock_name, split=TRAIN_TEST_SPLIT,
                 cols=FEATURE_COLUMNS, cols_to_norm=COLUMNS_TO_NORMALISE,
                 pred_len=3):
        """
        Load and prepare stock data.

        Args:
            stock_name: Stock identifier (e.g., 'KO', 'AMD')
            split: Train/test split ratio (default 0.85)
            cols: Feature columns to use
            cols_to_norm: Column indices to normalize
            pred_len: Prediction length for multi-step
        """
        # Resolve file path
        filename = STOCK_FILE_MAP.get(stock_name, stock_name + '.csv')
        filepath = os.path.join(DATA_DIR, filename)

        # Load CSV
        df = pd.read_csv(filepath)

        # Standardize column names to title case
        df.columns = [c.strip().title() for c in df.columns]

        # Sort by date ascending (FNSPID data is chronological ascending)
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').reset_index(drop=True)

        # Handle column name variations
        # Map 'Adj Close' to 'Adj_Close' if present
        col_map = {}
        for c in df.columns:
            clean = c.replace(' ', '_')
            if clean != c:
                col_map[c] = clean
        if col_map:
            df = df.rename(columns=col_map)

        # Drop rows where any feature column is NaN (e.g. 9/11 market closure
        # on 2001-09-12 leaves KO and NKE with NaN Close/Volume).
        # A single NaN row poisons every sliding window that overlaps it.
        lower_cols = [c.lower() for c in df.columns]
        feature_cols_present = []
        for col in cols:
            # find the actual column name (case-insensitive)
            for dc in df.columns:
                if dc.lower() == col.lower():
                    feature_cols_present.append(dc)
                    break
        if feature_cols_present:
            before = len(df)
            df = df.dropna(subset=feature_cols_present).reset_index(drop=True)
            dropped = before - len(df)
            if dropped > 0:
                print(f"  [{stock_name}] dropped {dropped} NaN row(s) "
                      f"(e.g. market closure dates)")

        # Extract feature columns
        feature_data = []
        for col in cols:
            # Try exact match first, then case-insensitive
            if col in df.columns:
                feature_data.append(df[col].values)
            else:
                matched = [c for c in df.columns if c.lower() == col.lower()]
                if matched:
                    feature_data.append(df[matched[0]].values)
                else:
                    raise ValueError(f"Column '{col}' not found in {filepath}. "
                                     f"Available: {list(df.columns)}")

        data = np.column_stack(feature_data).astype(float)

        # Split chronologically (same as FNSPID)
        i_split = int(len(data) * split)
        self.data_train = data[:i_split]
        self.data_test = data[i_split:]
        self.cols_to_norm = cols_to_norm
        self.pred_len = pred_len
        self.len_train = len(self.data_train)
        self.len_test = len(self.data_test)
        self.stock_name = stock_name

    def normalise_selected_columns(self, window_data, columns_to_normalise,
                                    single_window=False):
        """
        EXACT replica of FNSPID's normalise_selected_columns.

        For each window, normalizes specified columns as:
            normalized = (value / first_value_in_window) - 1

        Non-specified columns are kept as-is.
        """
        normalised_data = []
        window_data = [window_data] if single_window else window_data

        for window in window_data:
            normalised_window = []
            for col_i in range(window.shape[1]):
                if col_i in columns_to_normalise:
                    w = window[0, col_i]
                    if w == 0:
                        w = 1
                    normalised_col = [((float(p) / float(w)) - 1)
                                      for p in window[:, col_i]]
                else:
                    normalised_col = window[:, col_i].tolist()
                normalised_window.append(normalised_col)
            normalised_window = np.array(normalised_window).T
            normalised_data.append(normalised_window)

        return np.array(normalised_data)

    def get_train_data(self, seq_len, normalise=True):
        """
        Create x, y training data windows.
        Mirrors FNSPID's get_train_data exactly.

        Returns:
            x: (num_samples, seq_len-1, num_features) - input sequences
            y: (num_samples, 1) - target values (Close at last step)
        """
        data_x = []
        data_y = []
        for i in range(self.len_train - seq_len):
            window = self.data_train[i:i + seq_len]
            if normalise:
                window = self.normalise_selected_columns(
                    window, self.cols_to_norm, single_window=True
                )[0]
            x = window[:-1]          # (seq_len-1, n_features)
            y = window[-1, [0]]      # (1,) - Close price
            data_x.append(x)
            data_y.append(y)

        return np.array(data_x), np.array(data_y)

    def get_test_data(self, seq_len, normalise=True):
        """
        Create x, y, y_base test data windows.
        Mirrors FNSPID's get_test_data exactly.

        Returns:
            x: (num_samples, seq_len-1, num_features) - input sequences
            y: (num_samples, 1) - normalized target values
            y_base: (num_samples, 1) - base values for de-normalization
        """
        data_windows = []
        for i in range(self.len_test - seq_len):
            data_windows.append(self.data_test[i:i + seq_len])

        data_windows = np.array(data_windows).astype(float)

        # Base = first Close price of each window (for de-normalization)
        y_base = data_windows[:, 0, [0]]

        if normalise:
            data_windows = self.normalise_selected_columns(
                data_windows, self.cols_to_norm, single_window=False
            )

        x = data_windows[:, :-1, :]    # (N, seq_len-1, n_features)
        y = data_windows[:, -1, [0]]    # (N, 1) - Close price normalized

        return x, y, y_base

    def generate_train_batch(self, seq_len, batch_size, normalise=True):
        """
        Generator that yields batches of training data.
        Mirrors FNSPID's generate_train_batch exactly.
        """
        i = 0
        while i < (self.len_train - seq_len):
            x_batch = []
            y_batch = []
            for b in range(batch_size):
                if i >= (self.len_train - seq_len):
                    yield np.array(x_batch), np.array(y_batch)
                    i = 0
                window = self.data_train[i:i + seq_len]
                if normalise:
                    window = self.normalise_selected_columns(
                        window, self.cols_to_norm, single_window=True
                    )[0]
                x = window[:-1]
                y = window[-1, [0]]
                x_batch.append(x)
                y_batch.append(y)
                i += 1
            yield np.array(x_batch), np.array(y_batch)
