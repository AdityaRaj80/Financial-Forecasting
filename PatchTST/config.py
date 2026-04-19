"""
Configuration for PatchTST experiments mirroring FNSPID methodology.

All hyperparameters and stock lists are defined here.
The experiment structure mirrors the original FNSPID paper exactly:
- Same 5/25/50 stock groups (BRK-B excluded due to data unavailability)
- Same 5 evaluation stocks: KO, AMD, TSM, GOOG, WMT
- Same 85/15 chronological train/test split
- Same per-window relative normalization
- Same 3-step autoregressive prediction
- Same MAE/MSE/R² metrics on normalized data
"""

import os

# ============================================================
# Data Configuration
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Data", "full_history")

# Feature columns (nonsentiment mode, mirroring FNSPID)
FEATURE_COLUMNS = ["Close", "Volume"]
TARGET_COLUMN = "Close"  # index 0 in FEATURE_COLUMNS
COLUMNS_TO_NORMALISE = [0, 1]  # both Close and Volume

# Train/test split (same as FNSPID)
TRAIN_TEST_SPLIT = 0.85

# Sequence parameters (same as FNSPID)
SEQUENCE_LENGTH = 50       # input window size
PREDICTION_LENGTH = 3      # number of autoregressive prediction steps

# ============================================================
# Stock Lists (mirroring FNSPID exactly, BRK-B excluded)
# ============================================================

# File name mapping: original FNSPID name -> actual filename in our data
# (handles case differences between FNSPID naming and our file system)
STOCK_FILE_MAP = {
    'aal': 'AAL.csv', 'AAPL': 'AAPL.csv', 'ABBV': 'ABBV.csv',
    'AMD': 'AMD.csv', 'amgn': 'AMGN.csv', 'AMZN': 'AMZN.csv',
    'BABA': 'BABA.csv', 'bhp': 'BHP.csv', 'bidu': 'BIDU.csv',
    'biib': 'BIIB.csv', 'C': 'C.csv', 'cat': 'CAT.csv',
    'cmcsa': 'CMCSA.csv', 'cmg': 'CMG.csv', 'cop': 'COP.csv',
    'COST': 'COST.csv', 'crm': 'CRM.csv', 'CVX': 'CVX.csv',
    'dal': 'DAL.csv', 'DIS': 'DIS.csv', 'ebay': 'EBAY.csv',
    'GE': 'GE.csv', 'gild': 'GILD.csv', 'gld': 'GLD.csv',
    'GOOG': 'GOOG.csv', 'gsk': 'GSK.csv', 'INTC': 'INTC.csv',
    'KO': 'KO.csv', 'mrk': 'MRK.csv', 'MSFT': 'MSFT.csv',
    'mu': 'MU.csv', 'nke': 'NKE.csv', 'nvda': 'nvda.csv',
    'orcl': 'ORCL.csv', 'pep': 'PEP.csv', 'pypl': 'pypl.csv',
    'qcom': 'QCOM.csv', 'QQQ': 'QQQ.csv', 'SBUX': 'SBUX.csv',
    'T': 'T.csv', 'tgt': 'TGT.csv', 'tm': 'TM.csv',
    'TSLA': 'TSLA.csv', 'TSM': 'TSM.csv', 'uso': 'USO.csv',
    'v': 'V.csv', 'WFC': 'WFC.csv', 'WMT': 'WMT.csv', 'xlf': 'XLF.csv',
}

# 5-stock group (same as FNSPID)
NAMES_5 = ['KO', 'AMD', 'TSM', 'GOOG', 'WMT']

# 25-stock group (same as FNSPID, minus BRK-B)
NAMES_25 = [
    'AAPL', 'ABBV', 'AMZN', 'BABA', 'C', 'COST', 'CVX', 'DIS', 'GE',
    'INTC', 'MSFT', 'nvda', 'pypl', 'QQQ', 'SBUX', 'T', 'TSLA', 'WFC',
    'KO', 'AMD', 'TSM', 'GOOG', 'WMT'
]

# 50-stock group (same as FNSPID, minus BRK-B)
NAMES_50 = [
    'aal', 'AAPL', 'ABBV', 'AMD', 'amgn', 'AMZN', 'BABA',
    'bhp', 'bidu', 'biib', 'C', 'cat', 'cmcsa', 'cmg',
    'cop', 'COST', 'crm', 'CVX', 'dal', 'DIS', 'ebay', 'GE',
    'gild', 'gld', 'GOOG', 'gsk', 'INTC', 'KO', 'mrk', 'MSFT',
    'mu', 'nke', 'nvda', 'orcl', 'pep', 'pypl', 'qcom', 'QQQ',
    'SBUX', 'T', 'tgt', 'tm', 'TSLA', 'TSM', 'uso', 'v', 'WFC',
    'WMT', 'xlf'
]

ALL_STOCK_GROUPS = [NAMES_5, NAMES_25, NAMES_50]

# Stocks on which we actually evaluate (same as FNSPID)
PRED_NAMES = ['KO', 'AMD', 'TSM', 'GOOG', 'WMT']

# ============================================================
# PatchTST Model Hyperparameters
# ============================================================

# Patching
PATCH_LEN = 5              # length of each patch
STRIDE = 5                 # stride between patches (non-overlapping)

# Transformer
D_MODEL = 32               # model dimension (matching FNSPID Transformer's d_model)
N_HEADS = 4                # number of attention heads
D_FF = 128                 # feed-forward dimension
N_LAYERS = 3               # number of transformer encoder layers
DROPOUT = 0.1              # dropout rate

# Input/output
N_FEATURES = len(FEATURE_COLUMNS)  # 2 for nonsentiment
OUTPUT_DIM = 1             # predict only Close price

# ============================================================
# Training Hyperparameters
# ============================================================
EPOCHS = 20                # epochs per stock per round (same as FNSPID LSTM)
BATCH_SIZE = 32            # same as FNSPID
LEARNING_RATE = 1e-3       # Adam optimizer
WEIGHT_DECAY = 1e-5        # L2 regularization
NUM_TRAINING_ROUNDS = 3    # same 3-round training as FNSPID

# ============================================================
# Output Configuration
# ============================================================
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODEL_SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")
