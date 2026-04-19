"""
Step 3 Configuration
====================
Centralised hyperparameters for all 8 models.

3-Phase Experimental Design (conference-grade fair comparison):
  Phase 1 — Global Pre-Training  : ALL 8 models on ~350 stocks, MSE loss
  Phase 2 — Local Fine-Tuning    : ALL 8 models on 5/25/50 groups, MSE loss
  Phase 3 — Sharpe Optimisation  : PatchTST & TFT only, Multi-Task Sharpe loss
                                    + Regime Kill Switch

This structure allows the paper to say:
  "Even when all baselines received the same 350-stock global dataset,
   our optimised PatchTST/TFT system achieved superior Sharpe ratios
   and lower maximum drawdown."

Ablation variants for PatchTST:
  PatchTST-Local  : trained only on 5/25/50 stocks, MSE
  PatchTST-Global : pre-trained on 350 stocks, fine-tuned MSE
  PatchTST-System : pre-trained on 350 stocks, fine-tuned Sharpe loss + Kill Switch
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
# 350 stocks with merged OHLCV + FinBERT sentiment
DATA_DIR = r"D:\Study\FNSPID_v1\Data\350_merged"

STEP3_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_SAVE_DIR = os.path.join(STEP3_DIR, "saved_models")
RESULTS_DIR    = os.path.join(STEP3_DIR, "results")

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,    exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Data / Feature config
# ─────────────────────────────────────────────────────────────────────────────
# Columns expected in every per-stock CSV (flexible fallbacks handled in loader)
OHLCV_COLS      = ["Open", "High", "Low", "Close", "Volume"]
SENTIMENT_COLS  = ["scaled_sentiment"]          # FinBERT composite → [0,1]

# Feature sets used by each model family
# Baselines: exactly matches FNSPID (Close + Volume only)
BASELINE_FEATURES   = ["Close", "Volume"]
BASELINE_NORM_IDX   = [0, 1]                   # both columns normalised per-window

# Transformer/TimesNet: [Volume, Open, High, Low, Close] – exact FNSPID order
TRANSFORMER_FEATURES  = ["Volume", "Open", "High", "Low", "Close"]
TRANSFORMER_CLOSE_IDX = 4

TIMESNET_FEATURES  = ["Volume", "Open", "Close"]
TIMESNET_CLOSE_IDX = 2

# PatchTST & TFT: full OHLCV + sentiment (richer signal)
ADVANCED_FEATURES   = ["Open", "High", "Low", "Close", "Volume", "scaled_sentiment"]
ADVANCED_CLOSE_IDX  = 3                        # Close is index 3 in ADVANCED_FEATURES

# ─────────────────────────────────────────────────────────────────────────────
# Train / Eval stock lists
# ─────────────────────────────────────────────────────────────────────────────
PRED_STOCKS = ["KO", "AMD", "TSM", "GOOG", "WMT"]   # evaluation stocks (same as FNSPID)

# Fine-tuning group stocks (same as FNSPID's 5/25/50 groups for local fine-tuning)
NAMES_5 = ["KO", "AMD", "TSM", "GOOG", "WMT"]

NAMES_25 = [
    "AAPL", "ABBV", "AMZN", "BABA", "C", "COST", "CVX", "DIS", "GE",
    "INTC", "MSFT", "nvda", "pypl", "QQQ", "SBUX", "T", "TSLA", "WFC",
    "KO", "AMD", "TSM", "GOOG", "WMT",
]

NAMES_50 = [
    "aal", "AAPL", "ABBV", "AMD", "amgn", "AMZN", "BABA",
    "bhp", "bidu", "biib", "C", "cat", "cmcsa", "cmg",
    "cop", "COST", "crm", "CVX", "dal", "DIS", "ebay", "GE",
    "gild", "gld", "GOOG", "gsk", "INTC", "KO", "mrk", "MSFT",
    "mu", "nke", "nvda", "orcl", "pep", "pypl", "qcom", "QQQ",
    "SBUX", "T", "tgt", "tm", "TSLA", "TSM", "uso", "v", "WFC",
    "WMT", "xlf",
]

# Map group size to list (for convenience)
GROUP_STOCKS = {5: NAMES_5, 25: NAMES_25, 50: NAMES_50}
FINE_TUNE_GROUPS = [5, 25, 50]     # local fine-tuning group sizes

# All 350 pre-training stocks (from kaggle script)
ALL_350_TICKERS = [
    # IT
    "acn","adbe","adi","adp","akam","amat","anss","aph","cdw","csco","cts","fis","fisv","glw",
    "hpe","hpq","ibm","intu","jnpr","klac","lrcx","ma","mchp","msi","net","ntap","nxpi",
    "payx","ptc","rop","snps","stx","swks","tel","ter","txn","vrsn","wdc","zbra",
    # Health Care
    "a","abt","algn","bax","bdx","bsx","ci","cnc","crl","cvs","dgx","dhr","dxcm","elv","ew","hca",
    "holx","hsic","hum","idxx","ilmn","iqv","isrg","jnj","lh","lly","mck","mco","mdt","mtd",
    "pfe","rmd","ste","syk","tmo","uhs","unh","vrtx","wat","zts",
    # Financials
    "afl","aig","aon","axp","bac","bk","blk","bro","bx","cb","cfg","cinf","cma","cme","cof",
    "dfs","fds","fitb","gl","gs","hig","ice","jpm","key","mktx","mmc","ms","mtb",
    "ntrs","pgr","pnc","pru","rf","schw","spgi","stt","tfc","trv","usb","wtw","zion",
    # Consumer Discretionary
    "aap","aptv","azo","bbwi","bby","bwa","ccl","dpz","dri","etsy","expe","f","gm",
    "gpc","has","hd","hlt","len","low","mcd","mgm","nclh","nvr","orly",
    "phm","pool","rcl","rl","rost","tjx","ulta","vfc","whr","yum",
    # Consumer Staples
    "adm","bg","cag","chd","cl","clx","cpb","el","gis","hsy","k","kmb","kr","lw","mdlz",
    "mkc","mo","mnst","pg","pm","sjm","stz","tap","tsn","wba",
    # Industrials
    "alk","ame","aos","ba","chrw","cmi","csx","ctas","de","dov","efx","emr","etn",
    "fast","fdx","flt","gd","hon","it","jbht","jci","lmt",
    "luv","mas","mmm","nsc","odfl","otis","pcar","ph","pnr","rtx","sna","swk","tt",
    "ual","unp","ups","uri","wab","wm",
    # Energy
    "apa","bkr","ctra","dvn","eog","eqt","hal","hes","kmi","mro","oke",
    "oxy","psx","pxd","slb","vlo","wmb","xom",
    # Utilities
    "aee","aep","ato","awk","cms","cnp","d","dte","duk","ed","eix","etr","evrg","exc","fe",
    "nee","ni","ppl","sre","wec","xel",
    # Real Estate
    "are","avb","bxp","cbre","cci","dhi","dlr","eqix","eqr","ess","exr","frt","invh",
    "irm","kim","maa","o","pld","psa","reg","sbac","spg","udr","vtr","well",
    # Materials
    "alb","apd","bll","ce","cf","ctva","dd","dow","ecl","emn","fcx","fmc","iff","lin","lyb",
    "mlm","nem","nue","pkg","ppg","shw","stld","vmc","wlk",
    # Communication Services
    "chtr","ea","ipg","lyv","nflx","omc","ttwo","viav","vz",
    # FNSPID original 50 stocks (included for continuity)
    "aal","AAPL","ABBV","AMD","amgn","AMZN","BABA","bhp","bidu","biib","C","cat",
    "cmcsa","cmg","cop","COST","crm","CVX","dal","DIS","ebay","GE","gild","gld",
    "GOOG","gsk","INTC","KO","mrk","MSFT","mu","nke","nvda","orcl","pep","pypl",
    "qcom","QQQ","SBUX","T","tgt","tm","TSLA","TSM","uso","v","WFC","WMT","xlf",
]

# ─────────────────────────────────────────────────────────────────────────────
# Common training config
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_TEST_SPLIT = 0.85        # FNSPID standard
SEQUENCE_LENGTH  = 50          # FNSPID standard look-back window
HORIZONS         = [3, 10, 50, 100, 200]   # all prediction horizons

# ─────────────────────────────────────────────────────────────────────────────
# Baseline model config (FNSPID-exact)
# ─────────────────────────────────────────────────────────────────────────────
BASELINE_EPOCHS      = 20
BASELINE_BATCH_SIZE  = 32
BASELINE_NUM_ROUNDS  = 3       # sequential 3-round training loop

# ─────────────────────────────────────────────────────────────────────────────
# Transformer (FNSPID-exact TST)
# ─────────────────────────────────────────────────────────────────────────────
TRANSFORMER_D_MODEL   = 32
TRANSFORMER_Q         = 8
TRANSFORMER_V         = 8
TRANSFORMER_H         = 8      # attention heads
TRANSFORMER_N         = 4      # encoder/decoder layers
TRANSFORMER_ATTN_SIZE = 50
TRANSFORMER_DROPOUT   = 0.1
TRANSFORMER_EPOCHS    = 100
TRANSFORMER_BATCH_SIZE= 64
TRANSFORMER_LR        = 0.001
TRANSFORMER_MOMENTUM  = 0.9    # SGD momentum

# ─────────────────────────────────────────────────────────────────────────────
# TimesNet (FNSPID-exact 4-layer 1D CNN)
# ─────────────────────────────────────────────────────────────────────────────
TIMESNET_NUM_LAYERS   = 4
TIMESNET_EPOCHS       = 50
TIMESNET_BATCH_SIZE   = 64
TIMESNET_LR           = 0.001

# ─────────────────────────────────────────────────────────────────────────────
# PatchTST — STRONG config (to beat all baselines)
# ─────────────────────────────────────────────────────────────────────────────
PATCHTST_SEQ_LEN    = 252      # 1 trading year lookback (vs FNSPID's 50)
PATCHTST_PATCH_LEN  = 16       # longer patches capture weekly/bi-weekly patterns
PATCHTST_STRIDE     = 8        # overlapping patches = richer context
PATCHTST_D_MODEL    = 128      # 4× wider than FNSPID PatchTST (was 32)
PATCHTST_N_HEADS    = 8        # 2× more heads (was 4)
PATCHTST_D_FF       = 512      # 4× wider FFN (was 128)
PATCHTST_N_LAYERS   = 6        # 2× deeper (was 3)
PATCHTST_DROPOUT    = 0.1
PATCHTST_N_FEATURES = len(ADVANCED_FEATURES)  # OHLCV + sentiment = 6
PATCHTST_EPOCHS     = 30
PATCHTST_BATCH_SIZE = 64
PATCHTST_LR         = 1e-4
PATCHTST_WEIGHT_DECAY = 1e-4
PATCHTST_WARMUP_STEPS = 500
PATCHTST_NUM_ROUNDS  = 3       # still use 3-round sequential training for fair comparison

# ─────────────────────────────────────────────────────────────────────────────
# TFT — STRONG config (to beat all baselines)
# ─────────────────────────────────────────────────────────────────────────────
TFT_SEQ_LEN        = 252       # 1 trading year lookback
TFT_D_MODEL        = 128       # hidden size for all GRN/VSN layers
TFT_N_HEADS        = 4         # multi-head attention heads
TFT_DROPOUT        = 0.1
TFT_N_LSTM_LAYERS  = 2         # stacked LSTM encoder/decoder
TFT_N_FEATURES     = len(ADVANCED_FEATURES)   # 6: OHLCV + sentiment
TFT_N_STATIC       = 0         # no static covariates (could add sector embedding later)
TFT_QUANTILES      = [0.1, 0.5, 0.9]          # quantile outputs (median = point forecast)
TFT_EPOCHS         = 30
TFT_BATCH_SIZE     = 64
TFT_LR             = 1e-4
TFT_WEIGHT_DECAY   = 1e-4
TFT_NUM_ROUNDS     = 3

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: Global pre-training hyperparameters
# All 8 models, all ~350 stocks, MSE loss
# ─────────────────────────────────────────────────────────────────────────────
GLOBAL_PRETRAIN_ROUNDS = 3      # sequential training rounds on 350 stocks
GLOBAL_PRETRAIN_EPOCHS = 20     # epochs per stock per round

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: Local fine-tuning hyperparameters
# All 8 models, 5/25/50 stock groups, MSE loss
# ─────────────────────────────────────────────────────────────────────────────
LOCAL_FINETUNE_ROUNDS = 3       # fine-tuning rounds per group
LOCAL_FINETUNE_EPOCHS = 20      # epochs per stock per round (same as FNSPID)
LOCAL_FINETUNE_LR_SCALE = 0.1   # scale down LR during fine-tuning (avoid forgetting)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3: Sharpe Optimisation (PatchTST & TFT only)
# Custom Multi-Task Sharpe Loss + Regime Kill Switch
# ─────────────────────────────────────────────────────────────────────────────

# Risk-free rate (annualised, scaled to daily)
RISK_FREE_RATE_ANNUAL = 0.05
RISK_FREE_RATE_DAILY  = RISK_FREE_RATE_ANNUAL / 252

# Multi-task loss weights (α, β, γ are learnable — these are initialisations)
SHARPE_ALPHA_INIT = 1.0     # weight on Sharpe loss
SHARPE_BETA_INIT  = 0.5     # weight on return prediction loss
SHARPE_GAMMA_INIT = 0.5     # weight on volatility prediction loss

# MSE regularisation within Sharpe loss (λ in L_Sharpe = -Sharpe + λ·MSE)
SHARPE_LAMBDA = 0.1

# Kill Switch parameters
KILL_SWITCH_ZSCORE_WINDOW  = 30    # rolling window for Z-score computation (days)
KILL_SWITCH_ZSCORE_THRESHOLD = 2.0 # trigger if predicted_vol Z-score > this
KILL_SWITCH_PENALTY         = 5.0  # loss penalty added when kill switch fires

# Sharpe fine-tuning training config
SHARPE_EPOCHS     = 20
SHARPE_BATCH_SIZE = 64
SHARPE_LR         = 5e-5   # very low LR (fine-tuning, not training from scratch)
SHARPE_WEIGHT_DECAY = 1e-4
SHARPE_NUM_ROUNDS   = 3
SHARPE_WARMUP_STEPS = 200

# Monte Carlo Dropout (for uncertainty — used inside Kill Switch)
MC_DROPOUT_SAMPLES = 30     # number of forward passes for uncertainty estimation
MC_DROPOUT_RATE    = 0.1    # dropout rate during MC inference

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
MIN_WINDOWS_MULT = 2   # need at least 2×horizon windows to evaluate that horizon

# Model variant suffixes for checkpoint naming
VARIANT_MSE    = "MSE"
VARIANT_SHARPE = "Sharpe"
