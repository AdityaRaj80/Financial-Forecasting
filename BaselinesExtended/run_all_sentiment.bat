@echo off
REM ─────────────────────────────────────────────────────────────────────────────
REM FNSPID — Full FinBERT-sentiment evaluation grid
REM
REM Runs the entire "apple-to-apple replication with FinBERT instead of GPT-3.5"
REM pipeline: integrated-CSV build → 8 models × 3 groups × 5 horizons.
REM
REM Execution order matters:
REM   1. build_finbert_integrated.py        → data_finbert/*.csv
REM   2. run_baselines_sentiment.py         → LSTM/GRU/RNN/CNN
REM   3. run_transformer_timesnet_sentiment → Transformer, TimesNet
REM   4. run_patchtst_tft_sentiment         → PatchTST, TFT (ours)
REM ─────────────────────────────────────────────────────────────────────────────

setlocal
cd /d "%~dp0"

echo.
echo ============================================================
echo  [1/4]  Building FinBERT-integrated CSVs
echo ============================================================
python ..\sentiment\build_finbert_integrated.py
if errorlevel 1 (
    echo [fatal] FinBERT integration failed. Aborting.
    exit /b 1
)

FOR %%G IN (5 25 50) DO (
    echo.
    echo ============================================================
    echo  [2/4]  LSTM / GRU / RNN / CNN   ^|  Group-%%G   ^|  FinBERT
    echo ============================================================
    python run_baselines_sentiment.py --group %%G

    echo.
    echo ============================================================
    echo  [3/4]  Transformer / TimesNet   ^|  Group-%%G   ^|  FinBERT
    echo ============================================================
    python run_transformer_timesnet_sentiment.py --group %%G

    echo.
    echo ============================================================
    echo  [4/4]  PatchTST / TFT           ^|  Group-%%G   ^|  FinBERT
    echo ============================================================
    python run_patchtst_tft_sentiment.py --group %%G
)

echo.
echo ============================================================
echo  All sentiment runs complete.  Results under BaselinesExtended\results\
echo ============================================================
endlocal
