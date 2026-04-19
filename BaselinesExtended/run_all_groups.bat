@echo off
REM ============================================================
REM  FNSPID  —  Full G5/G25/G50 x All Horizons Training Run
REM  Run from:  D:\Study\FNSPID_v1\FNSPID\BaselinesExtended\
REM
REM  What this runs:
REM    1. LSTM/GRU/RNN/CNN  — G5  (PyTorch GPU)
REM    2. LSTM/GRU/RNN/CNN  — G25 (PyTorch GPU)
REM    3. LSTM/GRU/RNN/CNN  — G50 (PyTorch GPU)
REM    4. Transformer/TimesNet — G5/G25/G50 (PyTorch GPU)
REM    5. PatchTST/TFT      — G5/G25/G50 (PyTorch GPU, RevIN)
REM
REM  Outputs (in results/):
REM    gpu_baselines_g5_*.csv
REM    gpu_baselines_g25_*.csv
REM    gpu_baselines_g50_*.csv
REM    transformer_timesnet_g5_*.csv
REM    transformer_timesnet_g25_*.csv
REM    transformer_timesnet_g50_*.csv
REM    patchtst_tft_g5_*.csv
REM    patchtst_tft_g25_*.csv
REM    patchtst_tft_g50_*.csv
REM ============================================================

cd /d D:\Study\FNSPID_v1\FNSPID\BaselinesExtended

echo ============================================================
echo  STEP 1/9 : LSTM/GRU/RNN/CNN  --  Group 5
echo ============================================================
python run_baselines_gpu.py --group 5 --models LSTM GRU RNN CNN
if %ERRORLEVEL% NEQ 0 ( echo FAILED: baselines G5 && pause && exit /b 1 )

echo ============================================================
echo  STEP 2/9 : LSTM/GRU/RNN/CNN  --  Group 25
echo ============================================================
python run_baselines_gpu.py --group 25 --models LSTM GRU RNN CNN
if %ERRORLEVEL% NEQ 0 ( echo FAILED: baselines G25 && pause && exit /b 1 )

echo ============================================================
echo  STEP 3/9 : LSTM/GRU/RNN/CNN  --  Group 50
echo ============================================================
python run_baselines_gpu.py --group 50 --models LSTM GRU RNN CNN
if %ERRORLEVEL% NEQ 0 ( echo FAILED: baselines G50 && pause && exit /b 1 )

echo ============================================================
echo  STEP 4/9 : Transformer / TimesNet  --  Group 5
echo ============================================================
python run_transformer_timesnet.py --group 5
if %ERRORLEVEL% NEQ 0 ( echo FAILED: TF/TN G5 && pause && exit /b 1 )

echo ============================================================
echo  STEP 5/9 : Transformer / TimesNet  --  Group 25
echo ============================================================
python run_transformer_timesnet.py --group 25
if %ERRORLEVEL% NEQ 0 ( echo FAILED: TF/TN G25 && pause && exit /b 1 )

echo ============================================================
echo  STEP 6/9 : Transformer / TimesNet  --  Group 50
echo ============================================================
python run_transformer_timesnet.py --group 50
if %ERRORLEVEL% NEQ 0 ( echo FAILED: TF/TN G50 && pause && exit /b 1 )

echo ============================================================
echo  STEP 7/9 : PatchTST / TFT (RevIN)  --  Group 5
echo ============================================================
python run_patchtst_tft.py --group 5
if %ERRORLEVEL% NEQ 0 ( echo FAILED: PatchTST/TFT G5 && pause && exit /b 1 )

echo ============================================================
echo  STEP 8/9 : PatchTST / TFT (RevIN)  --  Group 25
echo ============================================================
python run_patchtst_tft.py --group 25
if %ERRORLEVEL% NEQ 0 ( echo FAILED: PatchTST/TFT G25 && pause && exit /b 1 )

echo ============================================================
echo  STEP 9/9 : PatchTST / TFT (RevIN)  --  Group 50
echo ============================================================
python run_patchtst_tft.py --group 50
if %ERRORLEVEL% NEQ 0 ( echo FAILED: PatchTST/TFT G50 && pause && exit /b 1 )

echo.
echo ============================================================
echo  ALL RUNS COMPLETE — results saved to results/
echo  Next: run make_group_comparison_excel.py to build the table
echo ============================================================
pause
