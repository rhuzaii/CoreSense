@echo off
REM ================================================================
REM  CoreSense one-click launcher (Windows)
REM   1st run : installs everything, trains models, opens the demo
REM   later   : opens the dashboard directly (press R to retrain)
REM ================================================================
setlocal
cd /d %~dp0
title CoreSense Demo Launcher
echo.
echo  ==========================================================
echo    CoreSense - AI-Driven Multicore CPU Telemetry ^& Scheduling
echo  ==========================================================
echo.

if not exist .venv\Scripts\python.exe (
  echo [1/3] First run - installing Python packages ^(5-10 min^)...
  call setup_windows.bat nopause || goto :err
)
call .venv\Scripts\activate.bat
echo [1/3] Environment ready.

if exist models\ppo_full.zip if exist models\autoencoder.pt if exist results\phase4_results.json goto :have_results

echo.
echo [2/3] No trained models/results found on this laptop.
echo     [1] Quick pipeline  (~8 min)  - for testing
echo     [2] Full pipeline   (~50 min) - best results for the final demo
echo     [3] Skip and open the dashboard anyway
echo   Plug in the charger and close heavy apps before choosing 1 or 2.
choice /c 123 /n /m "  Choose 1, 2 or 3: "
if errorlevel 3 goto :launch
if errorlevel 2 goto :full
goto :quick

:have_results
echo [2/3] Trained models found.
choice /c LR /t 6 /d L /n /m "  Press R to re-run the pipeline, or wait 6 s to launch the demo... "
if errorlevel 2 (
  choice /c 12 /n /m "  [1] Quick (~8 min)  [2] Full (~50 min): "
  if errorlevel 2 goto :full
  goto :quick
)
goto :launch

:quick
echo.
echo === Quick pipeline ===
python scripts\collect_dataset.py --minutes 5 --segment 15 || goto :err
python scripts\train_models.py --epochs 10 || goto :err
python scripts\run_baselines.py || goto :err
python scripts\train_rl.py --timesteps 60000 || goto :err
python scripts\make_report.py || goto :err
goto :launch

:full
echo.
echo === Full pipeline ===
python scripts\collect_dataset.py --minutes 25 || goto :err
python scripts\train_models.py --epochs 25 || goto :err
python scripts\run_baselines.py || goto :err
python scripts\train_rl.py --timesteps 200000 || goto :err
python scripts\make_report.py || goto :err
goto :launch

:launch
echo.
echo [3/3] Starting dashboard at http://127.0.0.1:8501
echo       Keep this window open during the demo. Press Ctrl+C here to stop.
start "" cmd /c "timeout /t 7 >nul & start http://127.0.0.1:8501"
streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
goto :eof

:err
echo.
echo [ERROR] A step failed - see the messages above.
echo         Copy the error text and ask for help (see PROJECT_CONTEXT.md, section 8).
pause
exit /b 1
