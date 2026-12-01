@echo off
REM Full pipeline: collect (25 min) -> models -> baselines -> RL. Total ~45-60 min on an i7.
cd /d %~dp0
call .venv\Scripts\activate.bat
python scripts\collect_dataset.py --minutes 25 || goto :err
python scripts\train_models.py --epochs 25 || goto :err
python scripts\run_baselines.py || goto :err
python scripts\train_rl.py --timesteps 200000 || goto :err
python scripts\make_report.py || goto :err
echo ALL PHASES DONE. Start the demo with run_dashboard.bat
pause
exit /b 0
:err
echo A phase failed - see the error above.
pause
