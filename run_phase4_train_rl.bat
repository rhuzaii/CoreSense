@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
python scripts\train_rl.py --timesteps 200000
pause
