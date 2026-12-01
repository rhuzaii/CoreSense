@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
python scripts\train_models.py --epochs 25
pause
