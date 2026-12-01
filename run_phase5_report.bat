@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
python scripts\make_report.py
pause
