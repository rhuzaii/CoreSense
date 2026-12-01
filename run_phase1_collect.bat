@echo off
REM Phase 1: collect labelled telemetry (~25 min). Close heavy apps first. Keep laptop plugged in.
cd /d %~dp0
call .venv\Scripts\activate.bat
python scripts\collect_dataset.py --minutes 25
pause
