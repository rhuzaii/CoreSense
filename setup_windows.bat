@echo off
REM CoreSense setup for Windows (Intel i7 + NVIDIA GTX).  Usage: setup_windows.bat [nopause]
setlocal
cd /d %~dp0
set PY=
python --version >nul 2>&1 && set PY=python
if not defined PY (py -3 --version >nul 2>&1 && set PY=py -3)
if not defined PY (
  echo [ERROR] Python not found. Install Python 3.11 or 3.12 from python.org and tick "Add python.exe to PATH".
  if /i not "%~1"=="nopause" pause
  exit /b 1
)
%PY% --version
if not exist .venv\Scripts\python.exe %PY% -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing PyTorch with CUDA (GPU) support - this can take a few minutes...
pip install torch --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
  echo CUDA build failed - installing CPU-only PyTorch instead.
  pip install torch || goto :err
)
pip install -r requirements.txt || goto :err
python -m coresense.hwinfo
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
echo.
echo Setup complete.
if /i not "%~1"=="nopause" pause
exit /b 0
:err
echo [ERROR] Setup failed - see the messages above.
if /i not "%~1"=="nopause" pause
exit /b 1
