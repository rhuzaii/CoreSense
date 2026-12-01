@echo off
REM CoreSense setup for Windows (Intel i7 + NVIDIA GTX)
cd /d %~dp0
python --version || (echo Install Python 3.10-3.12 from python.org and tick "Add to PATH" & pause & exit /b 1)
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM PyTorch with CUDA 12.1 (works on GTX 10/16 series with a recent NVIDIA driver)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m coresense.hwinfo
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
echo.
echo Setup complete.
pause
