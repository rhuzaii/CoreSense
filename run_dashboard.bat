@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
streamlit run dashboard.py --server.address 127.0.0.1
