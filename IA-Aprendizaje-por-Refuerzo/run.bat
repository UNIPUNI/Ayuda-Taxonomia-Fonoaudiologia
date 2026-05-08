@echo off
setlocal

set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"

"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 exit /b %errorlevel%

"%PYTHON%" -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
