@echo off
title PatchLens - Zero-Shot Visual Anomaly Inspector
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python 3.11 virtual environment...
    py -3.11 -m venv .venv
)
echo Starting PatchLens server at http://localhost:8050
echo Opening browser in a moment...
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8050"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8050
pause
