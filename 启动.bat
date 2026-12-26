@echo off
setlocal
cd /d "%~dp0"

set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python not found. Install Python 3.11+ and create a venv:
        echo         python -m venv .venv
        pause
        exit /b 1
    )
    set "PY=python"
)

echo Using python: %PY%
echo Starting Mini KB at http://127.0.0.1:8010
echo Close this window to stop.
echo.

"%PY%" -m uvicorn app.main:app --reload --port 8010

pause
