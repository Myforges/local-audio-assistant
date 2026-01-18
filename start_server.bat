@echo off
title Mono Server - Local AI Voice Assistant
echo =========================================
echo    Mono Server - Local AI Backend
echo =========================================
echo.

:: Check if venv exists
if not exist ".venv" (
    echo [Setup] Creating virtual environment...
    python -m venv .venv
)

:: Activate venv
call .venv\Scripts\activate.bat

:: Install/update dependencies
echo [Setup] Checking dependencies...
pip install -q -r requirements.txt

:: Start server
echo.
echo [Server] Starting Mono Server on http://0.0.0.0:9000
echo [Server] API Docs: http://localhost:9000/docs
echo.
echo Press Ctrl+C to stop the server.
echo.
python main.py

pause
