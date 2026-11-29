@echo off
rem Double-click this file to start the study app. It opens in your browser.
cd /d "%~dp0"
title ML Comparison Study

if not exist ".venv\Scripts\python.exe" (
  echo First start: setting everything up. This happens once and takes about 10 minutes.
  python -m venv .venv
  if errorlevel 1 (
    echo.
    echo Python was not found. Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during the install. Then double-click Start.bat again.
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo Installing the libraries failed. Check the internet connection and try again.
    pause
    exit /b 1
  )
)

".venv\Scripts\python.exe" app.py
pause
