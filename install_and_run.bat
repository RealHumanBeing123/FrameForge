@echo off
rem First-time setup: makes a private Python environment, installs what FrameForge needs, then starts it.
rem Works even if you only have a very new Python: a private Python 3.12 is downloaded when needed.
setlocal
cd /d "%~dp0"
call make_env.bat
if errorlevel 1 (
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo Installing failed. Check your internet connection and try again.
  pause
  exit /b 1
)
.venv\Scripts\python.exe run.py
