@echo off
rem Starts FrameForge from source. Run install_and_run.bat the first time.
if not exist .venv\Scripts\python.exe (
  echo Please run install_and_run.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe run.py
