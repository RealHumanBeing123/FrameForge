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
if errorlevel 1 goto failed
rem The AI engine is installed separately: if a graphics-card version is already there (install_gpu_*.bat) it must not be replaced.
.venv\Scripts\python.exe has_onnxruntime.py
if errorlevel 1 .venv\Scripts\python.exe -m pip install "onnxruntime>=1.17"
if errorlevel 1 goto failed
.venv\Scripts\python.exe run.py
exit /b 0

:failed
echo Installing failed. Check your internet connection and try again.
pause
exit /b 1
