@echo off
rem Goes back to the processor-only AI engine (removes any graphics-card support).
rem Run install_and_run.bat once first. Safe to run again. To go back, run use_processor_only.bat.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please run install_and_run.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
.venv\Scripts\python.exe -m pip install onnxruntime
echo.
echo Done. FrameForge will use the processor.
pause
