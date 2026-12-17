@echo off
rem Graphics-card support for AMD (Radeon), Intel (Arc / Iris) and, as a fallback, NVIDIA cards through DirectX 12 (DirectML). Small download.
rem Run install_and_run.bat once first. Safe to run again. To go back, run use_processor_only.bat.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please run install_and_run.bat first.
  pause
  exit /b 1
)
echo Removing the processor-only AI engine and any other graphics-card version ...
.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
echo Installing DirectX 12 graphics-card support ...
.venv\Scripts\python.exe -m pip install onnxruntime-directml onnx onnxconverter-common
if errorlevel 1 (
  echo.
  echo Installing failed. Check your internet connection and run this again.
  pause
  exit /b 1
)
echo.
echo Testing the graphics card ...
.venv\Scripts\python.exe -m frameforge --check-gpu --device amd
echo.
echo If it says "Chosen: ... DirectX 12 ...", you are done: start FrameForge with run_frameforge.bat.
echo Tip: update your graphics driver (amd.com/support or intel.com) if the test fails.
pause
