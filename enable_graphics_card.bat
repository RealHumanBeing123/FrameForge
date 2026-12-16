@echo off
rem OPTIONAL and experimental: lets FrameForge use your graphics card (any make, through DirectX 12) so it can be much faster.
rem Run install_and_run.bat once first. If anything goes wrong, run install_and_run.bat again to go back.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please run install_and_run.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
.venv\Scripts\python.exe -m pip install onnxruntime-directml
echo.
echo Done. Start FrameForge, and tick "Use the graphics card (experimental)" on the Video tab.
pause
