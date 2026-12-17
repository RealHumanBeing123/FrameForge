@echo off
rem Graphics-card support for NVIDIA through CUDA 13: for the newest cards (GeForce RTX 50 series) and recent drivers (version 580 or newer). Needs a card from the RTX 20 / GTX 16 series or newer. About 1 GB.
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
echo Installing NVIDIA support, CUDA 13 (about 1 GB, please wait) ...
.venv\Scripts\python.exe -m pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0" nvidia-cublas onnx onnxconverter-common
if errorlevel 1 (
  echo.
  echo Installing failed. Check your internet connection and free disk space, then run this again.
  pause
  exit /b 1
)
echo.
echo Testing the graphics card ...
.venv\Scripts\python.exe -m frameforge --check-gpu --device nvidia
echo.
echo If it says "Chosen: ... NVIDIA ...", you are done: start FrameForge with run_frameforge.bat.
echo If not, update your NVIDIA driver to the newest version, or try install_gpu_nvidia.bat or install_gpu_amd.bat.
pause
