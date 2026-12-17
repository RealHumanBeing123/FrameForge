@echo off
rem Graphics-card support for NVIDIA cards (GeForce GTX 10 series and newer, RTX, Quadro...) through CUDA 12. Download is about 1.2 GB.
rem Run install_and_run.bat once first. Safe to run again. To go back, run use_processor_only.bat.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please run install_and_run.bat first.
  pause
  exit /b 1
)
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo.
  echo Note: "nvidia-smi" was not found. This only works with an NVIDIA graphics card and its driver installed.
  echo Get the newest driver from nvidia.com/drivers, then run this again. Press any key to try anyway.
  pause >nul
)
echo Removing the processor-only AI engine and any other graphics-card version ...
.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
echo Installing NVIDIA support (about 1.2 GB, please wait) ...
.venv\Scripts\python.exe -m pip install "onnxruntime-gpu[cuda,cudnn]==1.23.2" nvidia-cublas-cu12 onnx onnxconverter-common
if errorlevel 1 (
  echo.
  echo Installing failed. Check your internet connection and free disk space ^(about 3 GB^), then run this again.
  echo If you want to go back to the processor-only version, run use_processor_only.bat.
  pause
  exit /b 1
)
echo.
echo Testing the graphics card ...
.venv\Scripts\python.exe -m frameforge --check-gpu --device nvidia
echo.
echo If it says "Chosen: ... NVIDIA ...", you are done: start FrameForge with run_frameforge.bat.
echo If it says the card did not work and you have a very new card (GeForce RTX 50 series) or a very new driver,
echo try install_gpu_nvidia_new.bat instead. Otherwise try install_gpu_amd.bat (works on NVIDIA cards too, a bit slower).
pause
