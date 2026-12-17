# Third-party software and models

FrameForge's own code is MIT-licensed (see LICENSE). The AI models are included in `frameforge/data/` (converted to ONNX so they run without PyTorch):

| File | What it is | Licence |
|---|---|---|
| `general-x4v3.onnx` | Real-ESRGAN `realesr-general-x4v3` (Xintao Wang et al.) | BSD-3-Clause |
| `anime-video-v3.onnx` | Real-ESRGAN `realesr-animevideov3` | BSD-3-Clause |
| `anime-6B.onnx` | Real-ESRGAN `RealESRGAN_x4plus_anime_6B` | BSD-3-Clause |
| `rife-v4.25.onnx` | RIFE v4.25 frame interpolation (hzwer, Practical-RIFE); ONNX export taken from the ComfyUI-RIFE-ONNX project | MIT |

The three Real-ESRGAN files were converted from the official `.pth` weights (github.com/xinntao/Real-ESRGAN, releases v0.2.5.0 and v0.2.2.4); each conversion was checked against the original PyTorch model (largest difference about 1e-6).

Libraries installed by `install_and_run.bat`: ONNX Runtime (MIT), PyAV (BSD; bundles FFmpeg libraries under LGPL/GPL terms, including libx264 which is GPL), OpenCV (Apache-2.0), Pillow (HPND), NumPy (BSD), PySide6 (LGPL-3.0).

If you build and share `FrameForge.exe`, the GPL parts of the bundled FFmpeg/x264 apply to what you hand out (you must offer their source code). Using it yourself has no such duty.

Graphics-card support (installed only by `install_gpu_*.bat`): ONNX Runtime GPU / DirectML (MIT); the NVIDIA CUDA, cuDNN and cuBLAS runtime libraries come from NVIDIA's own pip packages (`nvidia-*`) and are under NVIDIA's licence terms, not FrameForge's; `onnx` (Apache-2.0) and `onnxconverter-common` (MIT) are used to make the half-precision copy of a model on your computer.
