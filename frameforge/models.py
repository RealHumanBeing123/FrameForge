"""The AI models FrameForge uses. All of them are inside the program's data folder, so nothing is downloaded."""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Enlarger:
    key: str
    label: str
    file: str
    about: str
    licence: str


ENLARGERS = [
    Enlarger("general", "Photos and video - balanced", "general-x4v3.onnx",
             "Everyday photos, screenshots, old video. Good detail, fairly quick.", "Real-ESRGAN (realesr-general-x4v3), BSD-3-Clause"),
    Enlarger("anime-fast", "Cartoons, anime and drawings - fast", "anime-video-v3.onnx",
             "Flat colours and clean lines. About twice as fast as the balanced one, also good for cartoon video.", "Real-ESRGAN (realesr-animevideov3), BSD-3-Clause"),
    Enlarger("anime-best", "Cartoons, anime and drawings - best", "anime-6B.onnx",
             "Highest quality for drawings and illustrations. Slower (about 5 times).", "Real-ESRGAN (RealESRGAN_x4plus_anime_6B), BSD-3-Clause"),
]
BY_KEY = {m.key: m for m in ENLARGERS}
EXTRA_ZIP = {"anime-best": "FrameForge_extra_cartoon_best.zip", "rife": "FrameForge_extra_smoother.zip"}
RIFE_FILE = "rife-v4.25.onnx"
RIFE_LICENCE = "RIFE v4.25 (hzwer / Practical-RIFE), MIT; ONNX export from ComfyUI-RIFE-ONNX"
NATIVE_SCALE = 4

def present_enlargers():
    """The enlargers whose file is really in the data folder (the two big ones come in optional extra zips)."""
    return [m for m in ENLARGERS if (DATA / m.file).exists()]


def rife_present():
    return (DATA / RIFE_FILE).exists()


_cache = {}
_prefs = {"gpu": False}


def available_gpu():
    return "DmlExecutionProvider" in ort.get_available_providers()


def set_use_gpu(on):
    """Experimental. Uses the graphics card through DirectML when the 'onnxruntime-directml' package is installed."""
    on = bool(on) and available_gpu()
    if on != _prefs["gpu"]:
        _prefs["gpu"] = on
        _cache.clear()
    return on


def _make(path):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if _prefs["gpu"]:
        try:
            return ort.InferenceSession(str(path), so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        except Exception:
            _prefs["gpu"] = False
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def session(file):
    p = DATA / file
    if not p.exists():
        extra = EXTRA_ZIP["rife"] if file == RIFE_FILE else next((EXTRA_ZIP[m.key] for m in ENLARGERS if m.file == file and m.key in EXTRA_ZIP), None)
        hint = f" It comes in the extra download {extra}: unzip that into the FrameForge folder (say yes to merging folders)." if extra else " Please unzip FrameForge again."
        raise FileNotFoundError(f"The AI file {file} is missing from {DATA}." + hint)
    key = (file, _prefs["gpu"])
    if key not in _cache:
        _cache[key] = _make(p)
    return _cache[key]


def enlarger_session(key):
    return session(BY_KEY[key].file)


def rife_session():
    return session(RIFE_FILE)


def run_enlarger(key, rgb01):
    """rgb01: float32 [3,H,W] in 0..1 -> float32 [3,4H,4W]. The tile size should stay the same between calls."""
    s = enlarger_session(key)
    return s.run(None, {"input": rgb01[None]})[0][0]


def run_rife(a_rgb01, b_rgb01, t):
    """Two float32 [3,H,W] pictures (H, W multiples of 64) and a time between them (0..1) -> float32 [3,H,W]."""
    s = rife_session()
    return s.run(None, {"img0": a_rgb01[None], "img1": b_rgb01[None], "timestep": np.array([t], np.float32)})[0][0]
