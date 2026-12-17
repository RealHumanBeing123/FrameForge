"""The AI models FrameForge uses. All of them are inside the program's data folder, so nothing is downloaded."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import device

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


def available_gpu():
    """True when graphics-card support (CUDA, DirectX 12, ...) is installed at all."""
    return any(p in device._available() for p in (device.CUDA, device.DML, device.MIGRAPHX, device.ROCM))


def session(file):
    p = DATA / file
    if not p.exists():
        extra = EXTRA_ZIP["rife"] if file == RIFE_FILE else next((EXTRA_ZIP[m.key] for m in ENLARGERS if m.file == file and m.key in EXTRA_ZIP), None)
        hint = f" It comes in the extra download {extra}: unzip that into the FrameForge folder (say yes to merging folders)." if extra else " Please unzip FrameForge again."
        raise FileNotFoundError(f"The AI file {file} is missing from {DATA}." + hint)
    key = (file, device.current())
    if key not in _cache:
        _cache[key] = device.make_session(p)
        # make_session may have switched to the processor: remember the session under the backend that is really in use
        _cache[(file, device.current())] = _cache[key]
    return _cache[key]


def enlarger_session(key):
    return session(BY_KEY[key].file)


def rife_session():
    return session(RIFE_FILE)


def run_enlarger(key, rgb01):
    """rgb01: float32 [3,H,W] in 0..1 -> float32 [3,4H,4W]. Raises device.GpuMemory when the graphics card is out of memory."""
    return device.guarded(lambda: enlarger_session(key).run(None, {"input": rgb01[None]})[0][0])


def run_rife(a_rgb01, b_rgb01, t):
    """Two float32 [3,H,W] pictures (H, W multiples of 64) and a time between them (0..1) -> float32 [3,H,W]."""
    feed = {"img0": a_rgb01[None], "img1": b_rgb01[None], "timestep": np.array([t], np.float32)}
    try:
        return device.guarded(lambda: rife_session().run(None, feed)[0][0])
    except device.GpuMemory:
        device.fall_back("The graphics card did not have enough memory for the frame-adding AI. That part was done on the processor.")
        return rife_session().run(None, feed)[0][0]


def calibrate():
    """Measures the speed of the AI on the backend in use (a few seconds) and remembers it for time estimates."""
    return device.calibrate(run_enlarger, run_rife, [m.key for m in present_enlargers()], rife_present())
