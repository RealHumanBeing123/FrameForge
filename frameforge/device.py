"""Where the AI runs: an NVIDIA graphics card (CUDA), an AMD / Intel / other card (DirectX 12 through DirectML,
or MIGraphX / ROCm on Linux), or the processor.

The program never just trusts that a graphics card works. For every candidate it
  1. really starts a small AI model on it (the provider can silently fall back to the processor),
  2. measures how long it takes and compares it with the processor,
  3. for half precision (fp16, much faster on modern cards): converts the model, runs both versions and only
     uses fp16 when the pictures come out the same.
The outcome is remembered in device.json (in the FrameForge folder) so this happens once.
If the card later runs out of memory the tiles get smaller; if it keeps failing the work continues on the processor.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import paths

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
DML = "DmlExecutionProvider"
MIGRAPHX = "MIGraphXExecutionProvider"
ROCM = "ROCMExecutionProvider"

KINDS = ["auto", "nvidia", "amd", "cpu"]
KIND_LABELS = {
    "auto": "Automatic (the fastest one that works)",
    "nvidia": "NVIDIA graphics card (CUDA)",
    "amd": "AMD / Intel graphics card (DirectX 12)",
    "cpu": "Processor only (slow)",
}
CANDIDATES = {
    "auto": [CUDA, MIGRAPHX, ROCM, DML],
    "nvidia": [CUDA],
    "amd": [MIGRAPHX, ROCM, DML],
    "cpu": [],
}
PROVIDER_WORDS = {CUDA: "NVIDIA CUDA", DML: "DirectX 12", MIGRAPHX: "AMD MIGraphX", ROCM: "AMD ROCm", CPU: "processor"}
PROBE_FILE = "anime-video-v3.onnx"          # small, same kind of network as the real ones: used to compare cards
RIFE_FILE = "rife-v4.25.onnx"
MIN_GAIN = 1.25                              # in "automatic" a card must be at least this much faster than the processor
MIN_TILE = 128


class BackendError(Exception):
    pass


class GpuMemory(Exception):
    """The graphics card ran out of memory."""


@dataclass(frozen=True)
class Backend:
    provider: str = CPU
    device_id: int = 0
    fp16: bool = False
    label: str = "the processor"

    @property
    def is_gpu(self):
        return self.provider != CPU

    def describe(self):
        if not self.is_gpu:
            return "the processor"
        return f"{self.label} ({PROVIDER_WORDS.get(self.provider, self.provider)}{', fast half-precision mode' if self.fp16 else ''})"


CPU_BACKEND = Backend()

_lock = threading.RLock()
_state = {"want": "auto", "backend": None, "factor": 1.0, "notes": [], "reason": ""}


def reset():
    """For tests: forget everything chosen so far."""
    with _lock:
        _state.update(want="auto", backend=None, factor=1.0, notes=[], reason="")


# ------------------------------------------------------------------------------------ what is installed
def _available():
    return list(ort.get_available_providers())


def installed_flavours():
    """Names of the ONNX Runtime packages that are installed (there should be exactly one)."""
    try:
        from importlib import metadata
        names = set()
        for d in metadata.distributions():
            n = (d.metadata["Name"] or "").lower().replace("_", "-")
            if n.startswith("onnxruntime"):
                names.add(n)
        return sorted(names)
    except Exception:
        return []


def _run_text(cmd, timeout=12):
    try:
        flags = 0x08000000 if sys.platform.startswith("win") else 0        # no console window flashing up
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=flags)
        return r.stdout if r.returncode == 0 else ""
    except Exception:
        return ""


def parse_nvidia_smi(text):
    """'NVIDIA GeForce RTX 3060, 12288 MiB, 551.23' lines -> [(name, memory_mb, driver)]."""
    out = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0]:
            m = re.search(r"(\d+)", parts[1])
            out.append((parts[0], int(m.group(1)) if m else 0, parts[2]))
    return out


def nvidia_cards():
    return parse_nvidia_smi(_run_text(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]))


def parse_video_controllers(text):
    names = []
    for line in (text or "").splitlines():
        s = line.strip()
        if s and s.lower() != "name":
            names.append(s)
    return names


def display_adapters():
    """Names of every graphics adapter Windows knows about (empty elsewhere)."""
    if not sys.platform.startswith("win"):
        return []
    t = _run_text(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"])
    if not t:
        t = _run_text(["wmic", "path", "win32_VideoController", "get", "name"])
    return parse_video_controllers(t)


def diagnose():
    """Plain-language lines about what is installed and what is missing."""
    avail = _available()
    lines = [f"ONNX Runtime {ort.__version__}; it can use: {', '.join(PROVIDER_WORDS.get(p, p) for p in avail)}."]
    fl = installed_flavours()
    if len(fl) > 1:
        lines.append(f"PROBLEM: several ONNX Runtime packages are installed together ({', '.join(fl)}). They get in each other's way. "
                     "Run install_gpu_nvidia.bat or install_gpu_amd.bat again: it removes the extra ones.")
    cards = nvidia_cards()
    for n, mb, drv in cards:
        lines.append(f"NVIDIA card found: {n}, {mb // 1024} GB memory, driver {drv}.")
    adapters = display_adapters()
    if adapters:
        lines.append("Graphics adapters in this computer: " + "; ".join(adapters) + ".")
    if cards and CUDA not in avail:
        lines.append("Your NVIDIA card is not being used yet. Run install_gpu_nvidia.bat (it installs the CUDA parts, about 1.2 GB).")
    if not cards and adapters and DML not in avail and CUDA not in avail and any(re.search(r"amd|radeon|intel|arc|nvidia|geforce", a, re.I) for a in adapters):
        lines.append("A graphics card was found but is not being used yet. Run install_gpu_amd.bat (works for AMD, Intel and NVIDIA through DirectX 12).")
    if not any(p in avail for p in (CUDA, DML, MIGRAPHX, ROCM)):
        lines.append("No graphics-card support is installed, so everything runs on the processor.")
    return lines


# ------------------------------------------------------------------------------------ starting sessions
_cuda_ready = []


def _nvidia_dll_dirs():
    found = []
    for base in sys.path:
        try:
            nv = Path(base) / "nvidia"
            if nv.is_dir():
                for d in sorted(nv.glob("*/bin")) + sorted(nv.glob("*/lib")):
                    found.append(str(d))
        except Exception:
            pass
    return found


def _prepare_cuda():
    if _cuda_ready:
        return
    _cuda_ready.append(True)
    try:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass
    if sys.platform.startswith("win"):
        for d in _nvidia_dll_dirs():
            try:
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            except Exception:
                pass


def _option_variants(provider, device_id):
    if provider == CUDA:
        return [{"device_id": device_id, "cudnn_conv_algo_search": "HEURISTIC", "prefer_nhwc": "1"}, {"device_id": device_id}]
    if provider == DML:
        return [{"device_id": device_id, "performance_preference": "high_performance"}, {"device_id": device_id}]
    return [{"device_id": device_id}]


def build_session(path, provider=CPU, device_id=0):
    """An ONNX Runtime session that really runs on `provider`, or BackendError."""
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if provider == CPU:
        return ort.InferenceSession(str(path), so, providers=[CPU])
    if provider == CUDA:
        _prepare_cuda()
    if provider == DML:
        so.enable_mem_pattern = False                       # DirectML needs this
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    last = None
    for opts in _option_variants(provider, device_id):
        try:
            s = ort.InferenceSession(str(path), so, providers=[(provider, opts), CPU])
        except Exception as e:
            last = e
            continue
        if s.get_providers() and s.get_providers()[0] == provider:
            return s
        last = BackendError(f"{PROVIDER_WORDS.get(provider, provider)} could not start and ONNX Runtime fell back to the processor")
    raise BackendError(str(last) if last else "could not start")


def _fp16_path(path):
    path = Path(path)
    st = path.stat()
    d = paths.app_home() / "fp16"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{path.stem}-{st.st_size}-{int(st.st_mtime)}.fp16.onnx"
    if not out.exists():
        import onnx
        from onnxconverter_common import float16
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m16 = float16.convert_float_to_float16(onnx.load(str(path)), keep_io_types=True)
        onnx.checker.check_model(m16)
        tmp = str(out) + ".tmp"
        onnx.save(m16, tmp)
        os.replace(tmp, out)
    return out


def _test_input(size=128, seed=3):
    rng = np.random.RandomState(seed)
    import cv2
    x = cv2.GaussianBlur(rng.rand(size, size, 3).astype(np.float32), (0, 0), 2.0)
    x = (x - x.min()) / (x.max() - x.min() + 1e-6)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _time_run(sess, x, runs=3):
    name = sess.get_inputs()[0].name
    sess.run(None, {name: x})                                # the first run includes start-up work
    best = 1e9
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        best = min(best, time.perf_counter() - t)
    return best


# ------------------------------------------------------------------------------------ cache file
def _cache_file():
    return paths.app_home() / "device.json"


def _load_cache():
    try:
        c = json.loads(_cache_file().read_text())
        if c.get("ort") == ort.__version__ and c.get("available") == sorted(_available()):
            return c
    except Exception:
        pass
    return {"ort": ort.__version__, "available": sorted(_available()), "results": {}, "fp16ok": {}, "calib": {}}


def _save_cache(c):
    try:
        tmp = str(_cache_file()) + ".tmp"
        Path(tmp).write_text(json.dumps(c, indent=1))
        os.replace(tmp, _cache_file())
    except Exception:
        pass


# ------------------------------------------------------------------------------------ probing
def _probe_path():
    return Path(__file__).resolve().parent / "data" / PROBE_FILE


def _card_label(provider, did):
    if provider == CUDA:
        cards = nvidia_cards()
        if did < len(cards):
            return cards[did][0]
        return f"NVIDIA graphics card {did}"
    names = display_adapters()
    if provider == DML and len(names) == 1:
        return names[0]
    if provider == DML and names:
        return f"graphics card {did} of {len(names)}"
    return f"graphics card {did}"


def probe_provider(provider, max_ids=4):
    """Starts the small test model on each card of this kind and times it. Returns a result dict or None."""
    probe = _probe_path()
    x = _test_input(256)
    best = None
    notes = []
    for did in range(max_ids):
        try:
            s = build_session(probe, provider, did)
            sec = _time_run(s, x)
        except Exception as e:
            notes.append(f"card {did}: {str(e).splitlines()[0][:120] if str(e) else 'failed'}")
            if did == 0:
                continue                      # a broken first card must not hide a working second one
            break
        r = {"device_id": did, "sec32": sec, "label": _card_label(provider, did)}
        if best is None or sec < best["sec32"]:
            best = r
    if best is None:
        return {"error": "; ".join(notes) or "did not start"}
    # half precision: faster on most modern cards, only used when it is both faster and gives the same picture
    best["fp16"] = False
    try:
        p16 = _fp16_path(probe)
        s16 = build_session(p16, provider, best["device_id"])
        sec16 = _time_run(s16, x)
        s32 = build_session(probe, provider, best["device_id"])
        same = _same_output(s32, s16, x)
        best["sec16"] = sec16
        best["fp16"] = bool(same and sec16 < best["sec32"] * 0.9)
    except Exception as e:
        best["fp16_note"] = str(e)[:120]
    best["sec"] = best["sec16"] if best["fp16"] else best["sec32"]
    return best


def _same_output(s_ref, s_test, x, max_abs=0.03, mean_abs=0.004):
    name = s_ref.get_inputs()[0].name
    a = s_ref.run(None, {name: x})[0]
    b = s_test.run(None, {name: x})[0]
    return bool(np.isfinite(b).all() and float(np.abs(a - b).max()) <= max_abs and float(np.abs(a - b).mean()) <= mean_abs)


def cpu_seconds(cache=None):
    c = cache if cache is not None else _load_cache()
    if "cpu_sec" not in c:
        c["cpu_sec"] = _time_run(build_session(_probe_path(), CPU), _test_input(256), runs=2)
    return c["cpu_sec"]


def test_cards(kind="auto"):
    """The 'Test my graphics card' button: probes every candidate again. Returns (backend, report_lines)."""
    with _lock:
        c = {"ort": ort.__version__, "available": sorted(_available()), "results": {}, "fp16ok": {}, "calib": {}}
        lines = []
        cpu = cpu_seconds(c)
        lines.append(f"Processor: {cpu * 1000:.0f} ms for the test picture.")
        for p in CANDIDATES.get(kind, CANDIDATES["auto"]):
            if p not in _available():
                continue
            r = probe_provider(p)
            c["results"][p] = r
            if "error" in r:
                lines.append(f"{PROVIDER_WORDS[p]}: did NOT work ({r['error']}).")
            else:
                gain = cpu / max(r["sec"], 1e-6)
                lines.append(f"{PROVIDER_WORDS[p]} on {r['label']}: {r['sec'] * 1000:.0f} ms, {gain:.1f} times faster than the processor"
                             + (" (half-precision mode on)." if r["fp16"] else "."))
        _save_cache(c)
        _state["backend"] = None
        b = _choose(kind, c)
        lines.append(f"Chosen: {b.describe()}." + (f" {_state['reason']}" if _state["reason"] else ""))
        _state["backend"] = b
        return b, lines


def _choose(kind, cache):
    """Picks a backend for `kind` from the cached probe results (probing what is missing)."""
    _state["reason"] = ""
    if kind == "cpu":
        return CPU_BACKEND
    cands = [p for p in CANDIDATES.get(kind, CANDIDATES["auto"]) if p in _available()]
    if not cands:
        if kind == "nvidia":
            _state["reason"] = "NVIDIA support (CUDA) is not installed: run install_gpu_nvidia.bat. Using the processor."
        elif kind == "amd":
            _state["reason"] = "AMD / DirectX 12 support is not installed: run install_gpu_amd.bat. Using the processor."
        return CPU_BACKEND                      # "automatic" with no graphics-card support installed is simply the processor
    cpu = cpu_seconds(cache)
    best = None
    problems = []
    for p in cands:
        r = cache["results"].get(p)
        if r is None:
            r = probe_provider(p)
            cache["results"][p] = r
        if "error" in r:
            problems.append(f"{PROVIDER_WORDS[p]}: {r['error']}")
            continue
        if best is None or r["sec"] < best[1]["sec"]:
            best = (p, r)
    _save_cache(cache)
    if best is None:
        _state["reason"] = "The graphics card could not be started (" + "; ".join(problems)[:200] + "). Using the processor. See 'Test my graphics card' for details."
        return CPU_BACKEND
    p, r = best
    if kind == "auto" and cpu / max(r["sec"], 1e-6) < MIN_GAIN:
        _state["reason"] = "The graphics card was not clearly faster than the processor, so the processor is used."
        return CPU_BACKEND
    return Backend(p, r["device_id"], bool(r["fp16"]), r["label"])


# ------------------------------------------------------------------------------------ the current choice
def use(kind):
    kind = kind if kind in KINDS else "auto"
    with _lock:
        if kind != _state["want"]:
            _state["want"] = kind
            _state["backend"] = None
            _state["factor"] = 1.0
    return kind


def wanted():
    return _state["want"]


def current():
    with _lock:
        if _state["backend"] is None:
            try:
                _state["backend"] = _choose(_state["want"], _load_cache())
            except Exception as e:
                _state["reason"] = f"Choosing a graphics card failed ({str(e)[:100]}). Using the processor."
                _state["backend"] = CPU_BACKEND
            if _state["reason"]:
                note(_state["reason"])
        return _state["backend"]


def note(text):
    with _lock:
        if text not in _state["notes"]:
            _state["notes"].append(text)


def pop_notes():
    with _lock:
        n = list(_state["notes"])
        _state["notes"].clear()
        return n


def fall_back(reason):
    """Switch to the processor for good (until the next restart or 'Test my graphics card')."""
    with _lock:
        if _state["backend"] is not None and not _state["backend"].is_gpu:
            return
        _state["backend"] = CPU_BACKEND
        note(reason)


def tile_factor():
    return _state["factor"]


def shrink_tiles():
    """After a memory error: smaller tiles. When they cannot get smaller, fall back to the processor. Returns True if it shrank."""
    with _lock:
        if not current().is_gpu:
            return False
        if _state["factor"] <= 0.3:
            fall_back("The graphics card did not have enough memory even for small pieces. The rest was done on the processor.")
            return False
        _state["factor"] *= 0.6
        note("The graphics card ran low on memory, so the AI now works on smaller pieces (slightly slower).")
        return True


MEMORY_WORDS = ("out of memory", "outofmemory", "bad_alloc", "failed to allocate", "e_outofmemory", "8007000e", "cudaerrormemoryallocation",
                "insufficient memory", "not enough memory", "memory allocation", "cuda failure 2", "cuda error 2", "hipmalloc")


def is_memory_error(e):
    t = str(e).lower()
    return any(w in t for w in MEMORY_WORDS)


def guarded(fn):
    """Runs fn() (which looks its session up itself). Memory errors -> GpuMemory; other graphics errors -> processor."""
    b = current()
    try:
        return fn()
    except Exception as e:
        if not b.is_gpu:
            raise
        if is_memory_error(e):
            raise GpuMemory(str(e))
        fall_back("The graphics card stopped with an error (" + (str(e).splitlines()[0][:100] if str(e) else "unknown") + "). The rest was done on the processor.")
        return fn()


# ------------------------------------------------------------------------------------ sessions for the models
def _fp16_valid(path, b):
    """Does the half-precision version of this particular model give the same picture on this card?"""
    if Path(path).name == RIFE_FILE:
        return False                                          # the frame-adding AI does not convert cleanly; it stays in full precision
    key = f"{Path(path).name}|{b.provider}|{b.device_id}"
    c = _load_cache()
    if key in c["fp16ok"]:
        return c["fp16ok"][key]
    ok = False
    try:
        s32 = build_session(path, b.provider, b.device_id)
        s16 = build_session(_fp16_path(path), b.provider, b.device_id)
        ok = _same_output(s32, s16, _test_input(128))
    except Exception:
        ok = False
    c["fp16ok"][key] = ok
    _save_cache(c)
    return ok


def make_session(path):
    b = current()
    if b.is_gpu:
        try:
            if b.fp16 and _fp16_valid(path, b):
                return build_session(_fp16_path(path), b.provider, b.device_id)
            return build_session(path, b.provider, b.device_id)
        except Exception as e:
            fall_back("The graphics card could not run the AI (" + (str(e).splitlines()[0][:100] if str(e) else "unknown") + "). The processor is used instead.")
    return build_session(path, CPU)


# ------------------------------------------------------------------------------------ speed estimates
def backend_key(b):
    return f"{b.provider}|{b.device_id}|{int(b.fp16)}"


def calibrate(run_enlarger, run_rife, models_present, rife_present):
    """Measures seconds per megapixel for each available enlarger and for the frame-adding AI on the current backend.
    run_enlarger(key, rgb01 CHW) and run_rife(a, b, t) are passed in by models.py. Returns the numbers and stores them."""
    b = current()
    cal = {"enl": {}, "rife": None}
    x = np.ascontiguousarray(_test_input(256)[0])
    mp = 256 * 256 / 1e6
    for key in models_present:
        run_enlarger(key, x)
        t = min(_timeit(lambda: run_enlarger(key, x)) for _ in range(2))
        cal["enl"][key] = t / mp
    if rife_present:
        a = np.ascontiguousarray(_test_input(256)[0])
        bb = np.ascontiguousarray(np.clip(a * 0.97 + 0.02, 0, 1))
        run_rife(a, bb, 0.5)
        t = min(_timeit(lambda: run_rife(a, bb, 0.5)) for _ in range(2))
        cal["rife"] = t / mp
    with _lock:
        c = _load_cache()
        c["calib"][backend_key(b)] = cal
        _save_cache(c)
    return cal


def _timeit(fn):
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def calibration():
    """The stored speed numbers for the backend in use, or None (never starts a graphics card itself, so it is safe to call from the window)."""
    b = _state["backend"]
    if b is None:
        return None
    try:
        return _load_cache()["calib"].get(backend_key(b))
    except Exception:
        return None
