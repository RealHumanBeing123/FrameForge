"""The graphics-card logic, tested with stand-in cards (there is no real graphics card in the test computer).
A stand-in runs the real model on the processor but pretends to be a CUDA / DirectX card: it can be slow or fast,
give slightly different pictures (half precision gone wrong), run out of memory, or crash."""
import threading
import time

import numpy as np
import onnxruntime as ort
import pytest

from conftest import texture, write_video
from frameforge import device, enlarge, models, render

REAL_BUILD = device.build_session


class FakeCard:
    def __init__(self, real, provider, delay, perturb=0.0, fail=None):
        self.real, self.provider, self.delay, self.perturb, self.fail = real, provider, delay, perturb, fail

    def get_inputs(self):
        return self.real.get_inputs()

    def get_providers(self):
        return [self.provider, device.CPU]

    def run(self, names, feed):
        if self.fail:
            self.fail(feed)
        time.sleep(self.delay)
        out = self.real.run(names, feed)
        return [o + self.perturb for o in out] if self.perturb else out


@pytest.fixture
def card(monkeypatch):
    """card(provider=..., delay32=..., delay16=..., perturb16=..., fail=...) installs a stand-in graphics card."""
    built = []

    def install(provider=device.CUDA, delay32=0.02, delay16=0.005, perturb16=0.0, fail=None, broken=False, cpu_sec=0.5):
        monkeypatch.setattr(device, "_available", lambda: [provider, device.CPU])
        monkeypatch.setattr(device, "cpu_seconds", lambda cache=None: cpu_sec)
        monkeypatch.setattr(device, "nvidia_cards", lambda: [("Test GPU", 8192, "1.0")])
        monkeypatch.setattr(device, "display_adapters", lambda: ["Test GPU"])

        def fake_time(sess, x, runs=3):
            sess.run(None, {sess.get_inputs()[0].name: x})                       # still runs once (so failures show up) ...
            return getattr(sess, "delay", 0.5)                                    # ... but reports the pretend speed of the card
        monkeypatch.setattr(device, "_time_run", fake_time)

        def fake(path, prov=device.CPU, did=0):
            built.append((str(path), prov, did))
            if prov == device.CPU:
                return REAL_BUILD(path, device.CPU)
            if broken:
                raise device.BackendError("could not start")
            if did > 0:
                raise device.BackendError("no such card")
            half = ".fp16." in str(path)
            return FakeCard(REAL_BUILD(path, device.CPU), prov, delay16 if half else delay32, perturb16 if half else 0.0, fail)
        monkeypatch.setattr(device, "build_session", fake)
        return built
    return install


def small_image(w=96, h=64):
    return texture(h, w, seed=4)


# ------------------------------------------------------------------ choosing
def test_auto_picks_the_card_and_half_precision_when_it_is_faster_and_the_same(card):
    built = card()
    device.use("auto")
    b = device.current()
    assert b.provider == device.CUDA and b.fp16 and b.is_gpu and "Test GPU" in b.label
    out = enlarge.enlarge(small_image(), 4, "anime-fast")
    assert out.shape == (256, 384, 3)
    assert any(".fp16." in p for p, prov, _ in built if prov == device.CUDA)          # the half-precision file really was used


def test_half_precision_that_changes_the_picture_is_not_used(card):
    built = card(perturb16=0.1)
    b = device.current()
    assert b.provider == device.CUDA and not b.fp16
    enlarge.enlarge(small_image(), 4, "anime-fast")
    c = device._load_cache()
    assert c["results"][device.CUDA]["fp16"] is False


def test_half_precision_that_is_slower_is_not_used(card):
    card(delay32=0.005, delay16=0.02)
    assert not device.current().fp16


def test_auto_ignores_a_card_that_is_not_faster_but_explicit_choice_uses_it(card):
    card(delay32=0.45, delay16=0.45, cpu_sec=0.5)
    device.use("auto")
    assert not device.current().is_gpu and any("not clearly faster" in n for n in device.pop_notes())
    device.reset()
    device.use("nvidia")
    assert device.current().is_gpu


def test_card_that_silently_falls_back_is_rejected_with_an_explanation(card):
    card(broken=True)
    device.use("nvidia")
    assert not device.current().is_gpu
    assert any("could not be started" in n for n in device.pop_notes())


def test_asking_for_a_vendor_that_is_not_installed(card):
    card(provider=device.DML)
    device.use("nvidia")
    assert not device.current().is_gpu
    assert any("install_gpu_nvidia.bat" in n for n in device.pop_notes())
    device.reset()
    device.use("amd")
    assert device.current().provider == device.DML


def test_cpu_only_install_is_silent(monkeypatch):
    monkeypatch.setattr(device, "_available", lambda: [device.CPU])
    device.use("auto")
    assert not device.current().is_gpu and device.pop_notes() == []


def test_choice_is_remembered_between_starts(card):
    built = card()
    device.current()
    n = len(built)
    device.reset()
    device.current()
    assert len(built) == n                                  # read from device.json, no second probe
    assert (device.paths.app_home() / "device.json").exists()


def test_test_button_report(card):
    card()
    b, lines = device.test_cards("auto")
    text = "\n".join(lines)
    assert "times faster than the processor" in text and "half-precision" in text and "Chosen:" in text and b.is_gpu


# ------------------------------------------------------------------ trouble while running
def test_out_of_memory_makes_smaller_pieces_and_still_gives_the_right_picture(card):
    armed = {"on": False}

    def fail(feed):
        h, w = feed["input"].shape[2:]
        if armed["on"] and h * w > 70_000:
            raise RuntimeError("Failed to allocate memory for requested buffer of size 123456")
    card(fail=fail, delay32=0.0, delay16=0.0)
    device.current()
    armed["on"] = True
    img = texture(360, 640, seed=9)
    big = enlarge.enlarge(img, 4, "anime-fast")
    assert big.shape == (1440, 2560, 3)
    assert device.current().is_gpu and device.tile_factor() < 1.0
    assert any("smaller pieces" in n for n in device.pop_notes())
    device.reset()
    device.use("cpu")
    ref = enlarge.enlarge(img, 4, "anime-fast")
    d = np.abs(big.astype(int) - ref.astype(int))
    assert d.max() <= 8 and d.mean() < 0.6                    # same picture (tiles differ only by rounding at the joins)


def test_out_of_memory_that_never_goes_away_ends_on_the_processor(card):
    armed = {"on": False}

    def fail(feed):
        if armed["on"]:
            raise RuntimeError("CUDA out of memory")
    card(fail=fail, delay32=0.0, delay16=0.0)
    device.current()
    armed["on"] = True
    img = small_image()
    big = enlarge.enlarge(img, 4, "anime-fast")
    assert not device.current().is_gpu
    notes = " ".join(device.pop_notes())
    assert "processor" in notes
    device.reset()
    device.use("cpu")
    assert np.array_equal(big, enlarge.enlarge(img, 4, "anime-fast"))


def test_a_card_that_crashes_mid_job_hands_over_to_the_processor(card):
    armed = {"on": False}

    def fail(feed):
        if armed["on"]:                                       # works for the probe, then the driver "crashes"
            raise RuntimeError("DXGI_ERROR_DEVICE_REMOVED")
    card(fail=fail, delay32=0.0, delay16=0.0)
    device.current()
    armed["on"] = True
    img = small_image()
    big = enlarge.enlarge(img, 4, "anime-fast")
    assert not device.current().is_gpu
    assert any("stopped with an error" in n for n in device.pop_notes())
    device.reset()
    device.use("cpu")
    assert np.array_equal(big, enlarge.enlarge(img, 4, "anime-fast"))


def test_rife_runs_on_the_card_in_full_precision(card):
    built = card(delay32=0.0, delay16=0.0)
    a, b = small_image(128, 128), texture(128, 128, seed=7)
    out = render.interpolate(a, b, 0.5)
    assert out.shape == a.shape and device.current().is_gpu
    from pathlib import Path
    assert any(Path(p).name.startswith("rife") and prov == device.CUDA for p, prov, _ in built)
    assert not any(".fp16." in Path(p).name for p, prov, _ in built if Path(p).name.startswith("rife"))


# ------------------------------------------------------------------ whole renders with a stand-in card
def test_full_render_on_a_stand_in_card_matches_the_processor(card, tmp_path):
    frames = [texture(72, 96, seed=i) for i in range(6)]
    src = str(tmp_path / "s.mp4")
    write_video(src, frames, fps=30)
    card(delay32=0.0, delay16=0.0)
    out1 = str(tmp_path / "gpu.mp4")
    render.render(render.Job(src, out1, height=144, model="anime-fast", device="nvidia", fps_factor=2))
    assert device.current().is_gpu
    device.reset()
    out2 = str(tmp_path / "cpu.mp4")
    render.render(render.Job(src, out2, height=144, model="anime-fast", device="cpu", fps_factor=2))
    import av

    def last(p):
        with av.open(p) as c:
            return [f.to_ndarray(format="bgr24") for f in c.decode(video=0)]
    a, b = last(out1), last(out2)
    assert len(a) == len(b) == 12
    assert max(np.abs(x.astype(int) - y.astype(int)).mean() for x, y in zip(a, b)) < 1.0


# ------------------------------------------------------------------ pieces
def test_tile_sizes_differ_for_card_and_processor(card):
    card()
    device.use("cpu")
    assert enlarge.tile_config("general") == (enlarge.TILE, enlarge.WHOLE_PIXELS)
    device.reset()
    device.use("nvidia")
    t, whole = enlarge.tile_config("general")
    assert t == 512 and whole == 500_000
    assert enlarge.tile_config("anime-best")[0] == 192 and enlarge.tile_config("anime-best")[1] == 0
    device.shrink_tiles()
    assert enlarge.tile_config("general")[0] < 512


def test_build_session_tries_plain_options_when_fancy_ones_are_refused(monkeypatch):
    seen = []

    class S:
        def __init__(self, opts):
            self.opts = opts

        def get_providers(self):
            return [device.DML, device.CPU]

    def fake_is(path, so, providers):
        opts = providers[0][1]
        seen.append(dict(opts))
        if "performance_preference" in opts:
            raise RuntimeError("unknown option")
        return S(opts)
    monkeypatch.setattr(ort, "InferenceSession", fake_is)
    s = REAL_BUILD("x.onnx", device.DML, 1)
    assert s.opts == {"device_id": 1} and len(seen) == 2


def test_build_session_refuses_a_silent_fall_back(monkeypatch):
    class S:
        def get_providers(self):
            return [device.CPU]
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: S())
    with pytest.raises(device.BackendError):
        REAL_BUILD("x.onnx", device.CUDA, 0)


def test_readers_of_system_output():
    assert device.parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288 MiB, 551.23\nNVIDIA GeForce GTX 1050, 4096 MiB, 551.23\n") == [
        ("NVIDIA GeForce RTX 3060", 12288, "551.23"), ("NVIDIA GeForce GTX 1050", 4096, "551.23")]
    assert device.parse_nvidia_smi("") == []
    assert device.parse_video_controllers("Name\r\nAMD Radeon RX 6700 XT\r\nIntel(R) UHD Graphics\r\n\r\n") == ["AMD Radeon RX 6700 XT", "Intel(R) UHD Graphics"]


def test_diagnose_points_to_the_right_installer(monkeypatch):
    monkeypatch.setattr(device, "_available", lambda: [device.CPU])
    monkeypatch.setattr(device, "nvidia_cards", lambda: [("NVIDIA GeForce RTX 3060", 12288, "551.23")])
    monkeypatch.setattr(device, "display_adapters", lambda: ["NVIDIA GeForce RTX 3060"])
    monkeypatch.setattr(device, "installed_flavours", lambda: ["onnxruntime", "onnxruntime-gpu"])
    text = " ".join(device.diagnose())
    assert "install_gpu_nvidia.bat" in text and "several ONNX Runtime packages" in text
    monkeypatch.setattr(device, "nvidia_cards", lambda: [])
    monkeypatch.setattr(device, "display_adapters", lambda: ["AMD Radeon RX 6700 XT"])
    monkeypatch.setattr(device, "installed_flavours", lambda: ["onnxruntime"])
    assert "install_gpu_amd.bat" in " ".join(device.diagnose())


def test_memory_error_words():
    for t in ("CUDA out of memory", "Failed to allocate memory", "E_OUTOFMEMORY", "std::bad_alloc", "887A0005 8007000E"):
        assert device.is_memory_error(RuntimeError(t))
    assert not device.is_memory_error(RuntimeError("shape mismatch"))


# ------------------------------------------------------------------ time estimates
def test_estimates_come_from_measured_speed(monkeypatch, pan_video):
    device.use("cpu")
    device.current()
    assert render.estimate_seconds(render.probe(pan_video), render.plan(render.probe(pan_video), render.Job(pan_video, "x.mp4", height=240)),
                                   render.Job(pan_video, "x.mp4", height=240)) is None          # nothing measured yet
    monkeypatch.setattr(models, "present_enlargers", lambda: [models.BY_KEY["anime-fast"]])
    cal = models.calibrate()
    assert cal["enl"]["anime-fast"] > 0
    i = render.probe(pan_video)
    job = render.Job(pan_video, "x.mp4", height=240, model="anime-fast")
    est = render.estimate_seconds(i, render.plan(i, job), job)
    assert est and est > 0
    job2 = render.Job(pan_video, "x.mp4", height=240, model="anime-fast", limit=0.5)
    est2 = render.estimate_seconds(i, render.plan(i, job2), job2)
    assert est2 < est
    t = time.time()
    n, _ = render.render(render.Job(pan_video, str(__import__("pathlib").Path(pan_video).parent / "est.mp4"), height=240, model="anime-fast", limit=0.5, device="cpu"))
    real = time.time() - t
    assert 0.3 < est2 / real < 3.0, (est2, real)                  # within a factor of 3 of what really happened


# ------------------------------------------------------------------ the pipeline
def finish_within(fn, seconds=60):
    box = {}

    def go():
        try:
            box["r"] = fn()
        except BaseException as e:
            box["e"] = e
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), "the render hung"
    return box


def test_stages_run_in_separate_threads(pan_video, tmp_path, monkeypatch):
    seen = set()
    real = enlarge.enlarge

    def spy(*a, **k):
        seen.add(threading.current_thread().name)
        return real(*a, **k)
    monkeypatch.setattr(enlarge, "enlarge", spy)
    render.render(render.Job(pan_video, str(tmp_path / "o.mp4"), height=240, model="anime-fast", limit=0.2, device="cpu"))
    assert seen and threading.main_thread().name not in seen


def test_an_error_inside_the_ai_stage_surfaces_and_nothing_hangs(pan_video, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom in the AI")
    monkeypatch.setattr(enlarge, "enlarge", boom)
    out = str(tmp_path / "o.mp4")
    r = finish_within(lambda: render.render(render.Job(pan_video, out, height=240, device="cpu")))
    assert isinstance(r.get("e"), RuntimeError) and "boom in the AI" in str(r["e"])
    import os
    assert not any(f.startswith("o.mp4") for f in os.listdir(tmp_path))


def test_an_error_inside_the_encoder_stage_surfaces_and_nothing_hangs(pan_video, tmp_path, monkeypatch):
    import av

    real = av.VideoFrame.from_ndarray

    def bad(*a, **k):
        raise ValueError("encoder boom")
    monkeypatch.setattr(av.VideoFrame, "from_ndarray", staticmethod(bad))
    r = finish_within(lambda: render.render(render.Job(pan_video, str(tmp_path / "o.mp4"), device="cpu")))
    monkeypatch.setattr(av.VideoFrame, "from_ndarray", real)
    assert isinstance(r.get("e"), ValueError)
