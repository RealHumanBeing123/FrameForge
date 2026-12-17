import os
import subprocess
import sys

import av
import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    from frameforge import device, models
    device.reset()
    models._cache.clear()
    monkeypatch.setenv("FRAMEFORGE_HOME", str(tmp_path / "home"))


def texture(h=600, w=900, seed=1):
    """A picture with edges and fine detail at several sizes (so motion and sharpness mean something)."""
    rng = np.random.RandomState(seed)
    img = np.zeros((h, w, 3), np.float32)
    for sigma, amp in ((24, 90), (8, 60), (3, 40)):
        n = cv2.GaussianBlur(rng.randn(h, w, 3).astype(np.float32), (0, 0), sigma)
        img += n / (n.std() + 1e-6) * amp
    img += 128
    for _ in range(40):
        c = tuple(int(v) for v in rng.randint(30, 230, 3))
        p = (int(rng.randint(0, w)), int(rng.randint(0, h)))
        if rng.rand() < 0.5:
            cv2.rectangle(img, p, (p[0] + int(rng.randint(20, 90)), p[1] + int(rng.randint(20, 90))), c, -1)
        else:
            cv2.circle(img, p, int(rng.randint(10, 50)), c, -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def write_video(path, frames, fps=30, rotation=None, audio=None):
    """frames: list of BGR. audio: 'aac' or 'opus' adds a short tone (made with ffmpeg if present)."""
    tmp = str(path) + ".silent.mp4"
    c = av.open(tmp, "w")
    s = c.add_stream("libx264", rate=fps)
    s.height, s.width = frames[0].shape[:2]  # noqa
    s.pix_fmt = "yuv420p"
    s.options = {"crf": "12"}
    for f in frames:
        for p in s.encode(av.VideoFrame.from_ndarray(f, format="bgr24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    if not audio and not rotation:
        os.replace(tmp, path)
        return
    dur = len(frames) / fps
    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    if rotation:
        cmd += ["-display_rotation", str(rotation)]
    cmd += ["-i", tmp]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}"]
    cmd += ["-c:v", "copy"]
    if audio:
        cmd += ["-c:a", "aac" if audio == "aac" else "libopus", "-shortest"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)


def has_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def pan_frames():
    big = texture(400, 900)
    ys = [60 + int(12 * np.sin(i / 3)) for i in range(20)]
    return [big[y: y + 120, 8 * i: 8 * i + 160].copy() for i, y in enumerate(ys)]


@pytest.fixture(scope="session")
def pan_video(tmp_path_factory, pan_frames):
    p = tmp_path_factory.mktemp("vid") / "pan.mp4"
    write_video(p, pan_frames, audio="aac" if has_ffmpeg() else None)
    return str(p)


@pytest.fixture(scope="session")
def photo_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("pic") / "p.png"
    cv2.imwrite(str(p), texture(60, 80, seed=3))
    return str(p)
