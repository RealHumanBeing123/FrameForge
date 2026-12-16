import os
import shutil
import subprocess

import av
import cv2
import numpy as np
import pytest

from conftest import has_ffmpeg, texture, write_video
from frameforge import enlarge, render


def frames_of(path):
    with av.open(path) as c:
        v = c.streams.video[0]
        return [(float(f.pts * v.time_base), f.to_ndarray(format="bgr24")) for f in c.decode(v)]


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / ((a.astype(float) - b.astype(float)) ** 2).mean())


def count_ai(monkeypatch):
    calls = []
    real = render.interpolate
    monkeypatch.setattr(render, "interpolate", lambda a, b, t: (calls.append(t), real(a, b, t))[1])
    return calls


def clip(tmp_path, pan_frames, n, fps, name="c.mp4", **kw):
    p = str(tmp_path / name)
    write_video(p, pan_frames[:n], fps=fps, **kw)
    return p


# ------------------------------------------------------------------ planning
def test_plan_numbers(pan_video):
    i = render.probe(pan_video)
    p = render.plan(i, render.Job(pan_video, "x.mp4", fps=60))
    assert (p.out_w, p.out_h, float(p.out_fps), p.ai_frames, p.ai_enlarge) == (160, 120, 60.0, True, False)
    p = render.plan(i, render.Job(pan_video, "x.mp4", height=240))
    assert (p.out_w, p.out_h, p.ai_enlarge, p.ai_frames) == (320, 240, True, False)
    p = render.plan(i, render.Job(pan_video, "x.mp4", fps_factor=2, limit=0.3))
    assert p.out_frames == 18
    p = render.plan(i, render.Job(pan_video, "x.mp4", height=60))          # smaller than the original: only resized
    assert not p.ai_enlarge and p.out_h == 60
    with pytest.raises(ValueError):
        render.plan(i, render.Job(pan_video, "x.mp4", height=1000))        # more than 4 times
    with pytest.raises(ValueError):
        render.plan(i, render.Job(pan_video, "x.mp4", fps=500))


def test_encoder_fallback_when_no_graphics_card():
    assert render.choose_encoder("h264", True) in ("libx264", "h264_nvenc", "h264_amf", "h264_qsv")
    assert render.choose_encoder("h264", False) == "libx264" and render.choose_encoder("h265", False) == "libx265"
    assert render.encoder_choices("h265", True)[-1] == "libx265" and render.encoder_choices("h265", True)[0] == "hevc_nvenc"
    assert not render.encoder_works("h264_nvenc") or render.choose_encoder("h264", True) == "h264_nvenc"     # only claims it when it really worked


# ------------------------------------------------------------------ the timeline
def test_keep_rate_makes_no_ai_frames_and_same_count(tmp_path, pan_frames, monkeypatch):
    calls = count_ai(monkeypatch)
    src = clip(tmp_path, pan_frames, 12, 30)
    out = str(tmp_path / "o.mp4")
    n, _ = render.render(render.Job(src, out))
    assert n == 12 and calls == []
    got = frames_of(out)
    assert len(got) == 12 and psnr(got[5][1], frames_of(src)[5][1]) > 33


def test_double_rate_one_ai_picture_per_pair(tmp_path, pan_frames, monkeypatch):
    calls = count_ai(monkeypatch)
    src = clip(tmp_path, pan_frames, 10, 30)
    out = str(tmp_path / "o.mp4")
    n, _ = render.render(render.Job(src, out, fps_factor=2))
    assert n == 20 and len(calls) == 9 and all(abs(t - 0.5) < 1e-6 for t in calls)
    t = [x[0] for x in frames_of(out)]
    assert np.allclose(np.diff(t), 1 / 60, atol=1e-4)


def test_odd_ratio_24_to_60(tmp_path, pan_frames, monkeypatch):
    calls = count_ai(monkeypatch)
    src = clip(tmp_path, pan_frames, 12, 24)
    out = str(tmp_path / "o.mp4")
    n, _ = render.render(render.Job(src, out, fps=60))
    assert n == 30                                          # 12 pictures at 24 fps = 0.5 s = 30 pictures at 60 fps
    assert {round(c, 2) for c in calls} == {0.4, 0.8, 0.2, 0.6}            # phases of 24 against 60: 0, 0.4, 0.8, 0.2, 0.6
    with av.open(out) as c:
        assert abs(float(c.duration / av.time_base) - 0.5) < 0.05


def test_lowering_the_rate_needs_no_ai(tmp_path, pan_frames, monkeypatch):
    calls = count_ai(monkeypatch)
    src = clip(tmp_path, pan_frames, 20, 60)
    out = str(tmp_path / "o.mp4")
    n, _ = render.render(render.Job(src, out, fps=30))
    assert n == 10 and calls == []


def test_scene_cut_is_held_not_morphed(tmp_path, pan_frames, monkeypatch):
    shot2 = [texture(120, 160, seed=50)] * 6
    src = clip(tmp_path, pan_frames[:6] + shot2, 12, 30) if False else str(tmp_path / "cut.mp4")
    write_video(src, pan_frames[:6] + shot2, fps=30)
    out = str(tmp_path / "o.mp4")
    render.render(render.Job(src, out, fps_factor=2))
    got = [f for _, f in frames_of(out)]
    assert len(got) == 24 and psnr(got[11], got[10]) > 35 and psnr(got[11], got[12]) < 25    # the picture at the cut repeats shot one (not a mix)


def test_changing_frame_rate_source_gets_steady_output(tmp_path):
    base = texture(300, 700, seed=2)
    times_ms = [0, 40, 80, 150, 190, 230, 300, 340, 380, 450, 490, 530, 600]              # irregular spacing
    src = str(tmp_path / "vfr.mkv")
    c = av.open(src, "w")
    s = c.add_stream("libx264", rate=25)
    s.width, s.height, s.pix_fmt = 160, 120, "yuv420p"
    s.time_base = __import__("fractions").Fraction(1, 1000)
    for i, ms in enumerate(times_ms):
        f = av.VideoFrame.from_ndarray(np.ascontiguousarray(base[20:140, i * 8:i * 8 + 160]), format="bgr24")
        f.pts = ms
        f.time_base = __import__("fractions").Fraction(1, 1000)
        for p in s.encode(f):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    out = str(tmp_path / "o.mp4")
    n, _ = render.render(render.Job(src, out, fps=30))
    t = [x[0] for x in frames_of(out)]
    assert 17 <= n <= 20                                    # about 0.6 s * 30
    assert np.allclose(np.diff(t), 1 / 30, atol=1e-3)


# ------------------------------------------------------------------ the test piece (trial)
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg for sound")
def test_trial_piece_starts_where_asked_with_matching_sound(tmp_path, pan_frames):
    src = str(tmp_path / "long.mp4")
    write_video(src, pan_frames * 3, fps=30, audio="aac")                 # 2 seconds
    out = str(tmp_path / "o.mp4")
    n, _ = render.render(render.Job(src, out, start=1.0, limit=0.5))
    assert n == 15
    got = frames_of(out)
    ref = frames_of(src)
    k = int(round(1.0 * 30))
    assert psnr(got[0][1], ref[k][1]) > 35 and got[0][0] == 0
    with av.open(out) as c:
        a = c.streams.audio[0]
        total = sum(f.samples for f in c.decode(a)) / a.codec_context.sample_rate
        assert 0.4 < total < 0.65 and abs(float(c.duration / av.time_base) - 0.5) < 0.12


# ------------------------------------------------------------------ containers, codecs, sound
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_h265_is_tagged_for_apple_and_mkv_keeps_opus(tmp_path, pan_frames):
    src = str(tmp_path / "a.webm")
    mp = str(tmp_path / "a.mp4")
    write_video(mp, pan_frames[:15], audio="aac")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp, "-c:v", "libvpx-vp9", "-b:v", "1M", "-c:a", "libopus", src], check=True)
    o265 = str(tmp_path / "o.mp4")
    render.render(render.Job(src, o265, codec="h265", hardware=False))
    with av.open(o265) as c:
        assert c.streams.video[0].codec_context.name == "hevc" and [a.codec_context.name for a in c.streams.audio] == ["aac"]
    if shutil.which("ffprobe"):
        tag = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_tag_string", "-of", "csv=p=0", o265], capture_output=True, text=True).stdout.strip()
        assert tag == "hvc1"
    omkv = str(tmp_path / "o.mkv")
    render.render(render.Job(src, omkv))
    with av.open(omkv) as c:
        assert [a.codec_context.name for a in c.streams.audio] == ["opus"] and c.streams.video[0].codec_context.name == "h264"


def test_quality_changes_file_size(tmp_path):
    frames = [texture(120, 160, seed=i) for i in range(10)]
    src = str(tmp_path / "n.mp4")
    write_video(src, frames)
    sizes = {}
    for q in ("high", "small"):
        out = str(tmp_path / f"{q}.mp4")
        render.render(render.Job(src, out, quality=q, hardware=False))
        sizes[q] = os.path.getsize(out)
    assert sizes["high"] > sizes["small"] * 1.5


# ------------------------------------------------------------------ picture handling
def test_target_height_and_even_sizes(tmp_path):
    frames = [texture(48, 64, seed=i) for i in range(4)]
    src = str(tmp_path / "s.mp4")
    write_video(src, frames)
    out = str(tmp_path / "o.mp4")
    render.render(render.Job(src, out, height=96, model="anime-fast"))
    with av.open(out) as c:
        assert (c.streams.video[0].width, c.streams.video[0].height) == (128, 96)


def test_smaller_output_is_a_plain_resize(tmp_path, pan_video, monkeypatch):
    monkeypatch.setattr(enlarge, "enlarge", lambda *a, **k: (_ for _ in ()).throw(AssertionError("AI should not run")))
    out = str(tmp_path / "o.mp4")
    render.render(render.Job(pan_video, out, height=60))
    with av.open(out) as c:
        assert c.streams.video[0].height == 60


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_phone_rotation_flag(tmp_path, pan_frames):
    src = str(tmp_path / "rot.mp4")
    write_video(src, pan_frames[:6], rotation=90)
    assert (render.probe(src).width, render.probe(src).height) == (120, 160)
    out = str(tmp_path / "o.mp4")
    render.render(render.Job(src, out))
    with av.open(out) as c:
        assert (c.streams.video[0].width, c.streams.video[0].height) == (120, 160)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
@pytest.mark.parametrize("tag", ["bt709", "bt470bg"])
def test_colours_do_not_shift(tmp_path, tag):
    matrix = "bt709" if tag == "bt709" else "bt601"
    src = str(tmp_path / "bars.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=0.5",
                    "-vf", f"scale=out_color_matrix={matrix}:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "10", "-colorspace", tag,
                    "-color_primaries", "bt709" if tag == "bt709" else "bt470bg", "-color_trc", "bt709" if tag == "bt709" else "gamma28", src], check=True)
    out = str(tmp_path / "o.mp4")
    render.render(render.Job(src, out, quality="high", hardware=False))

    def planes(p):
        with av.open(p) as c:
            f = next(c.decode(video=0))
            return f.to_ndarray(format="yuv420p").astype(float), int(f.colorspace)
    (a, ca), (b, cb) = planes(src), planes(out)
    assert np.abs(a[:240] - b[:240]).mean() < 2.5 and np.abs(a[240:] - b[240:]).mean() < 1.8 and (ca == 1) == (cb == 1)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_hdr_ten_bit_is_flagged(tmp_path, pan_frames):
    src = str(tmp_path / "ten.mp4")
    mp = str(tmp_path / "p.mp4")
    write_video(mp, pan_frames[:6])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp, "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=none", src], check=True)
    assert render.probe(src).hdr
    assert not render.probe(mp).hdr


def test_cancel_removes_partial_file(tmp_path, pan_video):
    out = str(tmp_path / "o.mp4")
    k = {"n": 0}

    def cancel():
        k["n"] += 1
        return k["n"] > 3
    with pytest.raises(enlarge.Cancelled):
        render.render(render.Job(pan_video, out, fps_factor=2), cancel=cancel)
    assert os.listdir(tmp_path) == [] or not any(f.startswith("o.mp4") for f in os.listdir(tmp_path))
