"""The render engine: read a video, make it bigger and/or raise its frame rate, write a new video with the sound."""
import io
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import av
import cv2
import numpy as np
from av.video.reformatter import ColorRange, Colorspace

from . import device, enlarge, models
from .enlarge import Cancelled

COPY_AUDIO_MP4 = {"aac", "mp3", "ac3", "eac3", "alac"}      # fit into .mp4 untouched; anything else is converted to AAC (.mkv takes everything)
CUT_CORR = 0.6
CUT_LEVEL = 0.22
MAX_FPS = 240
PIPE_DEPTH = 5                                                # pictures waiting between decoding, AI and encoding
SNAP = 0.04                                                   # an output picture this close (0..1) to a real one just uses the real one

CRF_X264 = {"high": 16, "good": 20, "small": 24}
HEIGHTS = {"720p": 720, "1080p": 1080, "1440p": 1440, "4K": 2160}


@dataclass
class Info:
    width: int
    height: int
    fps: float
    duration: float
    frames: int
    has_audio: bool
    codec: str
    rotation: int
    hdr: bool = False
    variable_rate: bool = False


@dataclass
class Job:
    src: str
    dst: str
    height: Optional[int] = None          # wanted output height in pixels (None = from `scale`)
    scale: float = 1.0                    # used when height is None
    model: str = "general"
    fps: Optional[float] = None           # wanted output frame rate (None = see fps_factor)
    fps_factor: float = 1.0               # output fps = source fps x this, when fps is None
    codec: str = "h264"                   # h264 or h265
    hardware: bool = True                 # use a graphics-card video encoder when one works
    quality: str = "good"                 # high / good / small
    start: float = 0.0
    limit: Optional[float] = None         # only render this many seconds (to test the settings)
    device: str = "auto"                  # where the AI runs: auto / nvidia / amd / cpu (see device.py)


@dataclass
class Plan:
    out_w: int
    out_h: int
    scale: float
    out_fps: Fraction
    ai_enlarge: bool
    ai_frames: bool
    out_frames: int


# ------------------------------------------------------------------------------------ reading
def matrix_of(frame, height=None):
    try:
        tag = int(frame.colorspace)
    except Exception:
        tag = 2
    if tag in (1, 9):
        return Colorspace.ITU709
    if tag in (4, 5, 6, 7):
        return Colorspace.ITU601
    return Colorspace.ITU709 if (height or frame.height) >= 720 else Colorspace.ITU601


def range_of(frame):
    return ColorRange.JPEG if int(getattr(frame, "color_range", 0) or 0) == 2 else ColorRange.MPEG


def to_bgr(frame):
    m, r = matrix_of(frame), range_of(frame)
    return frame.reformat(format="bgr24", src_colorspace=m, src_color_range=r).to_ndarray(), m, r


def rotate(img, rotation):
    """Applies the turn flag phones write into videos (counter-clockwise degrees)."""
    r = int(rotation or 0) % 360
    if r == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if r == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if r == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def source_fps(vs):
    r = vs.average_rate or vs.guessed_rate or vs.base_rate
    return Fraction(r).limit_denominator(100000) if r else Fraction(30)


def probe(path):
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError("This file has no picture track.")
        vs = c.streams.video[0]
        times = []
        first = None
        for fr in c.decode(vs):
            if first is None:
                first = fr
            if fr.pts is not None:
                times.append(float(fr.pts * vs.time_base))
            if len(times) >= 40:
                break
        if first is None:
            raise ValueError("Could not read any picture from this file.")
        rot = int(getattr(first, "rotation", 0) or 0)
        w, h = first.width, first.height
        if rot % 180:
            w, h = h, w
        fps = source_fps(vs)
        dur = float(c.duration / av.time_base) if c.duration else (float(vs.duration * vs.time_base) if vs.duration else 0.0)
        frames = vs.frames or int(round(dur * float(fps)))
        gaps = np.diff(times) if len(times) > 3 else np.array([])
        vfr = bool(len(gaps) and (gaps.max() - gaps.min()) > 0.25 * gaps.mean())
        pix = (vs.codec_context.pix_fmt or "")
        hdr = ("10" in pix or "12" in pix) or int(getattr(first, "color_trc", 0) or 0) in (16, 18)
        return Info(w, h, float(fps), dur, frames, bool(c.streams.audio), vs.codec_context.name, rot, hdr, vfr)


def even(v):
    return int(v) - int(v) % 2


def plan(info, job):
    """What a job will produce (used by the window to show the result before starting)."""
    if job.height:
        scale = job.height / info.height
    else:
        scale = float(job.scale)
    if scale > 4.0 + 1e-6:
        raise ValueError("The AI enlarges up to 4 times. Choose a smaller output size.")
    ow, oh = even(round(info.width * scale)), even(round(info.height * scale))
    if ow < 16 or oh < 16:
        raise ValueError("That output size is too small.")
    if ow * oh > 8300 * 4700:
        raise enlarge.TooBig(f"{ow} x {oh} is bigger than 8K.")
    out_fps = Fraction(job.fps).limit_denominator(1001) if job.fps else Fraction(info.fps).limit_denominator(100000) * Fraction(job.fps_factor).limit_denominator(100)
    if out_fps > MAX_FPS:
        raise ValueError(f"{float(out_fps):.0f} frames per second is above the {MAX_FPS} limit.")
    span = info.duration - job.start if info.duration else 0
    if job.limit:
        span = min(span, job.limit) if span else job.limit
    n = max(1, int(span * float(out_fps))) if span else 0
    return Plan(ow, oh, oh / info.height, out_fps, scale > 1.0 + 1e-6, float(out_fps) > info.fps * 1.05, n)


def estimate_seconds(info, pl, job):
    """A rough time for the whole job from the measured speed of the AI on this computer, or None when nothing was measured yet."""
    cal = device.calibration()
    if not cal:
        return None
    per_ai = 0.0
    if pl.ai_enlarge:
        r = cal["enl"].get(job.model)
        if r is None:
            return None
        per_ai += r * info.width * info.height / 1e6
    if pl.ai_frames:
        if not cal.get("rife"):
            return None
        padded = ((info.width + 63) // 64 * 64) * ((info.height + 63) // 64 * 64) / 1e6
        per_ai += cal["rife"] * padded * max(0.0, 1.0 - info.fps / float(pl.out_fps))      # only the invented pictures go through RIFE
    per_other = 0.003 + 0.03 * pl.out_w * pl.out_h / 2_073_600                               # decoding, resizing and encoding overlap with the AI
    return max(per_ai, per_other) * pl.out_frames


# ------------------------------------------------------------------------------------ AI frames
def _tiny(x):
    return cv2.GaussianBlur(cv2.cvtColor(cv2.resize(x, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)


def is_cut(a, b):
    ga, gb = _tiny(a), _tiny(b)
    if float(np.abs(ga - gb).mean()) / 255.0 > CUT_LEVEL:
        return True
    za, zb = ga - ga.mean(), gb - gb.mean()
    den = float(np.sqrt((za * za).sum() * (zb * zb).sum()))
    return den >= 1e-3 and float((za * zb).sum() / den) < CUT_CORR


def interpolate(a, b, t):
    """The picture a fraction t (0..1) of the way from picture a to picture b (BGR uint8, same size)."""
    h, w = a.shape[:2]
    H, W = (h + 63) // 64 * 64, (w + 63) // 64 * 64

    def prep(x):
        x = np.ascontiguousarray(x[:, :, ::-1]).astype(np.float32) / 255.0
        if (H, W) != (h, w):
            x = np.pad(x, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
        return np.ascontiguousarray(x.transpose(2, 0, 1))
    o = models.run_rife(prep(a), prep(b), float(t))
    return (np.clip(o.transpose(1, 2, 0)[:h, :w, ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------------------ encoders
def encoder_choices(codec, hardware):
    base = "libx264" if codec == "h264" else "libx265"
    hw = ["h264_nvenc", "h264_amf", "h264_qsv"] if codec == "h264" else ["hevc_nvenc", "hevc_amf", "hevc_qsv"]
    return (hw if hardware else []) + [base]


def encoder_options(name, quality):
    crf = CRF_X264[quality]
    if name == "libx264":
        return {"crf": str(crf), "preset": "fast"}
    if name == "libx265":
        return {"crf": str(crf + 4), "preset": "fast", "x265-params": "log-level=error"}
    if name.endswith("_nvenc"):
        return {"rc": "vbr", "cq": str(crf + 2), "b": "0", "preset": "p5"}
    if name.endswith("_amf"):
        return {"rc": "cqp", "qp_i": str(crf + 2), "qp_p": str(crf + 4), "quality": "quality"}
    if name.endswith("_qsv"):
        return {"global_quality": str(crf + 2), "preset": "medium"}
    return {}


_works = {}


def encoder_works(name, quality="good"):
    """Really tries the encoder on a tiny picture: a graphics-card encoder is listed even on computers that cannot use it."""
    key = (name, quality)
    if key not in _works:
        try:
            o = av.open(io.BytesIO(), "w", format="matroska")
            s = o.add_stream(name, rate=30)
            s.width, s.height, s.pix_fmt = 640, 360, "yuv420p"
            s.options = encoder_options(name, quality)
            n = 0
            for _ in range(4):
                for p in s.encode(av.VideoFrame.from_ndarray(np.full((360, 640, 3), 90, np.uint8), format="bgr24")):
                    o.mux(p)
                    n += 1
            for p in s.encode():
                o.mux(p)
                n += 1
            o.close()
            _works[key] = n > 0
        except Exception:
            _works[key] = False
    return _works[key]


def choose_encoder(codec, hardware, quality="good"):
    for name in encoder_choices(codec, hardware):
        if name in av.codecs_available and (name.startswith("lib") or encoder_works(name, quality)):
            return name
    return "libx264" if codec == "h264" else "libx265"


# ------------------------------------------------------------------------------------ the render
def render(job, progress=None, cancel=None):
    """Writes job.dst. progress(done_frames, total_frames, seconds_left_or_None). Returns (frames_written, encoder_name)."""
    info = probe(job.src)
    pl = plan(info, job)
    device.use(job.device)
    container = "matroska" if str(job.dst).lower().endswith(".mkv") else "mp4"
    enc_name = choose_encoder(job.codec, job.hardware, job.quality)
    out_fps = pl.out_fps
    f_out = float(out_fps)
    t_begin = float(job.start)
    t_stop = t_begin + job.limit if job.limit else None
    use_ai_frames = pl.ai_frames
    tmp = str(job.dst) + ".part." + ("mkv" if container == "matroska" else "mp4")
    inp = av.open(str(job.src))
    out = av.open(tmp, "w", format=container)
    st = {"n": 0, "t0": time.time(), "matrix": Colorspace.ITU709, "range": ColorRange.MPEG, "tagged": False, "up_key": None, "up": None}
    total = pl.out_frames or 1
    try:
        vs = inp.streams.video[0]
        vs.thread_type = "AUTO"
        ain = inp.streams.audio[0] if inp.streams.audio else None
        aout = resampler = None
        a_off = 0
        if ain is not None:
            copy_ok = container == "matroska" or ain.codec_context.name in COPY_AUDIO_MP4
            if copy_ok:
                aout = out.add_stream_from_template(ain)
            else:
                aout = out.add_stream("aac", rate=ain.codec_context.sample_rate or 44100)
                lay = ain.codec_context.layout.name if ain.codec_context.layout else "stereo"
                resampler = av.AudioResampler(format="fltp", layout=lay, rate=aout.codec_context.sample_rate)
            if t_begin > 0:
                a_off = int(t_begin / float(ain.time_base))
        venc = out.add_stream(enc_name, rate=out_fps)
        venc.width, venc.height, venc.pix_fmt = pl.out_w, pl.out_h, "yuv420p"
        venc.options = encoder_options(enc_name, job.quality)
        if enc_name.endswith(("265", "hevc_nvenc", "hevc_amf", "hevc_qsv")) and container == "mp4":
            try:
                venc.codec_context.codec_tag = "hvc1"
            except Exception:
                pass

        def finish_picture(img):
            """Bigger (AI) or just resized to the final size."""
            if pl.ai_enlarge:
                img = enlarge.enlarge(img, min(4.0, pl.scale), job.model, None, cancel)
            if img.shape[1] != pl.out_w or img.shape[0] != pl.out_h:
                img = cv2.resize(img, (pl.out_w, pl.out_h), interpolation=cv2.INTER_AREA if img.shape[1] > pl.out_w else cv2.INTER_CUBIC)
            return img

        # ---- three stages that work at the same time: [decode + timeline] -> [AI] -> [encode + write]
        mux_lock = threading.Lock()                       # the file writer is not thread-safe
        stop = threading.Event()
        errors = []
        q_ai = queue.Queue(maxsize=PIPE_DEPTH)
        q_enc = queue.Queue(maxsize=PIPE_DEPTH)

        def put(q, item):
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return
                except queue.Full:
                    pass
            raise errors[0] if errors else Cancelled()

        def get(q):
            while True:
                try:
                    return q.get(timeout=0.2)
                except queue.Empty:
                    if stop.is_set():
                        raise errors[0] if errors else Cancelled()

        def ai_stage():
            last_in = last_out = None
            while True:
                item = get(q_ai)
                if item is None:
                    put(q_enc, None)
                    return
                kind, a, b, u, m, r = item
                if cancel and cancel():
                    raise Cancelled()
                if kind == "real":
                    if last_in is not a:                    # the same real picture used again (e.g. a held last picture): enlarge it only once
                        last_in, last_out = a, finish_picture(a)
                    img = last_out
                else:
                    img = finish_picture(interpolate(a, b, u))
                put(q_enc, (img, m, r))

        def enc_stage():
            while True:
                item = get(q_enc)
                if item is None:
                    return
                img, m, r = item
                if cancel and cancel():
                    raise Cancelled()
                if not st["tagged"]:
                    cc = venc.codec_context
                    cc.colorspace = 1 if m == Colorspace.ITU709 else 6
                    cc.color_range = 2 if r == ColorRange.JPEG else 1
                    st["tagged"] = True
                f = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24").reformat(format="yuv420p", dst_colorspace=m, dst_color_range=r)
                f.pts = st["n"]
                f.time_base = 1 / out_fps
                pk = venc.encode(f)
                with mux_lock:
                    for p in pk:
                        out.mux(p)
                st["n"] += 1
                now = time.time()
                if st["n"] == 1:
                    st["t_first"] = now                    # the first picture includes start-up work (loading the AI): not counted in the speed
                if progress:
                    eta = (now - st["t_first"]) / (st["n"] - 1) * (total - st["n"]) if st["n"] >= 3 else None
                    progress(min(st["n"], total), total, eta)

        def guard(fn):
            def go():
                try:
                    fn()
                except BaseException as e:
                    errors.append(e)
                    stop.set()
            return go

        workers = [threading.Thread(target=guard(ai_stage), daemon=True), threading.Thread(target=guard(enc_stage), daemon=True)]

        def check():
            if errors:
                raise errors[0]
            if cancel and cancel():
                raise Cancelled()

        sched = {"n": 0}

        def submit(desc):
            check()
            kind, a, b, u = desc
            put(q_ai, (kind, a, b, u, st["matrix"], st["range"]))
            sched["n"] += 1

        def T(j):
            return t_begin + j / f_out

        def pick(prev, cur, t):
            """The picture for time t, which lies between the real pictures prev=(tp, a) and cur=(tc, b)."""
            tp, a = prev
            tc, b = cur
            u = (t - tp) / max(tc - tp, 1e-9)
            if u <= SNAP:
                return ("real", a, None, 0.0)
            if u >= 1 - SNAP:
                return ("real", b, None, 0.0)
            if not use_ai_frames:
                return ("real", a if u < 0.5 else b, None, 0.0)         # lowering or keeping the rate: just take the nearest real picture
            if is_cut(a, b):
                return ("real", a if u < 0.5 else b, None, 0.0)         # a scene cut: hold, never morph two different shots
            return ("mix", a, b, u)                                      # the AI makes this one

        prev = None
        last_t = None
        done = False
        if t_begin > 0:
            try:
                inp.seek(int(max(0.0, t_begin - 2.0) * av.time_base))
            except Exception:
                pass
        streams = [vs] + ([ain] if ain is not None else [])
        idx = 0
        for w in workers:
            w.start()
        for packet in inp.demux(*streams):
            if packet.stream is not vs:
                if aout is None or packet.dts is None:
                    continue
                pt = float(packet.pts * ain.time_base) if packet.pts is not None else 0.0
                if pt < t_begin - 0.02 or (t_stop and pt >= t_stop):
                    continue
                if resampler is None:
                    packet.pts -= a_off
                    packet.dts -= a_off
                    packet.stream = aout
                    with mux_lock:
                        out.mux(packet)
                else:
                    for af in packet.decode():
                        af.pts = None
                        for rf in resampler.resample(af):
                            for p in aout.encode(rf):
                                with mux_lock:
                                    out.mux(p)
                continue
            for fr in packet.decode():
                t = float(fr.pts * vs.time_base) if fr.pts is not None else idx / info.fps
                idx += 1
                arr, st["matrix"], st["range"] = to_bgr(fr)
                cur = (t, rotate(arr, getattr(fr, "rotation", 0)))
                if prev is None:
                    prev = cur
                    last_t = t
                    if t >= T(0) - 1e-6 and t_begin <= 0:
                        pass
                    continue
                if cur[0] <= prev[0]:
                    continue
                if cur[0] < t_begin:                           # frames before the wanted start: only remember the latest
                    prev = cur
                    continue
                j = sched["n"]
                while T(j) < cur[0] - 1e-6 and (t_stop is None or T(j) < t_stop - 1e-9):
                    submit(pick(prev, cur, T(j)))
                    j = sched["n"]
                prev = cur
                last_t = cur[0]
                if t_stop is not None and T(sched["n"]) >= t_stop - 1e-9:
                    done = True
                    break
            if done:
                break
        if prev is not None:                                    # the tail: hold the last real picture for one more picture length
            end = (last_t or 0) + 1.0 / max(info.fps, 1e-6)
            while T(sched["n"]) < end - 1e-6 and (t_stop is None or T(sched["n"]) < t_stop - 1e-9):
                submit(("real", prev[1], None, 0.0))
        put(q_ai, None)                                         # no more pictures: let the AI and encoder stages finish
        for w in workers:
            w.join()
        check()
        for p in venc.encode():
            out.mux(p)
        if resampler is not None:
            for rf in resampler.resample(None) or []:
                for p in aout.encode(rf):
                    out.mux(p)
            for p in aout.encode():
                out.mux(p)
        out.close()
        inp.close()
        os.replace(tmp, job.dst)
        return st["n"], enc_name
    except BaseException:
        try:
            stop.set()
            for w in workers:
                if w.is_alive():
                    w.join(timeout=10)
        except NameError:
            pass
        for c in (out, inp):
            try:
                c.close()
            except Exception:
                pass
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def sample_frame(src, seconds=0.0):
    with av.open(str(src)) as c:
        vs = c.streams.video[0]
        if seconds > 0:
            try:
                c.seek(int(seconds / vs.time_base), stream=vs)
            except Exception:
                pass
        for fr in c.decode(vs):
            return rotate(to_bgr(fr)[0], getattr(fr, "rotation", 0))
    raise ValueError("Could not read a picture from this file.")
