"""Command line:
  python -m frameforge in1.mp4 in2.mp4 -o out_folder --height 1080 --fps 60 --codec h265
  python -m frameforge in.mp4 --fps 60 --start 30 --seconds 4        (a quick test of the settings)
"""
import argparse
import os
import sys

import av

from . import device, enlarge, models, render

MODEL_KEYS = [m.key for m in models.ENLARGERS]


def out_name(src, outdir, tag, ext, taken=()):
    base = os.path.splitext(os.path.basename(src))[0]
    p = os.path.join(outdir, f"{base}_{tag}.{ext}")
    n = 2
    while os.path.exists(p) or p in taken:
        p = os.path.join(outdir, f"{base}_{tag}_{n}.{ext}")
        n += 1
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(prog="frameforge", description="Make videos bigger and sharper and raise their frame rate.")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--device", default="auto", choices=device.KINDS, help="where the AI runs: auto, nvidia (CUDA), amd (DirectX 12 / ROCm), cpu")
    ap.add_argument("--check-gpu", action="store_true", help="test the graphics card(s), print a report and exit")
    ap.add_argument("-o", "--outdir", default=None, help="folder for the new videos (default: next to each original)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--height", type=int, help="output height in pixels, e.g. 1080 or 2160")
    g.add_argument("--scale", type=float, default=1.0, help="or a factor from 1 to 4")
    f = ap.add_mutually_exclusive_group()
    f.add_argument("--fps", type=float, help="output frame rate, e.g. 60")
    f.add_argument("--fps-factor", type=float, default=1.0, help="or times the original rate, e.g. 2")
    ap.add_argument("--model", default="general", choices=MODEL_KEYS)
    ap.add_argument("--codec", default="h264", choices=["h264", "h265"])
    ap.add_argument("--cpu-encoder", action="store_true", help="do not try a graphics-card video encoder")
    ap.add_argument("--quality", default="good", choices=["high", "good", "small"])
    ap.add_argument("--container", default="mp4", choices=["mp4", "mkv"])
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=None, help="only render this many seconds (to test the settings)")
    a = ap.parse_args(argv)
    if a.check_gpu:
        b, lines = device.test_cards(a.device)
        print("\n".join(device.diagnose() + [""] + lines))
        return 0 if b.is_gpu or a.device == "cpu" else 1
    if not a.files:
        ap.error("give at least one video file (or use --check-gpu)")
    taken = []
    try:
        for src in a.files:
            if not os.path.exists(src):
                print("Not found:", src, file=sys.stderr)
                return 2
            outdir = a.outdir or os.path.dirname(os.path.abspath(src))
            os.makedirs(outdir, exist_ok=True)
            dst = out_name(src, outdir, "ff" + ("_try" if a.seconds else ""), a.container, taken)
            taken.append(dst)
            job = render.Job(src, dst, height=a.height, scale=a.scale, model=a.model, fps=a.fps, fps_factor=a.fps_factor, codec=a.codec,
                             hardware=not a.cpu_encoder, quality=a.quality, start=a.start, limit=a.seconds, device=a.device)
            device.use(a.device)
            print(f"AI runs on: {device.current().describe()}")
            n, enc = render.render(job, lambda d, t, eta: print(f"\r{os.path.basename(src)}: {d}/{t} pictures" + (f", about {eta / 60:.1f} min left" if eta else "") + "   ", end="", flush=True))
            print(f"\nSaved {dst} ({n} pictures, encoder {enc})")
            for note in device.pop_notes():
                print("Note:", note)
    except (enlarge.TooBig, ValueError, FileNotFoundError, av.error.FFmpegError) as e:
        print("\nError:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
