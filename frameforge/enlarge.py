"""Making a picture bigger and sharper with the AI models."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from . import device, models

TILE = 256            # the AI sees the picture in square pieces of this size...
PAD = 16              # ...plus this much extra border on every side (thrown away afterwards, so no seams show)
WHOLE_PIXELS = 300_000      # pictures up to about this many pixels go through the AI in one piece (no tiles, faster)
MAX_OUTPUT_PIXELS = 120_000_000


class Cancelled(Exception):
    pass


class TooBig(Exception):
    pass


def load_picture(path):
    """Opens any common picture. Returns (bgr uint8, alpha uint8 or None)."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I", "F"):
        im = im.point(lambda v: v / 256).convert("L") if im.mode != "F" else im.convert("L")
    has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if has_alpha else "RGB")
    a = np.array(im)
    if has_alpha:
        return a[:, :, 2::-1].copy(), a[:, :, 3].copy()
    return a[:, :, ::-1].copy(), None


def output_size(w, h, scale):
    return int(round(w * scale)), int(round(h * scale))


def enlarge(bgr, scale=4, model="general", progress=None, cancel=None):
    """bgr uint8 -> bgr uint8, `scale` times bigger (any number from 1.1 to 4). progress(fraction) and cancel() are optional."""
    h, w = bgr.shape[:2]
    ow, oh = output_size(w, h, scale)
    if ow * oh > MAX_OUTPUT_PIXELS:
        raise TooBig(f"The result would be {ow} x {oh} pixels ({ow * oh / 1e6:.0f} megapixels), more than the {MAX_OUTPUT_PIXELS // 1_000_000} megapixel limit. Choose a smaller size.")
    big = _enlarge4(bgr, model, progress, cancel)
    if (big.shape[1], big.shape[0]) != (ow, oh):
        interp = cv2.INTER_AREA if ow < big.shape[1] else cv2.INTER_LANCZOS4
        big = cv2.resize(big, (ow, oh), interpolation=interp)
    return big


GPU_TILE = 512              # a graphics card is fastest with big pieces...
GPU_TILE_HEAVY = 192        # ...except for the large cartoon model, which needs much more memory per piece
GPU_WHOLE_PIXELS = 500_000


def tile_config(model):
    """(tile size, 'do the whole picture at once up to this many pixels') for the device in use."""
    if not device.current().is_gpu:
        return TILE, WHOLE_PIXELS
    heavy = model == "anime-best"
    f = device.tile_factor()
    tile = max(device.MIN_TILE, int(((GPU_TILE_HEAVY if heavy else GPU_TILE) * f) // 16 * 16))
    return tile, (0 if heavy else int(GPU_WHOLE_PIXELS * f))


def _mirror(idx, n):
    """Picture positions outside 0..n-1 are mirrored back in (like numpy's 'reflect'), on every side."""
    if n == 1:
        return np.zeros_like(idx)
    period = 2 * (n - 1)
    idx = np.abs(idx) % period
    return np.where(idx >= n, period - idx, idx)


def _enlarge4(bgr, model, progress, cancel):
    """Four times bigger, piece by piece. If a graphics card runs out of memory the pieces get smaller and it starts again."""
    for _ in range(8):
        try:
            return _enlarge4_once(bgr, model, progress, cancel)
        except device.GpuMemory:
            device.shrink_tiles()
    return _enlarge4_once(bgr, model, progress, cancel)


def _enlarge4_once(bgr, model, progress, cancel):
    h, w = bgr.shape[:2]
    TILE, WHOLE_PIXELS = tile_config(model)
    S = models.NATIVE_SCALE
    rgb = np.ascontiguousarray(bgr[:, :, ::-1]).astype(np.float32) / 255.0
    if h * w <= WHOLE_PIXELS:
        if cancel and cancel():
            raise Cancelled()
        # mirror the edges like the tile path does, so the result is the same whichever way the picture is processed
        mode = "reflect" if min(h, w) > PAD else "edge"
        padded = np.pad(rgb, ((PAD, PAD), (PAD, PAD), (0, 0)), mode=mode)
        res = models.run_enlarger(model, np.ascontiguousarray(padded.transpose(2, 0, 1)))
        res = res[:, PAD * S:(PAD + h) * S, PAD * S:(PAD + w) * S]
        if progress:
            progress(1.0)
        return (np.clip(res.transpose(1, 2, 0)[:, :, ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    out = np.zeros((h * S, w * S, 3), np.uint8)
    tiles = [(y, x) for y in range(0, h, TILE) for x in range(0, w, TILE)]
    n = len(tiles)
    side = TILE + 2 * PAD
    for i, (y, x) in enumerate(tiles):
        if cancel and cancel():
            raise Cancelled()
        y0, x0 = y - PAD, x - PAD
        # always hand the AI a piece of the same size (edges are mirrored): faster and no re-planning each time
        ys = _mirror(np.arange(y0, y0 + side), h)
        xs = _mirror(np.arange(x0, x0 + side), w)
        piece = np.ascontiguousarray(rgb[np.ix_(ys, xs)].transpose(2, 0, 1))
        res = models.run_enlarger(model, piece)                          # [3, side*S, side*S]
        th, tw = min(TILE, h - y), min(TILE, w - x)
        inner = res[:, PAD * S:(PAD + th) * S, PAD * S:(PAD + tw) * S]
        out[y * S:(y + th) * S, x * S:(x + tw) * S] = (np.clip(inner, 0, 1).transpose(1, 2, 0)[:, :, ::-1] * 255 + 0.5).astype(np.uint8)
        if progress:
            progress((i + 1) / n)
    return out


def enlarge_with_alpha(bgr, alpha, scale, model, progress=None, cancel=None):
    big = enlarge(bgr, scale, model, progress, cancel)
    if alpha is None:
        return big, None
    a = cv2.resize(alpha, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_CUBIC)
    return big, a


def save_picture(path, bgr, alpha=None, quality=95):
    ext = str(path).lower().rsplit(".", 1)[-1]
    if alpha is not None and ext in ("jpg", "jpeg"):
        raise ValueError("JPEG cannot keep see-through parts; choose PNG.")
    rgb = bgr[:, :, ::-1]
    if alpha is not None:
        im = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    else:
        im = Image.fromarray(np.ascontiguousarray(rgb), "RGB")
    if ext in ("jpg", "jpeg"):
        im.save(path, "JPEG", quality=quality, subsampling=0, optimize=True)
    elif ext == "webp":
        im.save(path, "WEBP", quality=quality)
    else:
        im.save(path, "PNG", optimize=False, compress_level=3)
