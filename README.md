# FrameForge

A **video upscaler and smoother**. Make a video bigger and sharper with AI, and make its motion smoother by raising the frame rate (30 to 60 or 120 frames per second) in the final render. It works on a whole list of videos at once. Everything runs on your own computer: nothing is uploaded, no account, no watermark, and the AI models are already inside the folder.

## About "something like DLSS"

NVIDIA's DLSS only works inside games, because it needs hidden data that a game engine provides (motion vectors and depth). An ordinary video file does not contain that data, so real DLSS cannot be used on it. FrameForge uses the video equivalents instead:

- **Real-ESRGAN** enlarges and sharpens each picture (like DLSS "super resolution").
- **RIFE** invents the pictures between the real ones (like DLSS "frame generation"). It looks at two neighbouring pictures, works out how things moved, and draws the picture in the middle.

It does not need an NVIDIA card. It runs on the processor, so it is slow but works everywhere (see Limits).

<img width="938" height="606" alt="ff3" src="https://github.com/user-attachments/assets/88612a00-09ed-432c-9f7e-e7fcd61997d0" />
Note: This is the video used as an example in [SayScript.](https://github.com/RealHumanBeing123/SayScript)

## What it does

- **A queue.** Add many videos (or drop them on the window), choose one set of settings, press Start. They are made one after another.
- **Size:** keep, 2x / 3x / 4x, or a target height of 720, 1080, 1440 or 2160. It never enlarges more than 4x, and a smaller target is just a resize (no AI, so it is fast).
- **Frame rate:** keep, 2x / 3x / 4x, or a fixed 24 to 144. Odd ratios such as 24 to 60 work: every output picture is placed at its correct moment in time. Lowering the rate (60 to 30) just picks the nearest real picture and needs no AI.
- **Scene cuts** are detected and held, so one shot never melts into the next.
- **Final render options:** H.264 (plays everywhere) or H.265 (smaller files), three quality levels, MP4 or MKV. It tries your graphics card's video encoder (NVIDIA / AMD / Intel) and quietly uses the processor if that does not work.
- **Test piece:** "Only make a short test piece" is on by default (4 seconds starting at 10 s) so you can check the settings in a minute instead of waiting hours. A before / after slider shows one picture of your own video.
- Sound is kept (copied when possible, turned into AAC when it must be). Phone videos with a "turned sideways" flag come out the right way up. Colours are carried over correctly for HD (BT.709) and old SD (BT.601) video.
- Shows time left and has a Stop button. Stopping leaves no half-finished file.

## Install (Windows)

1. Download the zip and unzip it.
2. Double-click **`install_and_run.bat`**. The first time it sets itself up (a few minutes, needs internet once). Afterwards use **`run_frameforge.bat`**.
3. **Two optional extra downloads** (too big for the main zip): `FrameForge_extra_smoother.zip` (the AI that adds frames, 23 MB) and `FrameForge_extra_cartoon_best.zip` (the best cartoon model, 18 MB). Unzip each **into the same place as FrameForge** and say yes when Windows asks to merge the folders. **Without the smoother download the frame-rate choices are hidden** (you can still upscale).
4. Optional: `build_exe.bat` makes a normal `FrameForge.exe`; `enable_graphics_card.bat` tries to use your graphics card for the AI (see Limits).

Command line: `python -m frameforge a.mp4 b.mkv -o out --height 1080 --fps 60 --codec h265 --seconds 4 --start 10`

## How well does it work? (measured)

All numbers come from generated test clips made by sliding a window across real photos, so the true answer was known. They are steady camera pans, not filmed footage. Nothing was tested on Windows.

**Raising the frame rate, checked against the truth.** A 120 fps pan was reduced to 24 fps, then FrameForge made 60 fps from it, and the result was compared with the real 60 fps pictures (higher dB = closer):

| Speed of the pan | FrameForge (RIFE) | Cross-fade | Repeat pictures |
|---|---|---|---|
| slow (120 px/s) | 34.8 dB | 36.6 dB | 35.3 dB |
| fast (360 px/s) | **34.6 dB** | 32.0 dB | 31.0 dB |

Plainly: **for slow motion there is no measurable gain** (all methods are about equal, and the video compression noise is the limit). The AI wins when things move quickly, by roughly 2.6 to 3.6 dB, and it looks like real motion instead of ghosting or stutter. Hidden-picture rebuilding tests (see SharpUp, same models): 48.3 / 44.5 / 39.5 dB for small / medium / large motion against 32.8 / 26.7 / 26.3 dB for blending.

**Bigger and sharper (4x)** (same models as SharpUp, measured there): edges become crisper (edge sharpness 0.74 against 0.59 for ordinary enlarging, real photo = 1.00), but pixel-matching (PSNR) is about 1 dB lower than ordinary enlarging on clean pictures. It looks better because it draws plausible sharp detail; it does not recover detail that is not there.

**Checked by automatic tests (22):** output length and picture count for same-rate, 2x, 24 to 60, and 60 to 30; "keep the frame rate" never calls the AI; scene cuts are held; test piece starts where asked and the sound matches; H.265 is tagged for Apple players; MKV keeps Opus sound; colours do not shift (a wrong matrix would fail the test); phone rotation; changing-frame-rate source gets a steady output; Stop leaves no partial file; the window shows before / after, rejects junk files, and runs a queue of two videos.

**Speed (slow 2-core cloud computer, no graphics card; your PC is probably faster)**

| Job | Time |
|---|---|
| Enlarge one 480 x 270 picture, balanced / cartoon-fast | about 2.9 / 1.6 seconds |
| Cartoon-best model | about 5 times slower than balanced |
| In-between picture at 960 x 576 / 1920 x 1152 | about 1.3 / 5 seconds |

**Enlarging a long video on a processor takes hours.** A one-minute 30 fps clip is 1,800 pictures, and doubling the frame rate adds 1,800 more AI pictures. That is why the test piece is on by default. Frame-rate-only jobs (no enlarging) are much quicker.

## Limits (honest list)

- **It is not DLSS** (see the top), and it needs no NVIDIA card, but it also gets no big graphics-card speed-up by default. The "graphics card for the AI" option (DirectML) is experimental and **untested** by me; if it fails it falls back to the processor.
- **It invents detail.** Faces can look a little plastic, small text can warp, repeating textures can get odd patterns. Always look at the before / after.
- RIFE struggles with very fast, tiny or see-through things (spinning fans, rain, flickering lights): expect smearing there.
- Output: at most 4x enlarging and 240 fps; MP4 or MKV. Only the first sound track is kept (extra tracks and subtitles are dropped).
- HDR / 10-bit videos are converted to ordinary 8-bit colour and can look washed out (the window warns you).
- **Not tested:** Windows, the `.exe` build, the graphics-card video encoders (NVENC, AMF, Quick Sync: only the fall-back to the processor was tested), DirectML, real phone or camera footage, real HDR files, and very long videos.

## Files

`frameforge/render.py` the engine (timeline, encoders, sound) · `enlarge.py` AI enlarging · `models.py` the AI files · `ui.py` window · `cli.py` command line · `tests/` (22 automatic tests: `python -m pytest`).

Licence: MIT; models and libraries: see NOTICE.md.
