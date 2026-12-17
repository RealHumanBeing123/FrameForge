# FrameForge

A **video upscaler and smoother**. Make a video bigger and sharper with AI, and make its motion smoother by raising the frame rate (30 to 60 or 120 frames per second) in the final render. It works on a whole list of videos at once. Everything runs on your own computer: nothing is uploaded, no account, no watermark, and the AI models are already inside the folder.

## About "something like DLSS"

NVIDIA's DLSS only works inside games, because it needs hidden data that a game engine provides (motion vectors and depth). An ordinary video file does not contain that data, so real DLSS cannot be used on it. FrameForge uses the video equivalents instead:

- **Real-ESRGAN** enlarges and sharpens each picture (like DLSS "super resolution").
- **RIFE** invents the pictures between the real ones (like DLSS "frame generation"). It looks at two neighbouring pictures, works out how things moved, and draws the picture in the middle.

It runs on **NVIDIA graphics cards (CUDA), AMD and Intel graphics cards (DirectX 12)**, or on the processor if you have none. See "Using your graphics card" below: on the processor a long video takes many hours, on a graphics card far fewer.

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
- **Time estimate before you start**, measured on your own computer, shown in the queue. Time left while it works, and a Stop button. Stopping leaves no half-finished file.
- **Three jobs at once:** reading the video, the AI, and writing the new video run side by side, so the graphics card never waits for the video encoder.

## Install (Windows)

1. Download the zip and unzip it.
2. Double-click **`install_and_run.bat`**. The first time it sets itself up (a few minutes, needs internet once). Afterwards use **`run_frameforge.bat`**.
3. **The AI that adds frames (smoother motion) is included.** One optional extra download, `FrameForge_extra_cartoon_best.zip` (the best cartoon model, 18 MB, too big for the main zip): unzip it **into the same place as FrameForge** and say yes when Windows asks to merge the folders. Without it the program works and just hides that one model. If the frame-rate choices are ever missing, the file `frameforge/data/rife-v4.25.onnx` is missing.
4. **Graphics card (strongly recommended for long videos):** see the next section. Optional: `build_exe.bat` makes a normal `FrameForge.exe` (the graphics-card parts are meant for the normal `run_frameforge.bat` way of running).

Command line: `python -m frameforge a.mp4 b.mkv -o out --height 1080 --fps 60 --codec h265 --seconds 4 --start 10 --device auto` (device: `auto`, `nvidia`, `amd`, `cpu`). `python -m frameforge --check-gpu` tests your graphics card and prints a report.

## Using your graphics card (NVIDIA, AMD, Intel)

On a processor, enlarging is slow: a 20-minute 480p video made 1080p took about 45 hours on one computer. The AI is a big pile of arithmetic that graphics cards do tens of times faster than a processor, so this is where the time is won.

Run **one** of these once (after `install_and_run.bat`), then start FrameForge as usual:

| Your card | Run | Notes |
|---|---|---|
| NVIDIA GeForce GTX 10 series and newer, RTX 20 / 30 / 40, Quadro (older cards may not work) | `install_gpu_nvidia.bat` | Uses CUDA 12. About 1.2 GB download. Needs a recent NVIDIA driver (nvidia.com/drivers). |
| NVIDIA GeForce RTX 50 series, or the newest driver | `install_gpu_nvidia_new.bat` | Uses CUDA 13. Needs a GTX 16 / RTX 20 series card or newer and a driver of about version 580 or newer. Try this if the first one says your card did not work. |
| AMD Radeon, Intel Arc / Iris | `install_gpu_amd.bat` | Uses DirectX 12 (DirectML). Small download. Also works on NVIDIA cards, a bit slower than CUDA. |
| Go back | `use_processor_only.bat` | Removes graphics-card support. |

Then in FrameForge, under **Speed: where the AI runs**, leave it on *Automatic* and press **Test my graphics card**. It starts the AI on every card it finds, measures the speed against your processor, and tells you plainly what it chose or what is missing. The queue then shows a time estimate for each video.

What happens behind the scenes:
- A card is only used after the AI really ran on it. If it silently fell back to the processor, or is not clearly faster in *Automatic* mode, the processor is used and you are told.
- **Half-precision mode** (about twice as fast on most modern cards) is used only if, on *your* card, the pictures come out the same as in full precision (checked per AI model) and it is really faster. The frame-adding AI always stays in full precision.
- If the card runs out of memory, the AI works on smaller pieces and starts the picture again. If it stops with any other error, the rest of the video is finished on the processor, with a note.
- The video **encoder** is separate: "Use the graphics card's video encoder" (NVENC / AMF / Quick Sync) speeds up the last step. If the AI is on the card and the processor encodes, the encoder can become the limit; leave that box ticked.
- On a laptop with two graphics chips, the test tries each and picks the faster one.

My expectation (not a measurement): moving the enlarging from a processor to a mid-range card makes it roughly 10 to 50 times faster, so the 45-hour example should drop to a few hours or less, with the video encoder as the next limit. Your own "Test my graphics card" numbers are the real answer.

## How well does it work? (measured)

All numbers come from generated test clips made by sliding a window across real photos, so the true answer was known. They are steady camera pans, not filmed footage. Nothing was tested on Windows.

**Raising the frame rate, checked against the truth.** A 120 fps pan was reduced to 24 fps, then FrameForge made 60 fps from it, and the result was compared with the real 60 fps pictures (higher dB = closer):

| Speed of the pan | FrameForge (RIFE) | Cross-fade | Repeat pictures |
|---|---|---|---|
| slow (120 px/s) | 34.8 dB | 36.6 dB | 35.3 dB |
| fast (360 px/s) | **34.6 dB** | 32.0 dB | 31.0 dB |

Plainly: **for slow motion there is no measurable gain** (all methods are about equal, and the video compression noise is the limit). The AI wins when things move quickly, by roughly 2.6 to 3.6 dB, and it looks like real motion instead of ghosting or stutter. Hidden-picture rebuilding tests (see SharpUp, same models): 48.3 / 44.5 / 39.5 dB for small / medium / large motion against 32.8 / 26.7 / 26.3 dB for blending.

**Bigger and sharper (4x)** (same models as SharpUp, measured there): edges become crisper (edge sharpness 0.74 against 0.59 for ordinary enlarging, real photo = 1.00), but pixel-matching (PSNR) is about 1 dB lower than ordinary enlarging on clean pictures. It looks better because it draws plausible sharp detail; it does not recover detail that is not there.

**Checked by automatic tests (47):** output length and picture count for same-rate, 2x, 24 to 60, and 60 to 30; "keep the frame rate" never calls the AI; scene cuts are held; test piece starts where asked and the sound matches; H.265 is tagged for Apple players; MKV keeps Opus sound; colours do not shift (a wrong matrix would fail the test); phone rotation; changing-frame-rate source gets a steady output; Stop leaves no partial file; the window shows before / after, rejects junk files, and runs a queue of two videos.

**Speed (slow 2-core cloud computer, no graphics card; your PC is probably faster)**

| Job | Time |
|---|---|
| Enlarge one 480 x 270 picture, balanced / cartoon-fast | about 2.9 / 1.6 seconds |
| Cartoon-best model | about 5 times slower than balanced |
| In-between picture at 960 x 576 / 1920 x 1152 | about 1.3 / 5 seconds |

**Enlarging a long video on a processor takes hours.** A one-minute 30 fps clip is 1,800 pictures, and doubling the frame rate adds 1,800 more AI pictures. That is why the test piece is on by default. Frame-rate-only jobs (no enlarging) are much quicker.

## Limits (honest list)

- **It is not DLSS** (see the top). The graphics-card support (CUDA, DirectML) is **untested on real hardware**: the computer I built this on has no graphics card. See the list below for what I could and could not check.
- **It invents detail.** Faces can look a little plastic, small text can warp, repeating textures can get odd patterns. Always look at the before / after.
- RIFE struggles with very fast, tiny or see-through things (spinning fans, rain, flickering lights): expect smearing there.
- Output: at most 4x enlarging and 240 fps; MP4 or MKV. Only the first sound track is kept (extra tracks and subtitles are dropped).
- HDR / 10-bit videos are converted to ordinary 8-bit colour and can look washed out (the window warns you).
- **Not tested:** any real graphics card (NVIDIA CUDA, AMD / Intel DirectML, MIGraphX / ROCm on Linux), Windows, the `.exe` build, the graphics-card video encoders (NVENC, AMF, Quick Sync: only the fall-back to the processor was tested), real phone or camera footage, real HDR files, and very long videos.
- **What I did test for the graphics card, using stand-in cards that run the real AI on the processor but pretend to be a card:** choosing the fastest card, rejecting a card that silently falls back, accepting half precision only when the pictures match and it is faster, running out of memory (smaller pieces, same picture), a card that crashes mid-video (finished on the processor, same picture), the report and the time estimates, and the three overlapping stages (errors in any stage stop cleanly, nothing hangs). I also checked on Windows (Python 3.12) with pip that the three installers resolve to existing packages. What I could not check is whether CUDA / DirectML really start on your machine and how fast they are: that is what the test button is for.
- The installers pin ONNX Runtime 1.23.2 (CUDA 12) or 1.32.0 (CUDA 13) because the newest version needs CUDA 13, which many cards and drivers cannot use.

## Files

`frameforge/render.py` the engine (timeline, encoders, sound, the three overlapping stages) · `device.py` graphics-card choice, tests and fall-backs · `enlarge.py` AI enlarging · `models.py` the AI files · `ui.py` window · `cli.py` command line · `tests/` (47 automatic tests: `python -m pytest`).

Licence: MIT; models and libraries: see NOTICE.md.
