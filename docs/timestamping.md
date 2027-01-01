# Frame timestamps (Linux)

Every eye and scene frame carries a capture timestamp on the host monotonic
clock (`CameraSource.last_timestamp`, same clock as `time.monotonic()`). The
timestamps are logged per calibration sample as `eye_frame_ts` /
`scene_frame_ts` (see `dataset_format.md`). This page covers where they come
from, what they mean, and how well they line up.

## Setup

The `uvcvideo` driver needs two settings, which the Jetson rig has in
`/etc/modprobe.d/uvcvideo.conf`:

```
options uvcvideo nodrop=1 hwtimestamps=0
```

Reload the driver after changing them: `sudo modprobe -r uvcvideo && sudo modprobe uvcvideo`,
with nothing using the cameras. At open, each camera prints
`[timestamps] cam N: camera clock (UVC PTS/SCR via /dev/videoM)`. If the setup
is wrong, it prints a warning and falls back to host arrival times.

Check: `python -m scripts.extras.probe_uvc_timestamps --seconds 30`.

## How it works (`cameras/uvc_meta.py`, `cameras/uvc_clock.py`)

UVC cameras put two clock fields in the header of each USB packet:

- **PTS**: the device clock (STC, nominally 15 MHz on both rig cams) at a fixed
  point in the frame.
- **SCR**: a device-clock sample, plus what the device claims is the USB bus
  frame number (SOF).

The kernel exposes these raw headers on each camera's second `/dev/video`
node, the metadata node. For every header, the kernel also records the host
time at which it processed that USB packet. `UvcTimestamper` reads the
metadata node. `DeviceClock` fits device clock to host time along the *lower
envelope* of those (SCR, host time) pairs, over a sliding 10 s window. Host
processing only ever adds delay, so the earliest arrivals trace the true
mapping. Each frame's PTS is then converted through the fit. The video frame
and its metadata are paired by V4L2 buffer timestamp: with `hwtimestamps=0`
the kernel copies the same value into both.

Why each setting is needed:

- **`nodrop=1`**: both cams put a fresh SCR in nearly every packet, so every
  frame overflows the kernel's fixed 1 KiB metadata buffer after 46 headers.
  With `nodrop=0` (the default) the driver silently discards every such buffer,
  and the node looks empty.
- **`hwtimestamps=0`**: the kernel's own PTS conversion is broken for the eye
  cam. It converts through the SOF in SCR, but the eye cam's bridge chip
  reports a free-running counter there (~1003 ticks/s, not the bus's 1000).
  Converted that way, the eye timestamps drifted ~2600 ppm and jumped by
  100-250 ms. Newer kernels (6.8+) have a quirk for cameras like this. The
  Jetson runs 5.15, so we convert in userspace and ignore the device SOF.

Measured on the rig:

| | Device clock | Fit residual | Frame period (std) | Drift vs host |
|---|---|---|---|---|
| Eye (Arducam OV9281) | 15.0014 MHz (+82-97 ppm) | ~0.01-0.02 ms | 9.9090 ms (0.0009) | within +/-5 ppm |
| Scene | 14.9994 MHz (-38-41 ppm) | ~0.004 ms | 33.3324 ms (0.0005) | within +/-5 ppm |

## What a timestamp means

Both cams set PTS ~0.06-0.3 ms before a frame's first USB packet. So the
timestamp marks when the camera **starts sending** the frame: after exposure,
readout and JPEG encoding. It also includes the minimum host USB processing
delay, which the envelope fit can't separate out. Both delays are fixed per
camera, but they differ between cameras. Frames paired by equal timestamps are
therefore off by a constant at a given eye exposure, plus a term for the scene
row (next section).

Clock sync alone can't remove this. The envelope fit is a one-way version of
what NTP does, and it handles clock offset and drift. The delay from light to
stamp happens inside the camera, before anything is timestamped, so it has to
be measured with light.

## Eye vs scene offset (`scripts/extras/flash_sync_test.py`)

The flash test points both cams at a flashing square and finds, for each
camera, when its timestamps say the light changed. Ten handheld runs, 30
flashes each, scene exposure 33.2 ms, corrected to the scene image's middle row:

| Eye exposure | Date | Runs | eye - scene |
|---|---|---|---|
| 8 ms | 2026-09-23 | 5 | 4.10 to 4.55 ms |
| 8 ms | 2026-12-25 | 2 | 4.61, 4.68 ms |
| 1 ms | 2026-12-25 | 3 | -0.18 to 0.19 ms |

- To pair frames by light, use `eye_frame_ts - offset` with the offset for the
  session's eye exposure (`eye_cam.exposure_ms`): **about 0 at 1 ms, 4.4 ms at
  8 ms**. Exposures in between haven't been measured, and the App does settle
  there sometimes (0.9 to 3.7 ms so far).
- **Scene rows are not simultaneous.** The scene cam has a rolling shutter that
  takes ~25 ms from the top row to the bottom one, so the top and bottom are
  ~12 ms either side of the middle. For scene row `y` (0 = top, 1 = bottom)
  compare against `scene_frame_ts + 0.025 * (y - 0.5)`. Estimates of the 25 ms
  range from 21 to 27 ms, so the correction is least certain at the edges.
- Without the row correction, the result depends on where the square sits in
  the scene image: the 8 ms runs from the two dates disagreed by ~4 ms. An
  earlier version of this page gave 4.8 ms, uncorrected.
- Repeatability is under 1 ms; absolute accuracy is not established to that
  level. On-edges and off-edges still disagree (by 10-14 ms at 1 ms exposure),
  and the offset is their average, which assumes the error is symmetric. An
  LED seen by both cams would test that (see `TODO.md`).
- Latency from flip request to camera timestamp in the 2026-09-23 runs, not
  row-corrected (includes display latency,
  which has ~2.9 ms spread from the 100 Hz refresh phase): eye 17 ms on /
  27 ms off, scene 10 ms on / 24 ms off. This is the figure to use when
  relating frames to stimulus times logged the same way, such as dot onsets.

**All runs above were at 100 fps.** The eye cam runs at 120 fps since 2026-12-25,
which may change its readout and encoding delay, so the offset needs remeasuring.
They were also at 33.2 ms scene exposure; it's 10 ms since 2026-12-25. If the scene
stamp also follows readout, that moves eye - scene by about 12 ms, so don't use the
table for newer sessions. The exposure is in each session's `metadata.json`.

The offset depends on exposure settings. Rerun the test if you change them,
or if you change cameras. A PTS taken after readout should move by half of any
exposure change relative to mid-exposure: 3.5 ms from 1 to 8 ms. We measured
~4.3 ms, so that model is roughly right but doesn't explain all of it.

## Screen pictures

`w` recordings also save the screen (`screen_recorder.py`, format in `dataset_format.md`). Each
picture's `ts` is on the same host monotonic clock, halfway between asking the X server for the
screen and getting it, so it's off by at most half of `grab_ms`. Two things to keep in mind:

- It's when the picture was in the X server. The monitor shows it later: by scanout (up to 10 ms
  at 100 Hz, later further down the screen) plus the panel's response.
- The screen is checked every 100 ms, so a change is known to lie between `prev_ts` and `ts`,
  not exactly at `ts`.

To measure both on the rig: press `w`, then run `python -m scripts.extras.check_screen_sync` in
another terminal. It also reports lost camera frames. Not run on the rig yet.

## Eye exposure is locked per session

The camera's own auto exposure keeps changing exposure mid-recording and never
reports what it picked; in auto mode the control just keeps the last manual
value. So the App opens the eye cam in **manual** mode and, with
`config.EYE_EXPOSURE = None`, runs a one-shot software AE at startup
(`cameras/exposure_settle.py`). It steps the manual exposure until the eye
image median reaches `EYE_EXPOSURE_TARGET_MEDIAN` (96, what the camera's AE
picked on the eye in good sessions), then leaves it. This takes under a second.
After that it changes only on request: `e` re-settles, `,` / `.` step it. It
never changes during a calibration. The value is recorded per session
(`eye_cam.exposure_ms` in `metadata.json`). Settle with the headset on: on
anything else, the target won't match the eye.

## Why not macOS

*Unverified:* from vendor docs and driver behavior, not tested on our cameras.

- Its UVC driver discards the camera's PTS/SCR. AVFoundation and OpenCV only give
  host-arrival time, which includes USB transfer and scheduling jitter.
- libuvc can read PTS/SCR there, but needs `sudo` and exclusive device access, so
  OpenCV can't capture from the same camera. GUIs running as root misbehave, so it
  would take a separate root capture process feeding the App over shared memory.
- libuvc on macOS has a history of breaking across OS updates.

## Known issues

- With `nodrop=1`, uvcvideo also delivers video frames it flags as corrupt.
  One flash run (cameras handheld, cables moving) produced 3 truncated MJPEG
  frames (`Corrupt JPEG data: premature end of data segment`). 2 minutes of
  stationary streaming produced none in 15,662 frames. The flash analysis
  ignores single-frame glitches. The App does not yet reject corrupt frames
  (see `TODO.md`).
- The eye cam resets on USB when cables are moved or long passive extensions
  are used (see `TODO.md`). A reset restarts the device clock; the fit detects
  the jump and starts over.
