# UVC camera control cheat sheet (macOS)

Quick reference for driving the rig's cameras with **uvc-util** from the command
line, independent of the app. OpenCV/AVFoundation can't set exposure on macOS, so
this is the only working path. On Linux, use `v4l2-ctl` instead.

## Setup

The binary lives at `/opt/homebrew/bin/uvc-util` (on PATH). Every command selects
a camera by its USB **vendor:product** id (stable across replug, unlike the index):

```bash
B=/opt/homebrew/bin/uvc-util
SCENE="--select-by-vendor-and-product-id=0x0bda:0xd565"   # Realtek bridge / OV5640
EYE="--select-by-vendor-and-product-id=0x0c45:0x6366"     # Arducam OV9281 (was Sonix GC0308)
```

List what's connected / what a camera supports:

```bash
$B -d                       # list all UVC devices with their vendor:product ids
$B $SCENE -c                # list controls this camera implements
$B $SCENE -S exposure-time-abs   # show range/default for one control
$B $SCENE -S '*'            # show range/default for ALL controls
```

> **Heads-up:** `-s` (set) returns success even when the camera silently ignores
> or clamps the write. Always confirm with `-g` (get).

---

## Scene camera (`0x0bda:0xd565`)

This is the one that matters for ArUco. **`exposure-time-abs` is the real lever**
(it drives sensor integration time); `gain` only scales output luminance and adds
noise. This module is **manual-only** — it accepts no auto-exposure mode.

| Control | Range | Default | What it does |
|---|---|---|---|
| `exposure-time-abs` | 1–10000 | ~332 | sensor integration time — **the lever** |
| `gain` | 0–128 | 64 | output luminance + noise |
| `auto-exposure-mode` | 1 only | — | manual-only; auto writes revert to 1 |

```bash
# Read current state
$B $SCENE -g exposure-time-abs
$B $SCENE -g gain

# Make sure it's in manual (required for exposure-time to take effect)
$B $SCENE -s auto-exposure-mode=1

# Set exposure time (lower = darker/sharper, higher = brighter/more motion blur)
$B $SCENE -s exposure-time-abs=400

# Reset gain to a sane value (it persists wherever you last left it — the app
# doesn't touch it). 64 is the device default; lower = darker + less noise.
$B $SCENE -s gain=64
```

**Fixing blown-out ArUco markers** (the original problem): markers blow out when
exposure is too high. Drop `exposure-time-abs` until the white quiet-zone stops
clipping, keep `gain` moderate (lower = cleaner edges for detection):

```bash
$B $SCENE -s auto-exposure-mode=1
$B $SCENE -s gain=32
$B $SCENE -s exposure-time-abs=250   # tune down until markers are crisp, not glowing
```

---

## Eye camera (`0x0c45:0x6366`)

The eye cam is now the **Arducam OV9281** (serial UC762). It reuses the old Sonix
GC0308 module's VID:PID, so `$EYE` selects whichever one is plugged in. Unlike
the Sonix, the OV9281 implements the full UVC exposure set: `exposure-time-abs`
(units of 100 µs, range 1–5000, default 157), `auto-exposure-mode` (default 8 =
aperture priority) and `gain`, all read-back verified.

```bash
$B $EYE -s auto-exposure-mode=1        # manual
$B $EYE -s exposure-time-abs=50        # 5 ms
$B $EYE -g exposure-time-abs
```

(The retired Sonix module ran its auto-exposure internally and ignored these
writes; only `gain` had any effect.)

---

## In-app hotkeys

The app sets `exposure-time-abs` live on both cameras. The eye cam is settled once at
startup, then held (→ `docs/timestamping.md`):

| Key | Action |
|---|---|
| `[` / `]` | scene cam darker / brighter — **fine** step (~10 units) |
| `{` / `}` | scene cam darker / brighter — **coarse** step (~500 units) |
| `,` / `.` | eye cam darker / brighter (0.5 ms; not during calibration) |
| `e` | eye cam: settle again |

On-screen readout shows e.g. `scene:exp 400`.
