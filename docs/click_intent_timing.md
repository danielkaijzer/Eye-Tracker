# Click-intent timing: platform and sync notes

Notes from a 2026-12-15 planning discussion. Nothing here is measured on the rig
yet: treat every number as *unverified* (from vendor specs, driver behavior, or
typical values) until the flash sync test confirms it on our hardware.

## Research goal

Classify intent to click (yes/no) from gaze in the window before a mouse click.
Pre-click gaze features span ~150–400 ms, so what matters most is aligning each
click with the eye stream. A constant click↔eye offset is tolerable (it can be
measured and subtracted); **jitter** is what hurts, because it smears features
across frames.

## Why research capture stays on Linux

- macOS's UVC driver discards the camera's PTS/SCR. AVFoundation and OpenCV only
  give host-arrival time, which includes USB transfer and scheduling jitter.
- libuvc on macOS can read PTS/SCR but needs `sudo` and exclusive device access,
  so OpenCV can't capture from the same camera (OpenCV decode/display is still
  fine). GUIs running as root misbehave, so it would mean a separate root capture
  process feeding the app over shared memory.
- libuvc on macOS has a history of breaking across OS updates.

See also the 2026-09 Linux decision in `docs/findings.md` (Timing and sync).

## Direction

1. Finish and merge `timestamping` (PR #39) on Linux first.
2. Longer term, support two setups:
   - **Linux-only:** the Jetson does everything (cameras, stimulus, mouse).
   - **Hybrid:** the Jetson owns the cameras and records with hardware
     timestamps; a Mac is the front end/viewer over a cable (USB-C Ethernet).
     WiFi only for setup, never for timing. This revisits the 2026-09-24
     "no streaming to another machine" decision, so it needs the sync below.

## Hybrid sync options (Mac ↔ Jetson)

| Method | Expected accuracy | Notes |
| --- | --- | --- |
| chrony / LSL over the cable | ~0.1–0.5 ms | macOS has no hardware PTP |
| Microcontroller pulse into a Jetson GPIO | ~10 µs | e.g. pulse on each Mac-side event |
| Photodiode on the display | display onset | for stimulus-onset timing |

- Timestamp Mac clicks with `NSEvent.timestamp`, not when the app handles them.
- Log the measured clock offset (and its uncertainty) in the session's
  `metadata.json`.

## Mouse

- The MX Master 3S polls at 125 Hz over its receiver: up to 8 ms of click-time
  jitter. Bluetooth is worse.
- Use a wired 1000 Hz mouse for research runs (≤1 ms).
- Options that put the click on the Jetson's clock directly: plug the mouse into
  the Jetson (evdev events, see `TODO.md`), or wire the mouse switch to a Jetson
  GPIO.

## Display lag

HDMI lag (~5–20 ms) plus up to one refresh doesn't matter for click↔gaze
alignment, since both are measured on the user's side of the screen. For
features keyed to stimulus onset, detect screen changes in the scene camera (or
use a photodiode) instead of trusting the render time.

## Validation

Validate any capture/sync path with the flash sync test before collecting data on
it (→ `docs/timestamping.md` on `timestamping`).
