# Click intent: data, labels and timing

The timing and sync notes are from a 2026-12-15 planning discussion and not measured on
the rig: treat every number as *unverified* (from vendor specs, driver behavior, or
typical values) until the flash sync test confirms it on our hardware.

## Thesis (2026-12-27)

Pupil dynamics differ between motor intent (about to click) and passive looking, and a
model can learn the difference from the eye images themselves. There is prior work on
this; not reviewed here yet.

- **Main model:** a CNN on the raw eye frames before each moment, not on processed gaze
  points. `w` recordings keep every frame, so nothing is lost by deciding details later.
- **To compare with:** models on gaze, pupil movement, pupil size and the cursor. The
  thesis needs the image model to beat these among settled fixations, on sessions it
  never saw.
- **Watch out for light:** pupil size also follows screen and room brightness. Keep the
  lighting steady, compare clicks and non-clicks within the same activity, and check
  brightness in the scene video.
- Pupil size is slow (~0.5-1 s, *unverified* here), so also try 1-2 s windows.

## Research goal

Classify intent to click (yes/no) from gaze in the window before a mouse click.
Pre-click gaze features span ~150–400 ms, so what matters most is aligning each
click with the eye stream. A constant click↔eye offset is tolerable (it can be
measured and subtracted); **jitter** is what hurts, because it smears features
across frames.

## Data and labels (decided 2026-12-27)

- **Data:** ordinary computer use, not a custom task. Record everything with `w` and cut
  it afterwards; saving only the time around clicks would lose the "no" examples.
- **Label:** binary, straight from `clicks.csv`: does a click come shortly after this
  moment? Reading, looking around and still deciding are all "no".
  → `scripts/extras/click_windows.py`
- **Score fixations separately.** Most "no" moments are easy because the eyes are moving.
  Also compare with a model that only sees the cursor (`cursor.csv`), or it may just be
  noticing the hand.
- **Activities** should involve looking at many clickable things and clicking a few, all
  over the screen, and run on the Jetson (browser is safest):
  - Minesweeper, chess (click-to-move), poker, turn-based / strategy games, RPGs with
    click-to-move (not ones where the button is held or clicked constantly)
  - Anki by mouse: natural, but its buttons never move, so a model could learn the place
  - Clicky reading: interactive fiction with choices in the text, clicking words to look
    them up, Wikipedia
  - Avoid shooters: the cursor is locked to the center
- **Fallbacks:** a click-or-inspect grid task if this is too ambiguous (cue only readable
  when looked at, cursor moved there either way); Webgrid as a benchmark later.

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
it (→ `docs/timestamping.md`).
