"""Check the screen recording on the rig: is it in sync, and do the cameras keep up?

1. Start the App, press 'w', and look at the middle of the screen.
2. In another terminal: python -m scripts.extras.check_screen_sync
   A square flashes for ~35 s; keep your head still, so the scene camera sees it too.
3. It then asks for a minute of full-screen video, the most work for the recorder.
   Press 'w' to stop, and the report appears.

Each flip of the square is logged on the host clock (flash.csv in the recording).
The report compares that with:
- the screen pictures. They're ~100 ms apart, but each also says when the screen was
  last checked before it, so every flip gives a range for the delay. The flips fall at
  random moments between pictures, so together the ranges leave only a few ms.
- the scene video: when its light changed (as in flash_sync_test.py). Includes the
  monitor's own delay, so it should be the later of the two.

Report again: python -m scripts.extras.check_screen_sync --analyze <session dir>
"""
import argparse
import csv
import glob
import json
import os
import random
import time

import cv2
import numpy as np

from scripts.eyetracker.calibration.paths import recordings_root
from scripts.eyetracker.dataset import Recording

_ON_S = (0.3, 0.5)
_OFF_S = (0.4, 0.8)
_SQUARE_PX = 600
_DELAYS_S = np.arange(-0.1, 0.2, 0.0005)


def delay_range(changes, pictures):
    """The delays that fit the most changes: (lowest, highest, how many fit, how many
    were seen), s. `changes`: (time, new state). `pictures`: (ts, prev_ts, state) of
    every saved picture, in order. None if no change was seen."""
    ranges = []
    for t, state in changes:
        for (_, _, before), (ts, prev_ts, after) in zip(pictures, pictures[1:]):
            if before != state and after == state and abs(ts - t) < 0.25:
                ranges.append((prev_ts - t, ts - t))
                break
    if not ranges:
        return None
    lo, hi = np.array(ranges).T
    fits = ((_DELAYS_S[:, None] >= lo) & (_DELAYS_S[:, None] <= hi)).sum(1)
    best = _DELAYS_S[fits == fits.max()]
    return best[0], best[-1], int(fits.max()), len(ranges)


def _flash(path: str, flashes: int) -> None:
    import tkinter as tk
    root = tk.Tk()
    root.configure(bg="black", cursor="none")
    root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")
    root.attributes("-fullscreen", True)
    root.update()
    square = tk.Frame(root, bg="black", width=_SQUARE_PX, height=_SQUARE_PX)
    square.place(relx=0.5, rely=0.5, anchor="center")
    left = [2 * flashes]
    with open(path, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["ts", "on"])

        def flip():
            if not left[0]:
                root.destroy()
                return
            on = left[0] % 2 == 0
            left[0] -= 1
            square.configure(bg="white" if on else "black")
            root.update_idletasks()         # draw and send it now, then stamp
            log.writerow([f"{time.monotonic():.6f}", int(on)])
            root.after(int(1e3 * random.uniform(*(_ON_S if on else _OFF_S))), flip)

        root.after(1500, flip)
        root.mainloop()


def _screen_report(rec: Recording, flips) -> None:
    frames = rec.frames["screen"]
    start = rec.screen_at(flips[0][0]) or 0
    frames = frames[start:][frames["ts"][start:] < flips[-1][0] + 1]
    pictures = []
    for i, row in frames.iterrows():
        img = rec.read("screen", i, gray=True)
        h, w = img.shape
        middle = img[h // 2 - 50:h // 2 + 50, w // 2 - 50:w // 2 + 50]
        pictures.append((row["ts"], row["prev_ts"], int(middle.mean() > 128)))
    found = delay_range(flips, pictures)
    if found is None:
        print("screen: NO flash seen in the pictures")
        return
    lo, hi, fit, seen = found
    print(f"screen: pictures show a flip {1e3 * lo:.1f} to {1e3 * hi:.1f} ms after it was "
          f"drawn ({fit} of {seen} flips fit, {len(flips)} made)")


def _scene_report(rec: Recording, flips) -> None:
    from scripts.extras.flash_sync_test import (
        _SMALL, SCENE_READOUT_S, _brightness, _edge_balanced_offset, _mid_row_crossings)
    ts = rec.frames["scene"]["ts"].to_numpy()
    use = np.nonzero((ts > flips[0][0] - 1) & (ts < flips[-1][0] + 1))[0]
    images = [(ts[i], rec.read("scene", i, gray=True)) for i in use]
    images = [(t, cv2.resize(im, _SMALL["scene"], interpolation=cv2.INTER_AREA))
              for t, im in images if im is not None]
    if not images:
        print("scene: no frames")
        return
    ts = np.array([t for t, _ in images])
    small = np.array([im for _, im in images], np.float32)
    _, contrast = _brightness(small, ts, flips, _ON_S[0])
    if contrast < 10:
        print("scene: doesn't see the flash clearly; keep the head still, facing the screen")
        return
    rise, fall, _ = _mid_row_crossings(small, ts, flips, _ON_S[0], SCENE_READOUT_S)
    delay, error = _edge_balanced_offset(rise, fall)
    print(f"scene: its video shows a flip {1e3 * delay:.1f} ms after it was drawn "
          f"(+/- {1e3 * error:.1f})")


def report(session_dir: str) -> None:
    rec = Recording(session_dir)
    with open(os.path.join(session_dir, "flash.csv"), newline="") as f:
        flips = [(float(r["ts"]), int(r["on"])) for r in csv.DictReader(f)]
    if "screen" not in rec.frames:
        print("screen: NOT recorded")
    else:
        _screen_report(rec, flips)
    if "scene" in rec.frames:
        _scene_report(rec, flips)
    for name, s in (rec.metadata["streams"] or {}).items():
        gap = 1e3 * rec.frames[name]["read_ts"].diff().max()
        print(f"{name} camera: {s['missing_frames']} of {s['frames']} frames missing, "
              f"{s['overflowed_frames']} lost to a slow disk, longest wait for a frame "
              f"{gap:.0f} ms")
    s = rec.metadata.get("screen") or {}
    if s.get("checks"):
        hours = s["checks"] / s["fps"] / 3600
        print(f"screen recorder: {s['frames']} pictures, {s['bytes'] / 1e9 / hours:.1f} GB/h, "
              f"{s['cpu_percent']:.0f}% of a CPU core, {s['grab_ms_median']:.1f} ms to read the "
              f"screen (longest {s['grab_ms_max']:.1f}), longest gap between checks "
              f"{1e3 * s['longest_gap_s']:.0f} ms")
    if s.get("error"):
        print(f"screen recorder STOPPED EARLY: {s['error']}")


def _running_session() -> str:
    sessions = sorted(glob.glob(os.path.join(recordings_root(), "session_*")))
    if sessions:
        index = os.path.join(sessions[-1], "eye_frames.csv")
        if os.path.exists(index) and time.time() - os.path.getmtime(index) < 5:
            return sessions[-1]
    raise SystemExit("No recording is running: press 'w' in the App first.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analyze", metavar="DIR", help="report on an earlier check")
    ap.add_argument("--flashes", type=int, default=30)
    a = ap.parse_args()
    if a.analyze:
        report(a.analyze)
        return
    session = _running_session()
    if not os.path.exists(os.path.join(session, "screen_frames.csv")):
        raise SystemExit("This recording has no screen pictures (see the App's terminal).")
    _flash(os.path.join(session, "flash.csv"), a.flashes)
    print("Now play a full-screen video for a minute, then press 'w' in the App to stop.")
    meta = os.path.join(session, "metadata.json")
    while True:
        time.sleep(1)
        try:
            with open(meta) as f:
                if json.load(f)["streams"] is not None:
                    break
        except ValueError:
            pass        # being written
    report(session)


if __name__ == "__main__":
    main()
