"""Moving dot to follow with the eyes during a full-rate recording ('f').

Runs as its own process so the dot moves smoothly (~100 Hz) whatever the App
loop is doing, on the same monotonic clock as the frame timestamps:

    python -m scripts.eyetracker.moving_target <recording session dir>

The App starts it, sends one status line per loop on stdin ("ok", or what's
wrong), and stops the recording when it exits. A closed stdin ends the run, so
it can't outlive the App. Writes target.csv (one row per draw) and target.json
(seed, screen, markers, path); see docs/dataset_format.md.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

from scripts.eyetracker.config import (
    ARUCO_QUIET_ZONE_PX,
    ARUCO_WHITE_LEVEL,
    SCREEN_PHYSICAL_MM,
    TARGET_DRAW_HZ,
    TARGET_DURATION_S,
    TARGET_EDGE_MARGIN_PX,
    TARGET_GLIDE_FRACTION,
    TARGET_GLIDE_PX_S,
    TARGET_HOLD_S,
)

TARGET_CSV_HEADER = ["ts", "x", "y", "kind", "segment"]

_GRID = (6, 4)              # endpoints cycle through these cells, for coverage
_CORNER_CLEARANCE_PX = 40   # keep the dot off the ArUco quiet zones
_READY_S = 1.0              # status must be ok this long before the countdown
_COUNTDOWN_S = 3


@dataclass
class Segment:
    """kind: "glide" (moving), "hold" (resting after a glide) or "jump" (just
    appeared here, then resting)."""
    kind: str
    t0: float
    duration: float
    start: Tuple[float, float]
    end: Tuple[float, float]

    def at(self, t: float) -> Tuple[float, float]:
        u = min(max((t - self.t0) / self.duration, 0.0), 1.0)
        s = (1 - math.cos(math.pi * u)) / 2       # ease in and out
        return (self.start[0] + s * (self.end[0] - self.start[0]),
                self.start[1] + s * (self.end[1] - self.start[1]))


def _allowed(x: float, y: float, w: int, h: int) -> bool:
    c = ARUCO_QUIET_ZONE_PX + _CORNER_CLEARANCE_PX
    return not ((x < c or x > w - c) and (y < c or y > h - c))


def make_path(seed: int, w: int, h: int, duration: float) -> List[Segment]:
    """Random glides, jumps and rests covering the screen, from its center."""
    rng = random.Random(seed)
    m = TARGET_EDGE_MARGIN_PX
    cells: list = []

    def next_point(pos, glide):
        while True:
            if not cells:
                cells.extend((c, r) for c in range(_GRID[0]) for r in range(_GRID[1]))
                rng.shuffle(cells)
            c, r = cells.pop()
            p = (m + (c + rng.random()) * (w - 2 * m) / _GRID[0],
                 m + (r + rng.random()) * (h - 2 * m) / _GRID[1])
            steps = [i / 50 for i in range(51)] if glide else [1.0]
            if (math.dist(pos, p) > 100
                    and all(_allowed(pos[0] + s * (p[0] - pos[0]),
                                     pos[1] + s * (p[1] - pos[1]), w, h)
                            for s in steps)):
                return p

    pos = (w / 2, h / 2)
    path = [Segment("jump", 0.0, 1.0, pos, pos)]
    while (t := path[-1].t0 + path[-1].duration) < duration:
        glide = rng.random() < TARGET_GLIDE_FRACTION
        p = next_point(pos, glide)
        if glide:
            d = math.dist(pos, p) / rng.uniform(*TARGET_GLIDE_PX_S)
            path.append(Segment("glide", t, d, pos, p))
            t += d
        path.append(Segment("hold" if glide else "jump", t,
                            rng.uniform(*TARGET_HOLD_S), p, p))
        pos = p
    return path


class _Status:
    """Latest status line from the App, read on a thread."""

    def __init__(self, stream):
        self.text = "starting"
        self.closed = False
        self.ok_since: Optional[float] = None
        threading.Thread(target=self._read, args=(stream,), daemon=True).start()

    def _read(self, stream) -> None:
        for line in stream:
            self.text = line.strip()
            if self.text != "ok":
                self.ok_since = None
            elif self.ok_since is None:
                self.ok_since = time.monotonic()
        self.closed = True


def run(session_dir: str, seed: int, duration: float, white: int) -> bool:
    """Show the dot and log it. True if it ran to the end."""
    from scripts.eyetracker.display.tk_overlay import TkCalibrationOverlay
    from scripts.eyetracker.scene.aruco_homography import ArucoHomography

    mapper = ArucoHomography()
    win = TkCalibrationOverlay(mapper)
    win.marker_white_level = white
    w, h = win.open()
    mapper.set_screen_size(w, h)
    status = _Status(sys.stdin)
    path = make_path(seed, w, h, duration)
    x, y = (round(v) for v in path[0].start)

    def quit_requested() -> bool:
        win.pump()
        return status.closed or not win.is_open() or win.poll_key() in ("esc", "q")

    # Wait for a visible pupil and all four markers, then count down.
    shown = None
    while True:
        if quit_requested():
            win.close()
            return False
        ok = status.ok_since
        ready = 0.0 if ok is None else time.monotonic() - ok
        left = math.ceil(_READY_S + _COUNTDOWN_S - ready)
        if left <= 0:
            break
        text = (str(left) if ready >= _READY_S else "Get ready" if ok is not None
                else f"Waiting: {status.text}")
        if text != shown:
            shown = text
            win.draw_message(x, y, "Follow the dot with your eyes, keep your head "
                             "fairly still. Esc stops.", text)
        time.sleep(0.02)

    centers = mapper.screen_anchor_points()
    with open(os.path.join(session_dir, "target.json"), "w") as f:
        json.dump({"seed": seed, "duration_s": duration, "draw_hz": TARGET_DRAW_HZ,
                   "screen": {"width": w, "height": h,
                              "width_mm": SCREEN_PHYSICAL_MM[0],
                              "height_mm": SCREEN_PHYSICAL_MM[1]},
                   "marker_centers": {str(k): [float(v) for v in c]
                                      for k, c in centers.items()},
                   "path": [asdict(s) for s in path]}, f)

    win.draw_moving_target(x, y)
    end = path[-1].t0 + path[-1].duration
    completed = False
    with open(os.path.join(session_dir, "target.csv"), "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(TARGET_CSV_HEADER)
        start = next_draw = time.monotonic()
        i = 0
        while not quit_requested():
            t = time.monotonic() - start
            if t >= end:
                completed = True
                break
            while t >= path[i].t0 + path[i].duration:
                i += 1
            x, y = (round(v) for v in path[i].at(t))
            win.move_target(x, y, warn=status.text != "ok")
            log.writerow([f"{time.monotonic():.6f}", x, y, path[i].kind, i])
            next_draw = max(next_draw + 1 / TARGET_DRAW_HZ, time.monotonic())
            time.sleep(max(0.0, next_draw - time.monotonic()))
    win.close()
    return completed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--duration", type=float, default=TARGET_DURATION_S)
    ap.add_argument("--white", type=int, default=ARUCO_WHITE_LEVEL)
    a = ap.parse_args()
    seed = random.randrange(2**32) if a.seed is None else a.seed
    sys.exit(0 if run(a.session_dir, seed, a.duration, a.white) else 1)


if __name__ == "__main__":
    main()
