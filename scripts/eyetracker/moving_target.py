"""Moving dot to follow with the eyes during a full-rate recording ('f').

Runs as its own process so the dot moves smoothly (~100 Hz) whatever the App
loop is doing, on the same monotonic clock as the frame timestamps:

    python -m scripts.eyetracker.moving_target <recording session dir>

The App starts it, sends one status line per loop on stdin ("ok", or what's
wrong), and stops the recording when it exits. The status only holds back the
start: warnings during the run would pull the eyes off the dot. While it waits,
the App also sends camera previews ('p' shows them). A closed stdin ends the run, so
it can't outlive the App. Writes target.json (seed, screen, markers, path) at once
and target.csv (one row per draw) from the start of the dot; see
docs/dataset_format.md.
"""
import argparse
import base64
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

import cv2
import numpy as np

from scripts.eyetracker.config import (
    ARUCO_QUIET_ZONE_PX,
    ARUCO_WHITE_LEVEL,
    SCREEN_PHYSICAL_MM,
    TARGET_DRAW_HZ,
    TARGET_DURATION_S,
    TARGET_EDGE_MARGIN_PX,
    TARGET_FIRST_HOLD_S,
    TARGET_GLIDE_PX_S,
    TARGET_HOLD_S,
)

TARGET_CSV_HEADER = ["ts", "x", "y", "kind", "segment"]

_GRID = (6, 4)              # endpoints cycle through these cells, for coverage
_CORNER_CLEARANCE_PX = 40   # keep the dot off the ArUco quiet zones
_COUNTDOWN_S = 3
_BLINK_S = 0.5              # shorter trouble doesn't stop the countdown
_NO_PREVIEWS: dict = {}
_PREVIEW = "preview"        # starts a stdin line with a picture


@dataclass
class Segment:
    """kind: "glide" (moving) or "hold" (resting)."""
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
    """Random glides and short rests covering the screen, from its center."""
    rng = random.Random(seed)
    m = TARGET_EDGE_MARGIN_PX
    cells: list = []

    def next_point(pos):
        while True:
            if not cells:
                cells.extend((c, r) for c in range(_GRID[0]) for r in range(_GRID[1]))
                rng.shuffle(cells)
            c, r = cells.pop()
            p = (m + (c + rng.random()) * (w - 2 * m) / _GRID[0],
                 m + (r + rng.random()) * (h - 2 * m) / _GRID[1])
            if (math.dist(pos, p) > 100
                    and all(_allowed(pos[0] + s * (p[0] - pos[0]),
                                     pos[1] + s * (p[1] - pos[1]), w, h)
                            for s in (i / 50 for i in range(51)))):
                return p

    pos = (w / 2, h / 2)
    path = [Segment("hold", 0.0, TARGET_FIRST_HOLD_S, pos, pos)]
    while (t := path[-1].t0 + path[-1].duration) < duration:
        p = next_point(pos)
        d = math.dist(pos, p) / rng.uniform(*TARGET_GLIDE_PX_S)
        path.append(Segment("glide", t, d, pos, p))
        path.append(Segment("hold", t + d, rng.uniform(*TARGET_HOLD_S), p, p))
        pos = p
    return path


def preview_line(name: str, image: np.ndarray) -> str:
    """A camera preview ("scene" or "eye") as one line for the dot's stdin."""
    jpg = cv2.imencode(".jpg", image)[1]
    return f"{_PREVIEW} {name} {base64.b64encode(jpg).decode()}\n"


class Status:
    """What the App says on stdin: the latest status line and previews."""

    def __init__(self):
        self.text = "starting"
        self.closed = False
        self.previews: dict = {}        # name -> BGR image
        self._ok_since = self._last_ok = -math.inf

    def read(self, stream) -> None:
        for line in stream:
            self.feed(line.strip(), time.monotonic())
        self.closed = True

    def feed(self, line: str, now: float) -> None:
        if line.startswith(_PREVIEW + " "):
            _, name, data = line.split(" ")
            jpg = np.frombuffer(base64.b64decode(data), np.uint8)
            self.previews = {**self.previews, name: cv2.imdecode(jpg, cv2.IMREAD_COLOR)}
        elif line == "ok":
            if now - self._last_ok > _BLINK_S:
                self._ok_since = now
            self._last_ok = now
        else:
            self.text = line

    def ok_for(self, now: float) -> float:
        """Seconds the status has been ok, ignoring blinks. 0 if it isn't."""
        return now - self._ok_since if now - self._last_ok <= _BLINK_S else 0.0


def run(session_dir: str, seed: int, duration: float, white: int) -> bool:
    """Show the dot and log it. True if it ran to the end."""
    from scripts.eyetracker.display.tk_overlay import TkCalibrationOverlay
    from scripts.eyetracker.scene.aruco_homography import ArucoHomography

    mapper = ArucoHomography()
    win = TkCalibrationOverlay(mapper)
    win.marker_white_level = white
    w, h = win.open()
    mapper.set_screen_size(w, h)
    status = Status()
    threading.Thread(target=status.read, args=(sys.stdin,), daemon=True).start()
    path = make_path(seed, w, h, duration)
    x, y = (round(v) for v in path[0].start)

    centers = mapper.screen_anchor_points()
    with open(os.path.join(session_dir, "target.json"), "w") as f:
        json.dump({"seed": seed, "duration_s": duration, "draw_hz": TARGET_DRAW_HZ,
                   "screen": {"width": w, "height": h,
                              "width_mm": SCREEN_PHYSICAL_MM[0],
                              "height_mm": SCREEN_PHYSICAL_MM[1]},
                   "marker_centers": {str(k): [float(v) for v in c]
                                      for k, c in centers.items()},
                   "path": [asdict(s) for s in path]}, f)

    show_preview = False
    go_at: Optional[float] = None       # end of the countdown, once space is pressed

    def quit_requested() -> bool:
        nonlocal show_preview, go_at
        win.pump()
        key = win.poll_key()
        show_preview ^= key == "p"
        now = time.monotonic()
        if key == "space" and go_at is None and status.ok_for(now) > 0:
            go_at = now + _COUNTDOWN_S
        return status.closed or not win.is_open() or key in ("esc", "q")

    # Wait for a visible pupil, enough markers and the space key, then count down.
    # Losing the pupil or markers during the countdown means pressing space again.
    shown = None
    while True:
        if quit_requested():
            win.close()
            return False
        now = time.monotonic()
        if status.ok_for(now) == 0:
            go_at = None
            text = f"Waiting: {status.text}"
        elif go_at is None:
            text = "Press space when you're ready"
        elif now < go_at:
            text = str(math.ceil(go_at - now))
        else:
            break
        # Hidden for the countdown: it covers the dot.
        previews = status.previews if show_preview and go_at is None else _NO_PREVIEWS
        if (text, id(previews)) != shown:
            shown = text, id(previews)
            win.preview_enabled = bool(previews)
            win.preview_scene = previews.get("scene")
            win.preview_eye = previews.get("eye")
            win.draw_message(x, y, "Follow the dot with your eyes, keep your head "
                             "fairly still. Esc stops, 'p' = camera preview.", text)
        time.sleep(0.02)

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
            win.move_target(x, y)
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
