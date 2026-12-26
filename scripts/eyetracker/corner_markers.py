"""Click-through ArUco markers in the screen corners during a 'w' recording.

They tie the screen to the scene video, so clicks (and gaze) can be placed in
both. Four small always-on-top windows with an empty input region: clicks reach
whatever is underneath. Linux/X11 only. Runs as its own process, since the App
has no Tk loop outside calibration:

    python -m scripts.eyetracker.corner_markers <recording session dir>

The App sends the corners the scene camera can't see on stdin ("TL TR", or an
empty line). If any stay lost for a while, a line at the top of the screen says
which, and which way to move the head. It draws the eyes, so when it was shown is
logged in hints.csv. Also writes markers.json. Closes when stdin does, so it
can't outlive the App.
The ids differ from the calibration markers', which can be on screen too.
"""
import argparse
import base64
import csv
import ctypes as C
import json
import os
import sys
import threading
import time
import tkinter as tk
from typing import Iterable

import cv2
import numpy as np

from scripts.eyetracker.config import (
    ARUCO_DICT_NAME,
    ARUCO_WHITE_LEVEL,
    CORNER_MARKER_IDS,
    CORNER_MARKER_PX,
    CORNER_MARKER_ZONE_PX,
    SCREEN_PHYSICAL_MM,
)
from scripts.eyetracker.scene.aruco_dict import generate_marker_png
from scripts.eyetracker.scene.aruco_homography import ArucoHomography

CORNERS = ("TL", "TR", "BR", "BL")      # same order as CORNER_MARKER_IDS
_CORNER_NAMES = {"TL": "top left", "TR": "top right",
                 "BR": "bottom right", "BL": "bottom left"}
HINT_AFTER_S = 1.5      # ignore glances away
HINT_CLEAR_S = 0.4
HINTS_CSV_HEADER = ["ts", "text"]

_SHAPE_INPUT = 2


def hint_text(missing: Iterable[str]) -> str:
    """What to tell the user about the corners the scene camera can't see."""
    missing = [c for c in CORNERS if c in set(missing)]
    if not missing:
        return ""
    if len(missing) == 4:
        return "Scene camera can't see the screen"
    turns = [word for side, word in (("T", "up"), ("B", "down"), ("L", "left"),
                                     ("R", "right"))
             if all(side in c for c in missing)]
    lost = "Marker lost: " + ", ".join(_CORNER_NAMES[c] for c in missing)
    return lost + (f". Turn head {' and '.join(turns)}" if turns else "")


class HintTimer:
    """Turns the raw per-check hint into a steady one: shown after it has been
    needed for HINT_AFTER_S, cleared after HINT_CLEAR_S without need."""

    def __init__(self):
        self.shown = ""
        self._changed_at = None

    def update(self, wanted: str, now: float) -> str:
        if bool(wanted) == bool(self.shown):
            self._changed_at = None
            self.shown = wanted         # corners changed: just update the text
        elif self._changed_at is None:
            self._changed_at = now
        elif now - self._changed_at >= (HINT_AFTER_S if wanted else HINT_CLEAR_S):
            self.shown, self._changed_at = wanted, None
        return self.shown


def _text_png(text: str) -> bytes:
    """Drawn with OpenCV: conda's Tk only has tiny bitmap fonts."""
    font, scale, thick, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2, 14
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    img = np.zeros((th + base + 6, tw + 2 * pad, 3), np.uint8)
    cv2.putText(img, text, (pad, th + 4), font, scale, (0, 176, 255), thick,
                cv2.LINE_AA)
    return cv2.imencode(".png", img)[1].tobytes()


class _ClickThrough:
    """Empties windows' input regions (X Shape extension)."""

    def __init__(self):
        self._x, self._ext = C.CDLL("libX11.so.6"), C.CDLL("libXext.so.6")
        self._x.XOpenDisplay.restype = C.c_void_p
        self._x.XOpenDisplay.argtypes = [C.c_char_p]
        self._x.XSync.argtypes = [C.c_void_p, C.c_int]
        self._x.XFree.argtypes = [C.c_void_p]
        self._x.XQueryTree.argtypes = (
            [C.c_void_p, C.c_ulong] + [C.POINTER(C.c_ulong)] * 2
            + [C.POINTER(C.c_void_p), C.POINTER(C.c_uint)])
        self._ext.XShapeQueryExtension.argtypes = (
            [C.c_void_p] + [C.POINTER(C.c_int)] * 2)
        self._ext.XShapeCombineRectangles.argtypes = [
            C.c_void_p, C.c_ulong, C.c_int, C.c_int, C.c_int, C.c_void_p,
            C.c_int, C.c_int, C.c_int]
        self._dpy = self._x.XOpenDisplay(None)
        a, b = C.c_int(), C.c_int()
        if not self._dpy or not self._ext.XShapeQueryExtension(self._dpy, a, b):
            raise OSError("X server lacks the Shape extension")

    def apply(self, window_id: int) -> None:
        """Clear the window and every parent below the root: Tk wraps a
        toplevel in another window once it's shown, so call this after."""
        root, parent = C.c_ulong(), C.c_ulong()
        kids, n = C.c_void_p(), C.c_uint()
        while window_id:
            self._ext.XShapeCombineRectangles(self._dpy, window_id, _SHAPE_INPUT,
                                              0, 0, None, 0, 0, 0)
            self._x.XQueryTree(self._dpy, window_id, root, parent, kids, n)
            if kids:
                self._x.XFree(kids)
            window_id = 0 if parent.value == root.value else parent.value
        self._x.XSync(self._dpy, 0)


def run(session_dir: str, white: int) -> None:
    click_through = _ClickThrough()     # fails here rather than block a corner
    root = tk.Tk()
    root.withdraw()
    layout = ArucoHomography(marker_ids=CORNER_MARKER_IDS,
                             quiet_zone_px=CORNER_MARKER_ZONE_PX)
    w, h = root.winfo_screenwidth(), root.winfo_screenheight()
    layout.set_screen_size(w, h)
    zone, pad = CORNER_MARKER_ZONE_PX, (CORNER_MARKER_ZONE_PX - CORNER_MARKER_PX) // 2
    grey = f"#{white:02x}{white:02x}{white:02x}"
    windows, photos = [], []
    for marker_id, (x, y) in layout.quiet_zone_origins().items():
        win = tk.Toplevel(root, bg=grey)
        win.withdraw()
        win.overrideredirect(True)      # no frame, above normal windows
        win.geometry(f"{zone}x{zone}+{x}+{y}")
        png = generate_marker_png(marker_id, CORNER_MARKER_PX, white)
        photos.append(tk.PhotoImage(master=root, data=base64.b64encode(png)))
        tk.Label(win, image=photos[-1], bd=0, highlightthickness=0).place(x=pad, y=pad)
        win.deiconify()
        win.update()
        click_through.apply(win.winfo_id())
        windows.append(win)

    with open(os.path.join(session_dir, "markers.json"), "w") as f:
        json.dump({"dict_name": ARUCO_DICT_NAME, "marker_px": CORNER_MARKER_PX,
                   "white_level": white,
                   "screen": {"width": w, "height": h,
                              "width_mm": SCREEN_PHYSICAL_MM[0],
                              "height_mm": SCREEN_PHYSICAL_MM[1]},
                   "marker_centers": {str(k): list(c) for k, c in
                                      layout.screen_anchor_points().items()}}, f)

    closed = threading.Event()
    missing = [""]

    def read_status():
        for line in sys.stdin:
            missing[0] = line
        closed.set()

    threading.Thread(target=read_status, daemon=True).start()

    # The hint sits in the desktop's top bar, over the clock.
    hint = tk.Toplevel(root, bg="black")
    hint.withdraw()
    hint.overrideredirect(True)
    label = tk.Label(hint, bd=0, highlightthickness=0)
    label.pack()
    timer, last = HintTimer(), ""
    log_file = open(os.path.join(session_dir, "hints.csv"), "w", newline="")
    log = csv.writer(log_file)
    log.writerow(HINTS_CSV_HEADER)

    def tick():
        nonlocal last
        if closed.is_set():
            log_file.close()
            root.destroy()
            return
        text = timer.update(hint_text(missing[0].split()), time.monotonic())
        if text != last:
            last = text
            if text:
                label.image = tk.PhotoImage(
                    master=root, data=base64.b64encode(_text_png(text)))
                label.config(image=label.image)
                hint.update_idletasks()
                hint.geometry(f"+{(w - hint.winfo_reqwidth()) // 2}+0")
                hint.deiconify()
                hint.update()
                click_through.apply(hint.winfo_id())
            else:
                hint.withdraw()
                hint.update()
            log.writerow([f"{time.monotonic():.3f}", text])
            log_file.flush()
        for win in windows + ([hint] if text else []):
            win.lift()                  # menus and popups can land on top
        root.after(200, tick)

    tick()
    root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--white", type=int, default=ARUCO_WHITE_LEVEL)
    a = ap.parse_args()
    try:
        run(a.session_dir, a.white)
    except (OSError, tk.TclError) as e:
        print(f"[markers] corner markers not shown: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
