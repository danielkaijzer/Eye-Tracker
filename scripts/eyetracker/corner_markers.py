"""Click-through ArUco markers in the screen corners during a 'w' recording.

They tie the screen to the scene video, so clicks (and gaze) can be placed in
both. Four small always-on-top windows with an empty input region: clicks reach
whatever is underneath. Linux/X11 only. Runs as its own process, since the App
has no Tk loop outside calibration:

    python -m scripts.eyetracker.corner_markers <recording session dir>

Writes markers.json, and closes when stdin does, so it can't outlive the App.
The ids differ from the calibration markers', which can be on screen too.
"""
import argparse
import base64
import ctypes as C
import json
import os
import sys
import threading
import tkinter as tk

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

_SHAPE_INPUT = 2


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
    threading.Thread(target=lambda: (sys.stdin.read(), closed.set()),
                     daemon=True).start()

    def tick():
        if closed.is_set():
            root.destroy()
            return
        for win in windows:
            win.lift()                  # menus and popups can land on top
        root.after(500, tick)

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
