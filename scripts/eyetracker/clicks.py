"""Mouse-click, cursor and key-press-time log for full-rate recordings (Linux/X11).

Listens for raw mouse button and motion events from the X server (XInput2, through ctypes:
no extra package, and no permission to read input devices). Works whichever
window is clicked.

For keys, only the time of each press is kept, to tell typing from reading. Which key it
was is never read, printed or saved.

The cursor path is capped at one row per CURSOR_PERIOD_S: each row asks the X
server for the position, and doing that 1000 times a second would hold the GIL
more than the frame threads can spare.

X stamps each event in milliseconds of the host monotonic clock, the clock the
frame timestamps use. The mouse's own polling adds more than that: up to 8 ms at
125 Hz.
"""
import csv
import ctypes as C
import ctypes.util
import glob
import json
import os
import select
import sys
import threading
import time
from collections import deque
from typing import Optional

CLICKS_CSV_HEADER = ["ts", "recv_ts", "button", "action", "x", "y"]
CURSOR_CSV_HEADER = ["ts", "x", "y"]
KEYS_CSV_HEADER = ["ts"]        # times only: never add which key
CURSOR_PERIOD_S = 0.004         # 250 Hz, twice the eye cam's rate

_SCROLL_BUTTONS = (4, 5, 6, 7)      # X reports the wheel as buttons
_GENERIC_EVENT = 35
_RAW_KEY_PRESS = 13
_RAW_BUTTON_PRESS, _RAW_BUTTON_RELEASE, _RAW_MOTION = 15, 16, 17
_ALL_MASTER_DEVICES = 1


class _EventMask(C.Structure):
    _fields_ = [("deviceid", C.c_int), ("mask_len", C.c_int),
                ("mask", C.POINTER(C.c_ubyte))]


class _Cookie(C.Structure):
    _fields_ = [("type", C.c_int), ("serial", C.c_ulong), ("send_event", C.c_int),
                ("display", C.c_void_p), ("extension", C.c_int),
                ("evtype", C.c_int), ("cookie", C.c_uint), ("data", C.c_void_p)]


class _XEvent(C.Union):
    _fields_ = [("type", C.c_int), ("cookie", _Cookie), ("pad", C.c_long * 24)]


class _RawEvent(C.Structure):       # leading fields of XIRawEvent
    _fields_ = [("type", C.c_int), ("serial", C.c_ulong), ("send_event", C.c_int),
                ("display", C.c_void_p), ("extension", C.c_int),
                ("evtype", C.c_int), ("time", C.c_ulong), ("deviceid", C.c_int),
                ("sourceid", C.c_int), ("detail", C.c_int), ("flags", C.c_int)]


def server_time_to_monotonic(x_ms: int, now_s: float) -> float:
    """X time (ms, low 32 bits of the monotonic clock) -> monotonic seconds,
    taking the match nearest to now_s."""
    now_ms = int(now_s * 1000)
    behind = (now_ms - x_ms) & 0xFFFFFFFF
    if behind >= 0x80000000:
        behind -= 0x100000000
    return (now_ms - behind) / 1000.0


class ClickLogger:
    """Appends every button press / release to <session_dir>/clicks.csv, the
    cursor's position while it moves to cursor.csv, and the time of each key
    press (not which key) to keys.csv."""

    def __init__(self, session_dir: str):
        self.presses = 0
        self.key_presses = 0
        self.recent: deque = deque(maxlen=20)   # left presses for the App: ts, x, y
        self._open_display()
        self._stop_r, self._stop_w = os.pipe()
        self._file = open(os.path.join(session_dir, "clicks.csv"), "w", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(CLICKS_CSV_HEADER)
        self._cursor_file = open(os.path.join(session_dir, "cursor.csv"),
                                 "w", newline="")
        self._cursor_csv = csv.writer(self._cursor_file)
        self._cursor_csv.writerow(CURSOR_CSV_HEADER)
        self._keys_file = open(os.path.join(session_dir, "keys.csv"), "w", newline="")
        self._keys_csv = csv.writer(self._keys_file)
        self._keys_csv.writerow(KEYS_CSV_HEADER)
        self._keys_file.flush()
        self._moved_ts: Optional[float] = time.monotonic()  # logs the start position
        self._cursor_due = self._cursor_flush = 0.0
        self._cursor_xy = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="clicks")
        self._thread.start()

    def _open_display(self) -> None:
        """Raises OSError if X or XInput2 isn't available."""
        if not sys.platform.startswith("linux"):
            raise OSError("only supported on Linux")
        self._x = x = C.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
        self._xi = xi = C.CDLL(ctypes.util.find_library("Xi") or "libXi.so.6")
        x.XOpenDisplay.restype = C.c_void_p
        x.XOpenDisplay.argtypes = [C.c_char_p]
        x.XDefaultRootWindow.restype = C.c_ulong
        for f in (x.XDefaultRootWindow, x.XConnectionNumber, x.XPending,
                  x.XFlush, x.XCloseDisplay):
            f.argtypes = [C.c_void_p]
        x.XQueryExtension.argtypes = [C.c_void_p, C.c_char_p] + [C.POINTER(C.c_int)] * 3
        x.XNextEvent.argtypes = [C.c_void_p, C.POINTER(_XEvent)]
        x.XGetEventData.argtypes = x.XFreeEventData.argtypes = [
            C.c_void_p, C.POINTER(_Cookie)]
        x.XQueryPointer.argtypes = (
            [C.c_void_p, C.c_ulong] + [C.POINTER(C.c_ulong)] * 2
            + [C.POINTER(C.c_int)] * 4 + [C.POINTER(C.c_uint)])
        xi.XIQueryVersion.argtypes = [C.c_void_p] + [C.POINTER(C.c_int)] * 2
        xi.XISelectEvents.argtypes = [C.c_void_p, C.c_ulong,
                                      C.POINTER(_EventMask), C.c_int]

        self._dpy = x.XOpenDisplay(None)
        if not self._dpy:
            raise OSError("no X display")
        op, a, b = C.c_int(), C.c_int(), C.c_int()
        # 2.1+ keeps raw events coming while another window grabs the mouse.
        major, minor = C.c_int(2), C.c_int(2)
        if (not x.XQueryExtension(self._dpy, b"XInputExtension", op, a, b)
                or xi.XIQueryVersion(self._dpy, major, minor) != 0):
            x.XCloseDisplay(self._dpy)
            raise OSError("X server lacks XInput 2")
        self._opcode = op.value
        self._root = x.XDefaultRootWindow(self._dpy)
        bits = (C.c_ubyte * 3)()
        for ev in (_RAW_KEY_PRESS, _RAW_BUTTON_PRESS, _RAW_BUTTON_RELEASE,
                   _RAW_MOTION):
            bits[ev >> 3] |= 1 << (ev & 7)
        mask = _EventMask(_ALL_MASTER_DEVICES, len(bits), bits)
        xi.XISelectEvents(self._dpy, self._root, mask, 1)
        x.XFlush(self._dpy)
        x.XDisplayWidth.argtypes = x.XDisplayHeight.argtypes = [C.c_void_p, C.c_int]
        n = x.XDefaultScreen(C.c_void_p(self._dpy))
        self.screen_size = (x.XDisplayWidth(self._dpy, n),
                            x.XDisplayHeight(self._dpy, n))

    def _run(self) -> None:
        fd = self._x.XConnectionNumber(self._dpy)
        ev = _XEvent()
        while True:
            while self._x.XPending(self._dpy):
                self._x.XNextEvent(self._dpy, ev)
                self._handle(ev)
            wait = None
            if self._moved_ts is not None:
                wait = self._cursor_due - time.monotonic()
                if wait <= 0:
                    self._log_cursor()
                    continue    # the query may have queued events select can't see
            if self._stop_r in select.select([fd, self._stop_r], [], [], wait)[0]:
                return

    def _log_cursor(self) -> None:
        """Write where the cursor is, timed at the latest motion event."""
        ts, self._moved_ts = self._moved_ts, None
        now = time.monotonic()
        self._cursor_due = now + CURSOR_PERIOD_S
        xy = self._pointer()
        if xy == self._cursor_xy:
            return              # moved less than a pixel, or against an edge
        self._cursor_xy = xy
        try:
            self._cursor_csv.writerow([f"{ts:.3f}", *xy])
            if now - self._cursor_flush > 1.0:
                self._cursor_file.flush()
                self._cursor_flush = now
        except OSError as e:
            print(f"[clicks] could not write: {e}")

    def _handle(self, ev: _XEvent) -> None:
        now = time.monotonic()
        c = ev.cookie
        if (ev.type != _GENERIC_EVENT or c.extension != self._opcode
                or not self._x.XGetEventData(self._dpy, C.byref(c))):
            return
        raw = C.cast(c.data, C.POINTER(_RawEvent)).contents
        ts = server_time_to_monotonic(raw.time, now)
        if c.evtype == _RAW_KEY_PRESS:      # raw.detail is the key: don't touch it
            self._x.XFreeEventData(self._dpy, C.byref(c))
            self._log_key(ts)
            return
        button, press = raw.detail, c.evtype == _RAW_BUTTON_PRESS
        self._x.XFreeEventData(self._dpy, C.byref(c))
        if c.evtype == _RAW_MOTION:
            self._moved_ts = ts
            return
        if button in _SCROLL_BUTTONS:
            return
        x, y = self._pointer()
        self.presses += press
        if press and button == 1:
            self.recent.append((ts, x, y))
        try:
            self._csv.writerow([f"{ts:.3f}", f"{now:.6f}", button,
                                "press" if press else "release", x, y])
            self._file.flush()
        except OSError as e:
            print(f"[clicks] could not write: {e}")

    def _log_key(self, ts: float) -> None:
        self.key_presses += 1
        try:
            self._keys_csv.writerow([f"{ts:.3f}"])
            self._keys_file.flush()
        except OSError as e:
            print(f"[clicks] could not write: {e}")

    def _pointer(self):
        """Pointer position on the screen, px (raw events don't carry it)."""
        w1, w2, m = C.c_ulong(), C.c_ulong(), C.c_uint()
        x, y, wx, wy = C.c_int(), C.c_int(), C.c_int(), C.c_int()
        self._x.XQueryPointer(self._dpy, self._root, w1, w2, x, y, wx, wy, m)
        return x.value, y.value

    def close(self) -> int:
        """Stop and return the number of presses logged."""
        os.write(self._stop_w, b"x")
        self._thread.join()
        self._x.XCloseDisplay(self._dpy)
        os.close(self._stop_r)
        os.close(self._stop_w)
        for f in (self._file, self._cursor_file, self._keys_file):
            try:
                f.close()
            except OSError as e:
                print(f"[clicks] could not write: {e}")
        return self.presses


def count_presses(root: str, day: str) -> int:
    """Presses logged in the 'w' recordings started on `day` (YYYYMMDD). Reads
    the click logs, which are complete even if the App crashed."""
    total = 0
    for path in glob.glob(os.path.join(root, f"session_{day}_*", "clicks.csv")):
        try:
            with open(os.path.join(os.path.dirname(path), "metadata.json")) as f:
                if json.load(f)["phase"] != "recording":
                    continue
            with open(path, newline="") as f:
                total += sum(r["action"] == "press" for r in csv.DictReader(f))
        except (OSError, ValueError, KeyError, csv.Error) as e:
            print(f"[clicks] left out of today's count: {path}: {e}")
    return total


def start_click_log(session_dir: str) -> Optional[ClickLogger]:
    """A running ClickLogger, or None (with a message) if it can't run here."""
    try:
        return ClickLogger(session_dir)
    except OSError as e:
        print(f"[clicks] mouse clicks and key times are NOT logged: {e}")
        return None
