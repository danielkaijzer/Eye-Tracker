"""Records the screen during a 'w' recording (Linux/X11).

Takes a picture of the whole screen SCREEN_FPS times a second and saves it only
if something changed, as a JPEG in screen.mjpeg with a row in screen_frames.csv.
Runs as its own process, at low priority, so it can't hold up the camera threads:

    python -m scripts.eyetracker.screen_recorder <recording session dir>

Timing: the X server copies the screen at some moment between our request and its
answer. Both are read from the host monotonic clock, the one the camera frames,
clicks and cursor use; `ts` is halfway and `grab_ms` is the time between them, so
`ts` is off by at most half of grab_ms. It's when the picture was in the X server:
the monitor shows it a little later (docs/timestamping.md).

X draws the mouse cursor separately, so it isn't in the pictures: see cursor.csv.
Stops when stdin closes, so it can't outlive the App, and then prints a summary as
JSON. On-disk format: docs/dataset_format.md.
"""
import argparse
import csv
import ctypes as C
import ctypes.util
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from scripts.eyetracker.config import SCREEN_FPS, SCREEN_JPEG_QUALITY

SCREEN_CSV_HEADER = ["frame", "offset", "size", "ts", "prev_ts", "grab_ms"]

_FLUSH_S = 1.0                  # a crash loses at most about this much
_MIN_FREE_BYTES = 2 * 1024**3   # the same limit as the cameras' (recording.py)
_STOP_TIMEOUT_S = 5.0

_ZPIXMAP = 2
_ALL_PLANES = C.c_ulong(-1).value
_IPC_PRIVATE, _IPC_CREAT, _IPC_RMID = 0, 0o1000, 0


class _XImage(C.Structure):         # leading fields
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("xoffset", C.c_int),
                ("format", C.c_int), ("data", C.c_void_p),
                ("byte_order", C.c_int), ("bitmap_unit", C.c_int),
                ("bitmap_bit_order", C.c_int), ("bitmap_pad", C.c_int),
                ("depth", C.c_int), ("bytes_per_line", C.c_int),
                ("bits_per_pixel", C.c_int)]


class _ShmInfo(C.Structure):
    _fields_ = [("shmseg", C.c_ulong), ("shmid", C.c_int),
                ("shmaddr", C.c_void_p), ("readOnly", C.c_int)]


class ScreenGrabber:
    """Copies the whole X screen through shared memory (MIT-SHM). Raises OSError
    if it can't."""

    def __init__(self):
        self._x = x = C.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
        self._ext = ext = C.CDLL(ctypes.util.find_library("Xext") or "libXext.so.6")
        libc = C.CDLL(None, use_errno=True)
        x.XOpenDisplay.restype = C.c_void_p
        x.XOpenDisplay.argtypes = [C.c_char_p]
        x.XDefaultRootWindow.restype = C.c_ulong
        x.XDefaultRootWindow.argtypes = x.XDefaultScreen.argtypes = [C.c_void_p]
        x.XDefaultVisual.restype = C.c_void_p
        for f in (x.XDefaultVisual, x.XDefaultDepth, x.XDisplayWidth,
                  x.XDisplayHeight, x.XSync):
            f.argtypes = [C.c_void_p, C.c_int]
        ext.XShmQueryExtension.argtypes = [C.c_void_p]
        ext.XShmCreateImage.restype = C.POINTER(_XImage)
        ext.XShmCreateImage.argtypes = [
            C.c_void_p, C.c_void_p, C.c_uint, C.c_int, C.c_void_p,
            C.POINTER(_ShmInfo), C.c_uint, C.c_uint]
        ext.XShmAttach.argtypes = [C.c_void_p, C.POINTER(_ShmInfo)]
        ext.XShmGetImage.argtypes = [C.c_void_p, C.c_ulong, C.POINTER(_XImage),
                                     C.c_int, C.c_int, C.c_ulong]
        libc.shmget.argtypes = [C.c_int, C.c_size_t, C.c_int]
        libc.shmat.restype = C.c_void_p
        libc.shmat.argtypes = [C.c_int, C.c_void_p, C.c_int]
        libc.shmctl.argtypes = [C.c_int, C.c_int, C.c_void_p]

        self._dpy = x.XOpenDisplay(None)
        if not self._dpy:
            raise OSError("no X display")
        if not ext.XShmQueryExtension(self._dpy):
            raise OSError("X server lacks shared memory (MIT-SHM)")
        n = x.XDefaultScreen(self._dpy)
        self._root = x.XDefaultRootWindow(self._dpy)
        w, h = x.XDisplayWidth(self._dpy, n), x.XDisplayHeight(self._dpy, n)
        self._shm = _ShmInfo()
        self._image = ext.XShmCreateImage(
            self._dpy, x.XDefaultVisual(self._dpy, n), x.XDefaultDepth(self._dpy, n),
            _ZPIXMAP, None, self._shm, w, h)
        if not self._image:
            raise OSError("could not create the screen image")
        im = self._image.contents
        if im.bits_per_pixel != 32 or im.depth not in (24, 32) or im.byte_order != 0:
            raise OSError(f"unsupported screen format ({im.depth} bit color)")
        size = im.bytes_per_line * im.height
        self._shm.shmid = libc.shmget(_IPC_PRIVATE, size, _IPC_CREAT | 0o600)
        if self._shm.shmid < 0:
            raise OSError(C.get_errno(), "no shared memory for the screen image")
        addr = libc.shmat(self._shm.shmid, None, 0)
        if addr in (None, C.c_void_p(-1).value):
            raise OSError(C.get_errno(), "could not map the screen image")
        self._shm.shmaddr = im.data = addr
        ext.XShmAttach(self._dpy, self._shm)
        x.XSync(self._dpy, 0)
        # Attached on both sides, so this only frees it once both are gone.
        libc.shmctl(self._shm.shmid, _IPC_RMID, None)
        buf = (C.c_ubyte * size).from_address(addr)
        self._pixels = np.frombuffer(buf, np.uint8).reshape(
            h, im.bytes_per_line // 4, 4)[:, :w]
        # Two, in turns: the writer compares each picture with the one before.
        self._pictures = [np.empty((h, w, 3), np.uint8) for _ in range(2)]
        self.size = (w, h)

    def grab(self) -> Tuple[np.ndarray, float, float]:
        """(BGR picture, time of the request, time of the answer). The picture is
        overwritten two calls later."""
        t0 = time.monotonic()
        ok = self._ext.XShmGetImage(self._dpy, self._root, self._image, 0, 0,
                                    _ALL_PLANES)
        t1 = time.monotonic()
        if not ok:
            raise OSError("could not read the screen")
        self._pictures.reverse()
        cv2.cvtColor(self._pixels, cv2.COLOR_BGRA2BGR, dst=self._pictures[0])
        return self._pictures[0], t0, t1


class ScreenWriter:
    """Appends the pictures that differ from the one before to screen.mjpeg and
    screen_frames.csv."""

    def __init__(self, session_dir: str):
        self._dir = session_dir
        self._last: Optional[np.ndarray] = None
        self._last_ts: Optional[float] = None   # of the latest check
        self._flushed = time.monotonic()
        self._grab_ms = []
        self._longest_gap = 0.0
        self.frames = self.bytes = 0
        self._data = open(os.path.join(session_dir, "screen.mjpeg"), "wb")
        self._index = open(os.path.join(session_dir, "screen_frames.csv"),
                           "w", newline="")
        self._csv = csv.writer(self._index)
        self._csv.writerow(SCREEN_CSV_HEADER)

    def add(self, img: np.ndarray, t0: float, t1: float) -> bool:
        """Save the picture if it's new. Returns whether it was."""
        ts, prev_ts = (t0 + t1) / 2, self._last_ts
        self._last_ts = ts
        self._grab_ms.append(1e3 * (t1 - t0))
        if prev_ts is not None:
            self._longest_gap = max(self._longest_gap, ts - prev_ts)
        new = self._last is None or cv2.norm(img, self._last, cv2.NORM_INF) > 0
        self._last = img
        if new:
            jpeg = cv2.imencode(".jpg", img, [
                cv2.IMWRITE_JPEG_QUALITY, SCREEN_JPEG_QUALITY,
                # Full color resolution keeps small colored text sharp; ~10% bigger.
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes()
            self._data.write(jpeg)
            self._csv.writerow([self.frames, self.bytes, len(jpeg), f"{ts:.6f}",
                                "" if prev_ts is None else f"{prev_ts:.6f}",
                                f"{self._grab_ms[-1]:.3f}"])
            self.frames += 1
            self.bytes += len(jpeg)
        if time.monotonic() - self._flushed > _FLUSH_S:
            self._flush()
        return new

    def _flush(self) -> None:
        self._flushed = time.monotonic()
        self._data.flush()      # before the index, so indexed pictures are on disk
        self._index.flush()
        if shutil.disk_usage(self._dir).free < _MIN_FREE_BYTES:
            raise OSError("disk almost full")

    def close(self) -> None:
        self._data.close()
        self._index.close()

    def summary(self) -> dict:
        grab = np.array(self._grab_ms or [0.0])
        return {"frames": self.frames, "bytes": self.bytes, "checks": len(self._grab_ms),
                "last_check_ts": self._last_ts,
                "longest_gap_s": round(self._longest_gap, 3),
                "grab_ms_median": round(float(np.median(grab)), 2),
                "grab_ms_max": round(float(grab.max()), 2)}


def run(session_dir: str) -> dict:
    """Record until stdin closes; returns the summary."""
    summary = {"fps": SCREEN_FPS, "jpeg_quality": SCREEN_JPEG_QUALITY}
    writer, began = None, time.monotonic()
    cpu_began = time.process_time()
    try:
        grabber = ScreenGrabber()
        summary["screen_size"] = grabber.size
        writer = ScreenWriter(session_dir)
        due = time.monotonic()
        while True:
            writer.add(*grabber.grab())
            # After a stall, go on from now instead of catching up in a burst.
            due = max(due + 1 / SCREEN_FPS, time.monotonic())
            wait = max(0.0, due - time.monotonic())
            if select.select([sys.stdin], [], [], wait)[0]:
                break
        summary["error"] = None
    except OSError as e:
        summary["error"] = str(e)
    if writer is not None:
        try:
            writer.close()
        except OSError as e:
            summary["error"] = summary["error"] or str(e)
        summary.update(writer.summary())
    took = time.monotonic() - began
    summary["cpu_percent"] = round(100 * (time.process_time() - cpu_began) / took, 1)
    return summary


class ScreenRecorder:
    """The App's side: runs the recorder process for one session."""

    def __init__(self, session_dir: str):
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "scripts.eyetracker.screen_recorder", session_dir],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            # numpy's worker threads would spin while it waits between pictures.
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})

    @property
    def running(self) -> bool:
        return self._proc.poll() is None

    def stop(self) -> dict:
        """Stop and return the summary; its "error" is None if all went well."""
        try:
            out, _ = self._proc.communicate(timeout=_STOP_TIMEOUT_S)
            return json.loads(out)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.communicate()
            return {"error": "the screen recorder hung"}
        except ValueError:      # Xlib ends the process itself on an X error
            return {"error": f"the screen recorder exited ({self._proc.returncode})"}


def start_screen_recorder(session_dir: str) -> Optional[ScreenRecorder]:
    """A running ScreenRecorder, or None if it's off or can't run here."""
    if not SCREEN_FPS or not sys.platform.startswith("linux"):
        return None
    return ScreenRecorder(session_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    a = ap.parse_args()
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C is the App's to handle
    os.nice(10)                 # the cameras come first
    cv2.setNumThreads(1)
    summary = run(a.session_dir)
    if summary["error"]:
        print(f"[screen] NOT recorded from here on: {summary['error']}", file=sys.stderr)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
