"""Runs a pupil detector in its own process, so it can't stall the cameras.

The detectors hold Python's GIL while they compute, at times for over 100 ms.
In the App's process that blocks the camera threads, and the driver drops eye
frames once its queue is full. detect() still waits for the result, but waiting
releases the GIL.
"""
import multiprocessing
import signal
from typing import Callable, Optional

import numpy as np

from scripts.eyetracker.pupil.base import PupilDetector, PupilSample

_RESET = "reset"
_MAX_FAILURES = 3       # in a row


def _serve(conn, make_detector: Callable[[], PupilDetector]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C is the App's to handle
    detector = make_detector()
    while True:
        try:
            shape = conn.recv()
            if shape == _RESET:
                detector.reset()
                continue
            frame = np.frombuffer(bytearray(conn.recv_bytes()),
                                  np.uint8).reshape(shape)
            conn.send(detector.detect(frame))
        except (EOFError, BrokenPipeError):
            return                                  # the App is gone


class ProcessPupilDetector(PupilDetector):
    """`make_detector` builds the real detector in the child, so it must be
    picklable (a class or functools.partial)."""

    def __init__(self, make_detector: Callable[[], PupilDetector]):
        self._make_detector = make_detector
        self._failures = 0
        self._start()

    def _start(self) -> None:
        # spawn, not fork: the App has camera threads and an X connection.
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(child, self._make_detector),
                                 daemon=True, name="pupil")
        self._proc.start()
        child.close()

    def detect(self, gray_frame: np.ndarray) -> Optional[PupilSample]:
        try:
            self._conn.send(gray_frame.shape)
            self._conn.send_bytes(gray_frame.tobytes())
            result = self._conn.recv()
        except (EOFError, OSError):
            self._failures += 1
            if self._failures > _MAX_FAILURES:
                raise RuntimeError("the pupil detector process keeps dying "
                                   "(its error is printed above)") from None
            print("[pupil] the detector process died; restarting it")
            self._conn.close()
            self._start()
            return None
        self._failures = 0
        return result

    def reset(self) -> None:
        try:
            self._conn.send(_RESET)
        except OSError:
            pass            # the next detect() restarts it, which also resets
