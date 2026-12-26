"""Pupil detector in a child process: same results, and it survives a crash.

Runs standalone: python -m tests.test_pupil_process (from the repo root).
"""
import os

import numpy as np

from scripts.eyetracker.pupil.base import PupilDetector, PupilSample
from scripts.eyetracker.pupil.process import ProcessPupilDetector


class FakeDetector(PupilDetector):
    """Reports the frame's mean, counts calls since reset, dies on 255s."""

    def __init__(self):
        self.calls = 0

    def detect(self, gray_frame):
        if gray_frame.min() == 255:
            os._exit(1)
        if gray_frame.max() == 0:
            return None
        self.calls += 1
        return PupilSample((float(gray_frame.mean()), 2.5), ((1, 2), (3, 4), 5),
                           float(self.calls))

    def reset(self):
        self.calls = 0


def test_results_reset_and_restart():
    det = ProcessPupilDetector(FakeDetector)
    frame = np.full((480, 640), 7, np.uint8)
    s = det.detect(frame)
    assert s.center == (7.0, 2.5) and s.confidence == 1.0
    assert det.detect(np.zeros((480, 640), np.uint8)) is None
    assert det.detect(frame).confidence == 2.0
    assert det.detect(np.full((960, 640), 9, np.uint8)[::2]).center[0] == 9.0
    det.reset()
    assert det.detect(frame).confidence == 1.0
    assert det.detect(np.full((480, 640), 255, np.uint8)) is None     # it dies
    assert det.detect(frame).center[0] == 7.0


if __name__ == "__main__":
    test_results_reset_and_restart()
    print("ok")
