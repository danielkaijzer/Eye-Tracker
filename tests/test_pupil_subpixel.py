"""The pupil center must reach the gaze mapping unrounded.

Runs standalone: python -m tests.test_pupil_subpixel (from the repo root).
"""
from unittest import mock

import numpy as np

from scripts.eyetracker.app import App
from scripts.eyetracker.pupil.gating import ConfidenceGate, JumpGate
from scripts.eyetracker.pupil.pupil_labs import PupilLabsDetector


def _detector(center):
    det = PupilLabsDetector(focal_length_px=400.0)
    det._det2d, det._det3d = mock.Mock(), mock.Mock()
    det._det2d.detect.return_value = {}
    det._det3d.update_and_detect.return_value = {
        "confidence": 0.9,
        "ellipse": {"center": center, "axes": (20.0, 24.0), "angle": 10.0}}
    return det


def test_center_is_subpixel_and_drawable():
    sample = _detector((101.37, 88.62)).detect(np.zeros((480, 640), np.uint8))
    assert sample.center == (101.37, 88.62)
    assert sample.center_px == (101, 89)
    assert all(type(v) is int for v in sample.center_px)


def test_app_keeps_subpixel_center():
    app = App.__new__(App)
    app.pupil = _detector((101.37, 88.62))
    app.conf_gate = ConfidenceGate(threshold=0.25)
    app.jump_gate = JumpGate(threshold_px=400.0, buffer_size=7)
    app.display = mock.Mock()
    app.recorder = None
    app._exposure_overlay_text = lambda: ""
    app._process_eye_frame(np.zeros((480, 640, 3), np.uint8))    # also draws it
    np.testing.assert_allclose(app.last_pupil_center, (101.37, 88.62))


if __name__ == "__main__":
    test_center_is_subpixel_and_drawable()
    test_app_keeps_subpixel_center()
    print("ok")
