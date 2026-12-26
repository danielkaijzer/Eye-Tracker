"""OpenCVCamera warns when the driver doesn't give the requested mode.

Runs standalone: python -m tests.test_capture_mode (from the repo root).
"""
import contextlib
import io
from unittest import mock

import cv2

from scripts.eyetracker.cameras.opencv_source import CameraSettings, OpenCVCamera


def _check(width=640, height=480, fps=120.0, fourcc="MJPG"):
    cam = OpenCVCamera(0, CameraSettings(request_width=640, request_height=480,
                                         request_fps=120))
    cam.width, cam.height = width, height
    props = {cv2.CAP_PROP_FPS: fps,
             cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*fourcc))}
    cam._cap = mock.Mock()
    cam._cap.get.side_effect = props.get
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cam._check_mode()
    return cam, out.getvalue()


def test_silent_when_mode_matches():
    cam, out = _check()
    assert out == ""
    assert cam.capture_mode()["pixel_format"] == "MJPG"


def test_warns_on_each_mismatch():
    assert "fps 100 (wanted 120)" in _check(fps=100.0)[1]
    assert "width 1280 (wanted 640)" in _check(width=1280, height=800)[1]
    assert "format YUYV" in _check(fourcc="YUYV")[1]


def test_measured_fps():
    cam, _ = _check()
    assert cam.capture_mode()["fps"] is None
    cam._recent_ts.extend(i / 120.6 for i in range(200))
    assert cam.capture_mode()["fps"] == 120.6


if __name__ == "__main__":
    test_silent_when_mode_matches()
    test_warns_on_each_mismatch()
    test_measured_fps()
    print("ok")
