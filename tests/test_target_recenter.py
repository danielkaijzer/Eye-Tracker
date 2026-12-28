"""The 'f' run recenters on the dot while it rests at the center, before it moves."""
import json
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.eyetracker import app as app_mod
from scripts.eyetracker.app import App
from scripts.eyetracker.config import ARUCO_MARKER_PX, TARGET_FIRST_HOLD_S
from scripts.eyetracker.scene.aruco_homography import ArucoHomography

W, H = 1920, 1080


class _Cnn:
    """Always 0.1, 0.05 off to the lower right of the scene's middle."""
    def __init__(self):
        self.offset = np.zeros(2)

    def predict(self, gray):
        return tuple(np.array([0.6, 0.55]) + self.offset)

    def recenter(self, error):
        self.offset = self.offset - error


def _app(tmp_path):
    app = App.__new__(App)
    app.scene_cam = SimpleNamespace(width=W, height=H, exposure_value=lambda: None)
    app.cnn, app.smoother, app.cnn_smoother = _Cnn(), mock.Mock(), mock.Mock()
    app.mapper = mock.Mock()
    app.mapper.is_fitted.return_value = False
    app.recorder = SimpleNamespace(session_dir=str(tmp_path))
    app._target_proc = mock.Mock()
    app._target_waiting, app._target_faint_ok = True, False
    app._target_recenter_until, app._target_recenter = None, []
    app._target_checked_ts = float("inf")       # no previews
    app._target_frames = app._target_frames_ok = app._target_pupil_ok = 0
    app._sensitive_detector = None
    app.last_eye_gray = np.zeros((480, 640), np.uint8)
    app.last_pupil_center = np.array([300.0, 200.0])
    # The scene camera sees exactly the screen, so its center is (0.5, 0.5).
    m = ArucoHomography()
    m._has_intrinsics = False
    m.set_screen_size(W, H)
    q = ARUCO_MARKER_PX / 2
    square = np.array([[-q, -q], [q, -q], [q, q], [-q, q]])
    anchors = m.screen_anchor_points()
    m._cached_corners = [(square + anchors[i]).astype(np.float32)[None]
                         for i in m.marker_ids]
    m._cached_ids = np.array(m.marker_ids)[:, None]
    app.target_mapper = m
    (tmp_path / "target.json").write_text(json.dumps(
        {"screen": {"width": W, "height": H}}))
    return app


def _run(app, times):
    for t in times:
        with mock.patch.object(app_mod.time, "monotonic", return_value=t):
            app._send_target_status()


def test_recenters_once_after_the_first_hold(tmp_path):
    app = _app(tmp_path)
    _run(app, np.arange(0, 1, 0.05))            # waiting: nothing yet
    assert not app.cnn.offset.any() and not app._target_recenter
    (tmp_path / "target.csv").write_text("")    # the dot starts
    _run(app, 1 + np.arange(0, TARGET_FIRST_HOLD_S - 0.01, 0.05))
    assert not app.cnn.offset.any()             # not while it's still collecting
    _run(app, [1 + TARGET_FIRST_HOLD_S])
    np.testing.assert_allclose(app.cnn.predict(None), (0.5, 0.5), atol=0.005)
    after = app.cnn.offset
    _run(app, 3 + np.arange(0, 2, 0.05))        # the moving dot changes nothing
    assert app.cnn.offset is after


def test_keeps_the_old_recenter_without_a_pupil(tmp_path):
    app = _app(tmp_path)
    app.cnn.offset = np.array([0.02, 0.0])
    app.last_pupil_center = None
    (tmp_path / "target.csv").write_text("")
    _run(app, np.arange(0, 2, 0.05))
    assert app.cnn.offset.tolist() == [0.02, 0.0]
