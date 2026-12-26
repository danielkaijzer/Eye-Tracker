"""The trained CNN in the App: same answer as in training, and no dot on a blink.

Skipped where torch isn't installed (GitHub's checks).
"""
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.eyetracker.app import App                  # noqa: E402
from scripts.eyetracker.gaze.cnn import CnnGaze, GazeNet    # noqa: E402
from scripts.eyetracker.gaze.smoothing import OneEuroSmoother   # noqa: E402


@pytest.fixture
def cnn(tmp_path):
    torch.manual_seed(0)
    torch.save({"model": GazeNet(24, 32).state_dict(), "image_size": [32, 24],
                "held_out_median_px": 50.0}, tmp_path / "m.pt")
    return CnnGaze(str(tmp_path / "m.pt"))


def test_prepares_the_image_like_training(cnn):
    eye = np.random.default_rng(0).integers(0, 255, (480, 640), np.uint8)
    small = cv2.resize(eye, (32, 24), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        want = cnn._model(torch.from_numpy(small)[None, None].float() / 255)[0]
    np.testing.assert_allclose(cnn.predict(eye), want.numpy(), rtol=1e-5)


def test_app_scales_to_the_scene_and_skips_blinks():
    app = App.__new__(App)
    app.scene_cam = SimpleNamespace(width=1920, height=1080)
    app.cnn = mock.Mock()
    app.cnn.predict.return_value = (0.5, 1.2)       # below the scene image
    app.cnn_smoother = OneEuroSmoother()
    app.last_eye_gray = np.zeros((480, 640), np.uint8)
    app.last_pupil_center = np.array([1.0, 2.0])
    assert app._predict_cnn_scene_xy() == (960, 1079)
    app.last_pupil_center = None
    assert app._predict_cnn_scene_xy() is None
