"""The trained CNN in the App: same answer as in training, no dot on a
blink, and the one-point recenter.

Skipped where torch isn't installed (GitHub's checks).
"""
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.eyetracker.app import App                  # noqa: E402
from scripts.eyetracker.calibration import routine as routine_mod   # noqa: E402
from scripts.eyetracker.calibration.collector import SampleCollector    # noqa: E402
from scripts.eyetracker.calibration.routine import CalibrationRoutine   # noqa: E402
from scripts.eyetracker.calibration.targets import CenterPattern        # noqa: E402
from scripts.eyetracker.gaze.cnn import CnnGaze, GazeNet    # noqa: E402
from scripts.eyetracker.gaze.polynomial import PolynomialGazeMapper     # noqa: E402
from scripts.eyetracker.gaze.smoothing import OneEuroSmoother   # noqa: E402
from tests.test_fixation_ids import SCREEN, _FakeTargetMapper        # noqa: E402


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
    app._markers_proc = None
    assert app._predict_cnn_scene_xy() == (960, 1079)
    app.last_pupil_center = None
    assert app._predict_cnn_scene_xy() is None


def test_app_hands_gaze_frames_and_clicks_to_the_click_recenter():
    app = App.__new__(App)
    app.scene_cam = SimpleNamespace(width=1920, height=1080)
    app.cnn, app.cnn_smoother = mock.Mock(), OneEuroSmoother()
    app.cnn.predict.return_value = (0.5, 0.4)
    app.click_recenter, app._markers_proc = mock.Mock(), mock.Mock()
    app.recorder = mock.Mock()
    app.recorder.new_clicks.return_value = [(7.0, 10, 20)]
    app._markers_layout = {"marker_px": 72}
    app.last_eye_gray, app.last_eye_ts = np.zeros((480, 640), np.uint8), 6.9
    app.last_scene_frame, app.last_scene_ts = "frame", 6.8
    app.last_pupil_center = np.array([1.0, 2.0])
    app._predict_cnn_scene_xy()
    app._recenter_from_clicks()
    app.click_recenter.add_gaze.assert_called_once_with(6.9, (0.5, 0.4))
    app.click_recenter.add_frame.assert_called_once_with(6.8, "frame")
    app.click_recenter.add_clicks.assert_called_once_with(
        [(7.0, 10, 20)], app._markers_layout)


def test_recenter_corrects_the_cnn_without_a_calibration(cnn, tmp_path):
    mapper = PolynomialGazeMapper(degree=2)         # never fitted
    routine = CalibrationRoutine(
        pattern=CenterPattern(),
        collector=SampleCollector(samples=5, inliers=4, pupil_std_thresh=12.0,
                                  scene_std_thresh=10.0, warmup=0),
        target_mapper=_FakeTargetMapper(), mapper=mapper, recenter=True, cnn=cnn)
    routine.scene_size = (1920, 1080)
    eye = np.random.default_rng(0).integers(0, 255, (480, 640), np.uint8)
    frame = cv2.cvtColor(eye, cv2.COLOR_GRAY2BGR)
    with mock.patch.object(routine_mod, "begin_session",
                           return_value=(str(tmp_path), str(tmp_path / "labels.csv"))), \
         mock.patch.object(routine_mod, "write_session_metadata"):
        for _ in range(2):                          # repeating it must not add up
            routine.start(*SCREEN)
            target = routine.targets[0]
            routine.begin_capture()
            while routine.is_collecting:
                routine.tick(pupil_center=np.array([300.0, 200.0]), eye_frame=frame,
                             scene_frame=frame, confidence=1.0)
            np.testing.assert_allclose(np.array(cnn.predict(eye)) * routine.scene_size,
                                       target, atol=0.1)
    assert not routine.is_active and not mapper.is_fitted()
