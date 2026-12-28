"""Clicks recenter the CNN: from the third on, one odd click changes little."""
import cv2
import numpy as np
import pytest

from scripts.eyetracker.config import CORNER_MARKER_IDS, CORNER_MARKER_PX
from scripts.eyetracker.gaze.click_recenter import ClickRecenter
from scripts.eyetracker.scene.aruco_dict import get_aruco_dict
from scripts.eyetracker.scene.aruco_homography import ArucoHomography

W, H = 1920, 1080
CENTERS = [(60, 60), (W - 60, 60), (W - 60, H - 60), (60, H - 60)]
LAYOUT = {"marker_px": CORNER_MARKER_PX,
          "marker_centers": {str(i): c for i, c in zip(CORNER_MARKER_IDS, CENTERS)}}
OFF = np.array([0.05, -0.03])       # the CNN's constant error


class _Cnn:
    offset = np.zeros(2)

    def recenter(self, error):
        self.offset = self.offset - error


@pytest.fixture
def scene():
    """The scene camera sees exactly the screen."""
    img = np.full((H, W, 3), 255, np.uint8)
    for i, (x, y) in zip(CORNER_MARKER_IDS, CENTERS):
        m = cv2.aruco.generateImageMarker(get_aruco_dict(), i, CORNER_MARKER_PX)
        r = CORNER_MARKER_PX // 2
        img[y - r:y + r, x - r:x + r] = m[..., None]
    return img


@pytest.fixture
def clicks():
    mapper = ArucoHomography()
    mapper._has_intrinsics = False
    return ClickRecenter(_Cnn(), mapper)


def _click(c, scene, ts, x, y, looking_at=None, pupil=True):
    """Look at a point (the clicked one, unless given) and click."""
    true = np.array(looking_at or (x, y)) / (W, H)
    for t in np.arange(ts - 0.6, ts, 0.033):
        if pupil:
            c.add_gaze(t, tuple(true + OFF + c.cnn.offset))
        c.add_frame(t, scene)
    c.add_clicks([(ts, x, y)], LAYOUT)


def test_recenters_from_the_third_click_and_does_not_add_up(clicks, scene):
    for i, (x, y) in enumerate([(300, 300), (1500, 400), (900, 800), (400, 700)]):
        _click(clicks, scene, 10 + 2 * i, x, y)
        want = -OFF if i >= 2 else (0, 0)
        np.testing.assert_allclose(clicks.cnn.offset, want, atol=0.002)


def test_one_click_while_looking_elsewhere_is_outvoted(clicks, scene):
    for i in range(5):
        _click(clicks, scene, 10 + 2 * i, 900, 500, (200, 200) if i == 1 else None)
    np.testing.assert_allclose(clicks.cnn.offset, -OFF, atol=0.002)


def test_ignores_blinks_double_clicks_and_hidden_markers(clicks, scene):
    _click(clicks, scene, 10, 900, 500)
    clicks.add_clicks([(10.2, 900, 500)], LAYOUT)           # double click
    _click(clicks, scene, 12, 900, 500, pupil=False)
    _click(clicks, np.full_like(scene, 255), 14, 900, 500)  # no markers in view
    assert len(clicks._errors) == 1 and not clicks.cnn.offset.any()


def test_clear_keeps_the_offset_until_there_are_new_clicks(clicks, scene):
    for i in range(3):
        _click(clicks, scene, 10 + 2 * i, 900, 500)
    clicks.clear()
    clicks.cnn.offset = np.array([0.1, 0.1])                # 'o' recentered
    _click(clicks, scene, 20, 900, 500)
    assert clicks.cnn.offset.tolist() == [0.1, 0.1]
