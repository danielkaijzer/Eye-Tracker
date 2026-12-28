"""Frame selection for gaze labels (extras/label_recording.py).

Runs standalone: python -m tests.test_label_recording (from the repo root).
"""
import numpy as np

from scripts.extras.label_recording import (
    OFF_TARGET_PX,
    _bracketed,
    _near,
    add_missing_center,
    fit_error,
)
from scripts.eyetracker.config import ARUCO_MARKER_PX
from scripts.eyetracker.scene.aruco_homography import ArucoHomography


def test_near_pads_both_sides():
    ts = np.arange(10) * 0.1
    got = _near(ts, np.array([0.5]), 0.11)
    assert np.flatnonzero(got).tolist() == [4, 5, 6]
    assert not _near(ts, np.array([]), 0.11).any()


def test_bracketed_needs_markers_on_both_sides():
    good = np.array([0.0, 0.03, 0.06, 0.20, 0.23])
    ts = np.array([-0.01, 0.01, 0.05, 0.10, 0.21, 0.30])
    assert _bracketed(ts, good, 0.07).tolist() == [False, True, True, False,
                                                   True, False]


def test_fit_error_flags_looking_away():
    ts = np.arange(6000) / 120
    pupil = np.stack([300 + 40 * np.sin(ts * 0.9), 240 + 30 * np.cos(ts * 1.3)], 1)
    dx, dy = (pupil - [300, 240]).T
    scene = np.stack([900 + 12 * dx + 0.03 * dx * dy, 500 + 11 * dy], axis=1)
    away = (ts > 20) & (ts < 21)
    pupil[away] += [15, 0]                  # ~180 scene px off
    usable = np.ones(len(ts), bool)
    usable[:100] = False
    err = fit_error(pupil, scene, ts, usable)
    assert np.isnan(err[:100]).all()
    assert (err[away] > OFF_TARGET_PX).all()
    assert (err[usable & ~away] < 10).all()


def test_missing_marker_is_placed_from_the_other_three():
    mapper = ArucoHomography()
    mapper.set_screen_size(1920, 1080)
    # Any view of the screen, straight in the units the mapper solves in.
    scale = 1 if not mapper._has_intrinsics else 1 / 1900
    offset = np.array([300, 200]) if scale == 1 else np.array([-0.3, -0.2])
    H = np.array([[0.6 * scale, 0.02 * scale, offset[0]],
                  [0.01 * scale, 0.62 * scale, offset[1]], [2e-5, 3e-5, 1]])
    h = ARUCO_MARKER_PX / 2
    corners = {k: np.array([mapper.project_via_homography((x + dx, y + dy), H)
                            for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))])
               for k, (x, y) in mapper.screen_anchor_points().items()}
    want = mapper.project_via_homography(mapper.screen_anchor_points()[1], H)
    three = {k: c for k, c in corners.items() if k != 1}
    np.testing.assert_allclose(add_missing_center(three, mapper)[1], want, atol=0.1)

    three[0] = three[0] + [[15, 0], [0, 0], [0, 0], [0, 0]]     # one bad corner
    assert 1 not in add_missing_center(three, mapper)
    del three[0]
    assert set(add_missing_center(three, mapper)) == {2, 3}


if __name__ == "__main__":
    test_near_pads_both_sides()
    test_bracketed_needs_markers_on_both_sides()
    test_fit_error_flags_looking_away()
    test_missing_marker_is_placed_from_the_other_three()
    print("ok")
