"""Frame selection for gaze labels (extras/label_recording.py).

Runs standalone: python -m tests.test_label_recording (from the repo root).
"""
import cv2
import numpy as np

from scripts.eyetracker.scene.marker_search import (
    find_markers,
    marker_centers,
    sensitive_detector,
)
from scripts.extras.label_recording import (
    OFF_TARGET_PX,
    _bracketed,
    _near,
    fit_error,
)
from scripts.eyetracker.config import ARUCO_MARKER_PX
from scripts.eyetracker.scene.aruco_dict import detect_markers, get_aruco_dict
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


def _view():
    """A mapper, a made-up view of the screen as a homography, and each marker's
    corners in it."""
    mapper = ArucoHomography()
    mapper.set_screen_size(1920, 1080)
    # In the units the mapper solves in: pixels, or normalized with a known lens.
    scale, x, y = (1 / 1900, -0.3, -0.2) if mapper._has_intrinsics else (1, 300, 200)
    H = np.array([[0.6 * scale, 0.02 * scale, x], [0.01 * scale, 0.62 * scale, y],
                  [2e-5, 3e-5, 1]])
    h = ARUCO_MARKER_PX / 2
    corners = {k: np.array([mapper.project_via_homography((x + dx, y + dy), H)
                            for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))])
               for k, (x, y) in mapper.screen_anchor_points().items()}
    want = {k: mapper.project_via_homography(p, H)
            for k, p in mapper.screen_anchor_points().items()}
    return mapper, corners, want


def _assert_centers(got, want, atol):
    assert set(got) == set(want)
    for k in want:
        np.testing.assert_allclose(got[k], want[k], atol=atol)


def test_three_markers_place_the_fourth_and_bad_corners_are_dropped():
    mapper, corners, want = _view()
    bad = corners[0] + [[15, 0], [0, 0], [0, 0], [0, 0]]
    _assert_centers(marker_centers({**corners, 0: bad}, mapper), want, 0.1)
    three = {k: c for k, c in corners.items() if k != 1}
    _assert_centers(marker_centers(three, mapper), want, 0.1)
    assert marker_centers({**three, 0: bad}, mapper) == {}
    assert marker_centers({2: corners[2], 3: corners[3]}, mapper) == {}


def test_finds_faint_markers():
    mapper, corners, want = _view()
    img = np.zeros((1080, 1920), np.uint8)
    n = ARUCO_MARKER_PX
    source = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32)
    for k, c in corners.items():
        marker = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(get_aruco_dict(), k, n),
                                    10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
        M = cv2.getPerspectiveTransform(source + 10, c.astype(np.float32))
        faint = marker // (32 if k in (2, 3) else 2)    # white at 7 of 255, or 127
        img = np.maximum(img, cv2.warpPerspective(faint, M, (1920, 1080)))
    assert len(detect_markers(img)[1]) == 2
    _assert_centers(find_markers(img, mapper, sensitive_detector()), want, 1.5)


if __name__ == "__main__":
    test_near_pads_both_sides()
    test_bracketed_needs_markers_on_both_sides()
    test_fit_error_flags_looking_away()
    test_three_markers_place_the_fourth_and_bad_corners_are_dropped()
    test_finds_faint_markers()
    print("ok")
