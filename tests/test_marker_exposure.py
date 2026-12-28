"""Scene exposure from marker brightness: settles, stays capped, recovers.

Runs standalone: python -m tests.test_marker_exposure (from the repo root).
"""
import numpy as np

from scripts.eyetracker.config import TARGET_MARKER_WHITE, TARGET_SCENE_EXPOSURE_MAX
from scripts.eyetracker.scene.marker_exposure import brightest_marker, next_exposure


def _settle(level_at_10ms, start=TARGET_SCENE_EXPOSURE_MAX, steps=25):
    """Exposures tried with a camera that brightens like ours (~e^0.42) and loses
    markers that are far too bright."""
    tried = [start]
    for _ in range(steps):
        level = level_at_10ms * (tried[-1] / 100) ** 0.42
        tried.append(next_exposure(tried[-1], None if level > 300 else min(level, 255)))
    return tried


def test_faint_markers_get_the_cap():
    assert set(_settle(114)) == {TARGET_SCENE_EXPOSURE_MAX}


def test_bright_markers_settle_in_range():
    for level in (200, 230, 260, 400):
        tried = _settle(level)
        assert tried[-1] == tried[-2] < TARGET_SCENE_EXPOSURE_MAX
        low, high = TARGET_MARKER_WHITE
        assert low <= level * (tried[-1] / 100) ** 0.42 <= high


def test_no_markers_keeps_searching():
    e, seen = TARGET_SCENE_EXPOSURE_MAX, []
    for _ in range(10):
        e = next_exposure(e, None)
        seen.append(e)
    assert seen.count(TARGET_SCENE_EXPOSURE_MAX) >= 2 and min(seen) < 50


def test_brightest_marker():
    img = np.zeros((100, 200), np.uint8)
    img[10:40, 10:40], img[10:40, 150:180] = 80, 190
    box = np.array([[10, 10], [39, 10], [39, 39], [10, 39]], float)
    assert brightest_marker(img, {0: box, 1: box + [140, 0]}) == 190
    assert brightest_marker(img, {}) is None


if __name__ == "__main__":
    test_faint_markers_get_the_cap()
    test_bright_markers_settle_in_range()
    test_no_markers_keeps_searching()
    test_brightest_marker()
    print("ok")
