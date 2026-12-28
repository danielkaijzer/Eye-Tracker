"""Moving-target path: covers the screen, avoids the markers, moves smoothly.

Runs standalone: python -m tests.test_moving_target (from the repo root).
"""
import math

import numpy as np

from scripts.eyetracker.config import ARUCO_QUIET_ZONE_PX, TARGET_GLIDE_PX_S
from scripts.eyetracker.moving_target import Status, make_path, preview_line

W, H = 1920, 1080


def _positions(path, dt=0.01):
    for s in path:
        for k in range(int(s.duration / dt) + 1):
            yield s.at(s.t0 + k * dt)


def test_stays_on_screen_and_off_the_markers():
    q = ARUCO_QUIET_ZONE_PX + 20        # bullseye radius
    for seed in range(20):
        for x, y in _positions(make_path(seed, W, H, 120)):
            assert 20 <= x <= W - 20 and 20 <= y <= H - 20
            assert not ((x < q or x > W - q) and (y < q or y > H - q))


def test_never_jumps_and_keeps_to_the_speed_range():
    path = make_path(1, W, H, 120)
    assert path[-1].t0 + path[-1].duration >= 120
    for a, b in zip(path, path[1:]):
        assert abs(a.t0 + a.duration - b.t0) < 1e-9
        assert a.end == b.start
        if b.kind == "glide":
            v = math.dist(b.start, b.end) / b.duration
            assert TARGET_GLIDE_PX_S[0] - 1 <= v <= TARGET_GLIDE_PX_S[1] + 1
    assert {s.kind for s in path} == {"glide", "hold"}


def test_covers_the_screen_and_repeats_with_the_seed():
    path = make_path(3, W, H, 120)
    cells = {(int(x / W * 4), int(y / H * 3)) for x, y in _positions(path)}
    assert len(cells) == 12
    assert path == make_path(3, W, H, 120) != make_path(4, W, H, 120)


def test_blink_does_not_restart_countdown():
    s = Status()
    for t in (0.0, 1.0):
        s.feed("pupil not detected", t)
    assert s.ok_for(1.0) == 0
    for t in np.arange(2.0, 6.0, 0.1):
        s.feed("pupil not detected" if 3.0 < t < 3.3 else "ok", t)
    assert abs(s.ok_for(5.9) - 3.9) < 0.01
    s.feed("pupil not detected", 6.5)
    assert s.ok_for(6.5) == 0
    s.feed("ok", 6.6)
    assert s.ok_for(6.6) == 0


def test_preview_survives_the_pipe():
    s, img = Status(), np.full((30, 40, 3), 90, np.uint8)
    s.feed(preview_line("scene", img).strip(), 0.0)
    assert s.previews["scene"].shape == img.shape
    assert abs(int(s.previews["scene"].mean()) - 90) <= 1
    assert s.text == "starting"


if __name__ == "__main__":
    test_stays_on_screen_and_off_the_markers()
    test_never_jumps_and_keeps_to_the_speed_range()
    test_covers_the_screen_and_repeats_with_the_seed()
    test_blink_does_not_restart_countdown()
    test_preview_survives_the_pipe()
    print("ok")
