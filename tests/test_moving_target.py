"""Moving-target path: covers the screen, avoids the markers, moves smoothly.

Runs standalone: python -m tests.test_moving_target (from the repo root).
"""
import math

from scripts.eyetracker.config import ARUCO_QUIET_ZONE_PX, TARGET_GLIDE_PX_S
from scripts.eyetracker.moving_target import make_path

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


def test_segments_join_and_only_jumps_jump():
    path = make_path(1, W, H, 120)
    assert path[-1].t0 + path[-1].duration >= 120
    for a, b in zip(path, path[1:]):
        assert abs(a.t0 + a.duration - b.t0) < 1e-9
        assert (math.dist(a.end, b.start) > 0) == (b.kind == "jump")
        if b.kind == "glide":
            v = math.dist(b.start, b.end) / b.duration
            assert TARGET_GLIDE_PX_S[0] - 1 <= v <= TARGET_GLIDE_PX_S[1] + 1
    assert {s.kind for s in path} == {"glide", "hold", "jump"}


def test_covers_the_screen_and_repeats_with_the_seed():
    path = make_path(3, W, H, 120)
    cells = {(int(x / W * 4), int(y / H * 3)) for x, y in _positions(path)}
    assert len(cells) == 12
    assert path == make_path(3, W, H, 120) != make_path(4, W, H, 120)


if __name__ == "__main__":
    test_stays_on_screen_and_off_the_markers()
    test_segments_join_and_only_jumps_jump()
    test_covers_the_screen_and_repeats_with_the_seed()
    print("ok")
