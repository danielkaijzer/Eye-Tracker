"""Click log: X server time conversion, and recording without an X display.

Runs standalone: python -m tests.test_clicks (from the repo root).
"""
import os
import tempfile
from unittest import mock

from scripts.eyetracker.clicks import server_time_to_monotonic, start_click_log


def test_server_time_matches_the_monotonic_clock():
    assert server_time_to_monotonic(5_000_123, 5000.125) == 5000.123
    assert server_time_to_monotonic(5_000_126, 5000.125) == 5000.126


def test_server_time_wraps_after_49_days():
    wrap = 2**32
    now = (wrap + 50) / 1000
    assert server_time_to_monotonic(40, now) == (wrap + 40) / 1000
    assert server_time_to_monotonic(wrap - 10, now) == (wrap - 10) / 1000


def test_no_display_means_no_log_and_no_crash():
    with tempfile.TemporaryDirectory() as d, \
            mock.patch.dict(os.environ, {"DISPLAY": ":987"}):
        assert start_click_log(d) is None
        assert os.listdir(d) == []


if __name__ == "__main__":
    test_server_time_matches_the_monotonic_clock()
    test_server_time_wraps_after_49_days()
    test_no_display_means_no_log_and_no_crash()
    print("ok")
