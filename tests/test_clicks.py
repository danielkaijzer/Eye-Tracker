"""Click log: X server time conversion, and recording without an X display.

Runs standalone: python -m tests.test_clicks (from the repo root).
"""
import csv
import io
import os
import tempfile
from unittest import mock

from scripts.eyetracker.clicks import (ClickLogger, server_time_to_monotonic,
                                        start_click_log)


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


def test_cursor_rows_only_when_it_moved():
    log = ClickLogger.__new__(ClickLogger)      # no X display needed
    log._cursor_file = io.StringIO()
    log._cursor_csv = csv.writer(log._cursor_file)
    log._cursor_xy, log._cursor_flush = None, 0.0
    positions = iter([(10, 20), (10, 20), (11, 20)])
    log._pointer = lambda: next(positions)
    for ts in (1.0, 1.004, 1.008):
        log._moved_ts = ts
        log._log_cursor()
        assert log._moved_ts is None
    assert log._cursor_file.getvalue().split() == ["1.000,10,20", "1.008,11,20"]


if __name__ == "__main__":
    test_server_time_matches_the_monotonic_clock()
    test_server_time_wraps_after_49_days()
    test_no_display_means_no_log_and_no_crash()
    test_cursor_rows_only_when_it_moved()
    print("ok")
