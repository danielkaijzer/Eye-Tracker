"""Screen recorder: only changes are saved, and their times are right.

The live test draws on a private virtual X server (skipped without Xvfb).
"""
import ctypes as C
import os
import random
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from scripts.eyetracker import recording, screen_recorder
from scripts.eyetracker.dataset import Recording
from scripts.eyetracker.recording import StreamRecorder
from scripts.eyetracker.screen_recorder import ScreenWriter
from scripts.extras.check_screen_sync import delay_range


class FakeCam:
    delivers_jpeg = True
    settings = SimpleNamespace(flip_vertical=False)

    def set_frame_sink(self, sink):
        pass


def _picture(value):
    return np.full((48, 64, 3), value, np.uint8)


def _metadata(d):
    with open(os.path.join(d, "metadata.json"), "w") as f:
        f.write('{"flip_vertical": {}}')


def test_saves_changes_only():
    with tempfile.TemporaryDirectory() as d:
        w = ScreenWriter(d)
        for i, value in enumerate((10, 10, 200, 200, 200, 90)):
            w.add(_picture(value), i, i + 0.002)
        w.close()
        s = w.summary()
        assert (s["frames"], s["checks"]) == (3, 6)
        assert s["last_check_ts"] == pytest.approx(5.001) and s["longest_gap_s"] == 1.0
        _metadata(d)
        r = Recording(d)
        table = r.frames["screen"]
        np.testing.assert_allclose(table["ts"], [0.001, 2.001, 5.001])
        np.testing.assert_allclose(table["prev_ts"], [np.nan, 1.001, 4.001])
        np.testing.assert_allclose(table["grab_ms"], 2.0)
        assert [int(r.read("screen", i).mean().round()) for i in range(3)] == [10, 200, 90]
        assert [r.screen_at(t) for t in (0, 0.5, 2.001, 4.9, 99)] == [None, 0, 1, 1, 2]


def test_one_changed_pixel_is_saved():
    with tempfile.TemporaryDirectory() as d:
        w, img = ScreenWriter(d), _picture(10)
        w.add(img, 0, 0)
        changed = img.copy()
        changed[3, 5, 1] += 1
        assert w.add(changed, 1, 1)
        w.close()


def test_reads_recording_cut_off_by_a_crash():
    with tempfile.TemporaryDirectory() as d:
        w = ScreenWriter(d)
        for i in range(3):
            w.add(_picture(50 * i), i, i)
        w.close()
        path = os.path.join(d, "screen_frames.csv")
        with open(path) as f:
            text = f.read().rstrip()
        with open(path, "w") as f:
            f.write(text[:text.rindex(",")])
        _metadata(d)
        assert len(Recording(d).frames["screen"]) == 2


def test_disk_almost_full_stops_it():
    with tempfile.TemporaryDirectory() as d, \
            mock.patch.object(screen_recorder, "_FLUSH_S", -1.0), \
            mock.patch.object(screen_recorder.shutil, "disk_usage",
                              return_value=SimpleNamespace(free=0)):
        w = ScreenWriter(d)
        with pytest.raises(OSError, match="disk almost full"):
            w.add(_picture(1), 0, 0)
        w.close()


def test_delay_range_finds_a_known_delay():
    rng = random.Random(0)
    flips, t = [], 1.0
    for i in range(60):
        t += rng.uniform(0.3, 0.8)
        flips.append((t, 1 - i % 2))
    state, last, pictures = 0, None, []
    for check in np.arange(0, t + 1, 0.1):
        now = next((s for ft, s in reversed(flips) if ft + 0.012 <= check), 0)
        if last is None or now != state:
            pictures.append((check, last, now))
        state, last = now, check
    lo, hi, fit, seen = delay_range(flips, pictures)
    assert fit == seen == 60
    assert lo <= 0.012 <= hi and hi - lo < 0.01


@pytest.fixture
def display():
    if not shutil.which("Xvfb"):
        pytest.skip("needs Xvfb")
    r, w = os.pipe()
    proc = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1920x1080x24"],
                            pass_fds=[w], stderr=subprocess.DEVNULL)
    os.close(w)
    with os.fdopen(r) as f:
        number = f.readline().strip()
    with mock.patch.dict(os.environ, {"DISPLAY": f":{number}"}):
        yield
    proc.terminate()
    proc.wait()


class _Painter:
    """Fills the whole screen with one color."""

    def __init__(self):
        self.x = x = C.CDLL("libX11.so.6")
        x.XOpenDisplay.restype, x.XDefaultRootWindow.restype = C.c_void_p, C.c_ulong
        x.XDefaultRootWindow.argtypes = [C.c_void_p]
        x.XSetWindowBackground.argtypes = [C.c_void_p, C.c_ulong, C.c_ulong]
        x.XClearWindow.argtypes = [C.c_void_p, C.c_ulong]
        x.XSync.argtypes = [C.c_void_p, C.c_int]
        self.dpy = x.XOpenDisplay(None)
        self.root = x.XDefaultRootWindow(self.dpy)

    def fill(self, rgb):
        """Returns when it was on the screen: between these two times."""
        t0 = time.monotonic()
        self.x.XSetWindowBackground(self.dpy, self.root, rgb)
        self.x.XClearWindow(self.dpy, self.root)
        self.x.XSync(self.dpy, 0)
        return t0, time.monotonic()


def test_times_and_colors_on_a_real_x_server(display):
    with tempfile.TemporaryDirectory() as root, \
            mock.patch.object(recording, "start_click_log", return_value=None):
        rec = StreamRecorder({"eye": FakeCam()}, dict, root, screen=True)
        painter = _Painter()
        painter.fill(0x102030)
        d = rec.start()
        index = os.path.join(d, "screen_frames.csv")
        deadline = time.monotonic() + 20
        while not os.path.exists(index) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
        drawn = []
        for i in range(12):
            time.sleep(random.uniform(0.25, 0.35))
            value = 20 * (i + 1)
            drawn.append((*painter.fill(value << 16 | 0x2030), value))
        time.sleep(0.3)
        assert "NO SCREEN" not in rec.status()
        rec.stop()
        assert rec.screen_summary["error"] is None
        r = Recording(d)
        assert r.metadata["screen"]["screen_size"] == [1920, 1080]
        table = r.frames["screen"]
        assert len(table) == 1 + len(drawn)
        slack = rec.screen_summary["grab_ms_max"] / 2000
        for i, (t0, t1, red) in enumerate(drawn, start=1):
            row = table.iloc[i]
            assert row["prev_ts"] - slack < t1 and t0 < row["ts"] + slack
            b, g, got = r.read("screen", i)[500, 900]
            assert abs(int(got) - red) < 4 and abs(int(b) - 0x30) < 4


def test_failure_is_reported_and_the_recording_goes_on():
    with tempfile.TemporaryDirectory() as root, \
            mock.patch.object(recording, "start_click_log", return_value=None), \
            mock.patch.dict(os.environ, {"DISPLAY": ":98765"}):
        rec = StreamRecorder({"eye": FakeCam()}, dict, root, screen=True)
        d = rec.start()
        rec._screen._proc.wait(20)
        assert "NO SCREEN" in rec.status()
        rec.stop()
        assert rec.screen_summary["error"] == "no X display"
        assert "screen" not in Recording(d).frames
