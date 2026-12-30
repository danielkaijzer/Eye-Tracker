"""Full-rate recorder: what goes in comes back byte-exact, losses are counted.

Runs standalone: python -m tests.test_recording (from the repo root).
"""
import json
import os
import tempfile
import time
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from scripts.eyetracker import recording
from scripts.eyetracker.dataset import Recording
from scripts.eyetracker.recording import StreamRecorder


class FakeCam:
    delivers_jpeg = True

    def __init__(self, flip=False):
        self.settings = SimpleNamespace(flip_vertical=flip)
        self.sink = None

    def set_frame_sink(self, sink):
        self.sink = sink


def _jpeg(value):
    img = np.zeros((48, 64), np.uint8)
    img[:24] = value                      # top half only, so a flip shows
    return cv2.imencode(".jpg", img)[1].tobytes()


def _info():
    return {"eye": {"fps": 120.0}, "scene": {"fps": 30.0}}


def test_round_trip_and_missing_frames():
    with tempfile.TemporaryDirectory() as root:
        eye, scene = FakeCam(), FakeCam(flip=True)
        rec = StreamRecorder({"eye": eye, "scene": scene}, _info, root)
        d = rec.start()
        times = [i / 120 for i in range(20) if i not in (7, 8)]
        for i, t in enumerate(times):
            eye.sink(_jpeg(10 * i), 100 + t, "uvc_pts", 100 + t)
        scene.sink(_jpeg(200), 100.05, "uvc_pts", 100.05)
        streams = rec.stop()
        assert eye.sink is None and not rec.is_recording
        assert streams["eye"]["frames"] == 18
        assert streams["eye"]["missing_frames"] == 2
        assert streams["eye"]["overflowed_frames"] == 0

        r = Recording(d)
        np.testing.assert_allclose(r.frames["eye"]["ts"], 100 + np.array(times),
                                   atol=1e-6)
        for i in range(18):
            assert abs(int(r.read("eye", i, gray=True)[5, 5]) - 10 * i) <= 2
        assert r.read("scene", 0, gray=True)[40, 5] > 190     # flipped back
        assert r.nearest("eye", 100 + 9 / 120) == 7           # 7 and 8 are missing
        with open(os.path.join(d, "eye.mjpeg"), "rb") as f:
            assert f.read() == b"".join(_jpeg(10 * i) for i in range(18))


def test_reads_recording_cut_off_by_a_crash():
    with tempfile.TemporaryDirectory() as root:
        eye = FakeCam()
        rec = StreamRecorder({"eye": eye}, _info, root)
        d = rec.start()
        for i in range(5):
            eye.sink(_jpeg(40 * i), i / 120, "uvc_pts", i / 120)
        rec.stop()
        path = os.path.join(d, "eye.mjpeg")
        os.truncate(path, os.path.getsize(path) - 10)
        r = Recording(d)
        assert len(r.frames["eye"]) == 4
        assert r.read("eye", 3) is not None


def test_disk_almost_full_is_reported():
    with tempfile.TemporaryDirectory() as root, \
            mock.patch.object(recording, "_FLUSH_S", -1.0):
        eye = FakeCam()
        rec = StreamRecorder({"eye": eye}, _info, root)
        rec.start()
        with mock.patch.object(recording.shutil, "disk_usage",
                               return_value=SimpleNamespace(free=0)):
            eye.sink(_jpeg(1), 0.0, "uvc_pts", 0.0)
            rec._writers["eye"]._queue.put(None)
            rec._writers["eye"]._thread.join()
        assert rec.error == "disk almost full"
        assert rec.stop()["eye"]["error"] == "disk almost full"


def test_click_count_covers_todays_recordings():
    def session(root, name, phase, presses):
        d = os.path.join(root, f"session_{name}")
        os.makedirs(d)
        with open(os.path.join(d, "metadata.json"), "w") as f:
            json.dump({"phase": phase, "clicks": None}, f)     # as after a crash
        with open(os.path.join(d, "clicks.csv"), "w") as f:
            f.write("ts,recv_ts,button,action,x,y\n"
                    + "1.0,1.0,1,press,5,5\n1.1,1.1,1,release,5,5\n" * presses)

    log = SimpleNamespace(presses=0, key_presses=0, screen_size=(1920, 1080), recent=[])
    log.close = lambda: log.presses
    with tempfile.TemporaryDirectory() as root, \
            mock.patch.object(recording, "start_click_log", return_value=log):
        today = time.strftime("%Y%m%d")
        session(root, f"{today}_000001", "recording", 3)
        session(root, f"{today}_000002", "recording", 4)
        session(root, f"{today}_000003", "moving_target", 5)
        session(root, "20200101_000001", "recording", 6)
        os.makedirs(os.path.join(root, f"session_{today}_000004"))     # no log
        rec = StreamRecorder({"eye": FakeCam()}, _info, root)
        rec.start()
        log.presses = 2
        assert rec.click_report() is None                      # on a timer
        rec._report_due = 0.0
        assert rec.click_report() == "2 mouse clicks, 9 today"
        rec._report_due = 0.0
        assert rec.click_report() is None                      # nothing new
        log.presses = 3
        assert rec.click_report() is None                      # still on the timer
        rec.stop()
        assert rec.earlier_clicks + rec.click_count == 10


if __name__ == "__main__":
    test_round_trip_and_missing_frames()
    test_reads_recording_cut_off_by_a_crash()
    test_disk_almost_full_is_reported()
    test_click_count_covers_todays_recordings()
    print("ok")
