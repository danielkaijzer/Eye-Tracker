"""Corner markers follow the recording and make way for a calibration.

Runs standalone: python -m tests.test_corner_markers (from the repo root).
"""
import sys
from types import SimpleNamespace
from unittest import mock

from scripts.eyetracker.app import App
from scripts.eyetracker.config import (
    ARUCO_IDS,
    CORNER_MARKER_IDS,
    CORNER_MARKER_PX,
    CORNER_MARKER_ZONE_PX,
)
from scripts.eyetracker.corner_markers import CORNERS, HintTimer, hint_text


def _app(recording=True):
    app = App.__new__(App)
    app.scene_cam = mock.Mock()
    app.overlay = mock.Mock(marker_white_level=200)
    app.overlay.open.return_value = (1920, 1080)
    app.target_mapper = mock.Mock()
    app.recorder = SimpleNamespace(session_dir="/x") if recording else None
    app._markers_proc = None
    return app


def test_hidden_when_a_calibration_starts():
    app = _app()
    with mock.patch("scripts.eyetracker.app.subprocess.Popen") as popen, \
            mock.patch.object(sys, "platform", "linux"):
        app._show_corner_markers()
        proc = popen.return_value
        assert app._markers_proc is proc
        assert popen.call_args[0][0][-2:] == ["--white", "200"]
        app._start_calibration(mock.Mock())
    proc.stdin.close.assert_called_once()
    assert app._markers_proc is None


def test_not_shown_without_a_recording():
    app = _app(recording=False)
    with mock.patch("scripts.eyetracker.app.subprocess.Popen") as popen:
        app._show_corner_markers()
    popen.assert_not_called()


def test_ids_differ_from_calibration_and_cells_are_whole_pixels():
    assert not set(CORNER_MARKER_IDS) & set(ARUCO_IDS)
    assert CORNER_MARKER_PX % 6 == 0        # 4x4 cells plus the black border
    assert (CORNER_MARKER_ZONE_PX - CORNER_MARKER_PX) % 2 == 0


def test_hint_names_the_corner_and_the_direction():
    assert hint_text([]) == ""
    assert hint_text(["TR", "TL"]) == ("Marker lost: top left, top right. "
                                       "Turn head up")
    assert hint_text(["BR"]).endswith("Turn head down and right")
    assert "Turn" not in hint_text(["TL", "BR"])
    assert hint_text(CORNERS) == "Scene camera can't see the screen"


def test_hint_waits_and_does_not_flicker():
    t = HintTimer()
    assert t.update("a", 0.0) == "" and t.update("a", 1.0) == ""
    assert t.update("", 1.2) == ""          # a glance away: starts over
    assert t.update("a", 1.4) == "" and t.update("a", 2.8) == ""
    assert t.update("a", 2.95) == "a"
    assert t.update("b", 3.0) == "b"        # other corner: text follows
    assert t.update("", 3.1) == "b"         # one good check isn't enough
    assert t.update("b", 3.2) == "b" and t.update("", 3.3) == "b"
    assert t.update("", 3.75) == ""


if __name__ == "__main__":
    test_hint_names_the_corner_and_the_direction()
    test_hint_waits_and_does_not_flicker()
    test_hidden_when_a_calibration_starts()
    test_not_shown_without_a_recording()
    test_ids_differ_from_calibration_and_cells_are_whole_pixels()
    print("ok")
