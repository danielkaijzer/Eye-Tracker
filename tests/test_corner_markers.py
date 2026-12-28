"""Corner markers follow the recording and make way for a calibration.

Runs standalone: python -m tests.test_corner_markers (from the repo root).
"""
import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.eyetracker.app import App
from scripts.eyetracker.config import (
    ARUCO_IDS,
    CORNER_MARKER_IDS,
    CORNER_MARKER_PX,
    CORNER_MARKER_ZONE_PX,
)
from scripts.eyetracker.corner_markers import (
    NONE_FOUND_TEXT,
    HintTimer,
    corners_out_of_view,
    hint_text,
)


def _app(recording=True):
    app = App.__new__(App)
    app.scene_cam = mock.Mock()
    app.overlay = mock.Mock(marker_white_level=200)
    app.overlay.open.return_value = (1920, 1080)
    app.target_mapper = mock.Mock()
    app.click_recenter = mock.Mock()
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
    app.click_recenter.clear.assert_called_once()   # an 'o' beats earlier clicks


def test_not_shown_without_a_recording():
    app = _app(recording=False)
    with mock.patch("scripts.eyetracker.app.subprocess.Popen") as popen:
        app._show_corner_markers()
    popen.assert_not_called()


def test_ids_differ_from_calibration_and_cells_are_whole_pixels():
    assert not set(CORNER_MARKER_IDS) & set(ARUCO_IDS)
    assert CORNER_MARKER_PX % 6 == 0        # 4x4 cells plus the black border
    assert (CORNER_MARKER_ZONE_PX - CORNER_MARKER_PX) % 2 == 0


def _layout_and_view(dx, dy):
    """Markers of a 1920x1080 screen seen at half size, shifted by dx, dy."""
    centers = {4: (42, 42), 5: (1878, 42), 6: (1878, 1038), 7: (42, 1038)}
    sq = np.float32([[-36, -36], [36, -36], [36, 36], [-36, 36]])
    return ({"marker_px": 72, "marker_centers": {str(i): c for i, c in centers.items()}},
            {i: (sq + c) * 0.5 + (dx, dy) for i, c in centers.items()})


def test_out_of_view_is_told_apart_from_not_found():
    layout, seen = _layout_and_view(480, -100)          # top edge cut off
    size = (1920, 1080)
    assert corners_out_of_view({i: seen[i] for i in (6, 7)}, layout, size) == ["TL", "TR"]
    assert corners_out_of_view({6: seen[6]}, layout, size) == ["TL", "TR"]
    layout, seen = _layout_and_view(480, 270)           # all in view, 3 blurred
    assert corners_out_of_view({6: seen[6]}, layout, size) == []
    assert corners_out_of_view({}, layout, size) is None


def test_hint_names_the_corner_and_the_direction():
    assert hint_text([]) == ""
    assert hint_text(["TR", "TL"]) == ("Out of view: top left, top right. "
                                       "Turn head up")
    assert hint_text(["BR"]).endswith("Turn head down and right")
    assert hint_text(["TL", "TR", "BR"]).endswith("Turn head up and right")
    assert "Turn" not in hint_text(["TL", "BR"])
    assert "Turn" not in hint_text(["TL", "TR", "BR", "BL"])


def test_app_reports_what_it_sees(tmp_path):
    layout, seen = _layout_and_view(480, -100)
    app = _app()
    app.recorder.session_dir = str(tmp_path)
    app._markers_proc = mock.Mock()
    app._markers_layout, app._markers_checked_ts = None, 0.0
    app._markers_checks = app._markers_checks_ok = 0
    app.last_scene_frame = np.zeros((1080, 1920, 3), np.uint8)
    write = app._markers_proc.stdin.write
    with mock.patch("scripts.eyetracker.app.detect_markers") as detect:
        detect.return_value = ([seen[6][None], seen[7][None]], np.array([[6], [7]]))
        app._check_corner_markers()
        write.assert_not_called()           # markers.json isn't there yet
        (tmp_path / "markers.json").write_text(json.dumps(layout))
        app._markers_checked_ts = 0.0
        app._check_corner_markers()
        write.assert_called_with("TL TR\n")
        detect.return_value = ([], None)
        app._markers_checked_ts = 0.0
        app._check_corner_markers()
        write.assert_called_with("?\n")


def test_hint_waits_and_does_not_flicker():
    t = HintTimer()
    assert t.update("a", 0.0) == "" and t.update("a", 1.0) == ""
    assert t.update("", 1.2) == ""          # a glance away: starts over
    assert t.update("a", 1.4) == "" and t.update("a", 2.8) == ""
    assert t.update("a", 2.95) == "a"
    assert t.update("b", 3.2) == "a" and t.update("b", 4.1) == "a"  # held
    assert t.update("a", 4.5) == "a"
    assert t.update("b", 5.0) == "a" and t.update("b", 5.9) == "b"
    assert t.update("", 6.0) == "b" and t.update("b", 6.2) == "b"
    assert t.update("", 6.3) == "b" and t.update("", 6.8) == ""


def test_no_marker_found_waits_out_blur():
    t = HintTimer()
    assert t.update("", 0.0) == "" and t.update(None, 2.9) == ""
    assert t.update("", 3.0) == "" and t.update(None, 5.9) == ""
    assert t.update(None, 6.0) == NONE_FOUND_TEXT
    t = HintTimer()
    t.update("a", 0.0)
    assert t.update(None, 1.6) == "a"       # still what we last knew


if __name__ == "__main__":
    test_hint_names_the_corner_and_the_direction()
    test_hint_waits_and_does_not_flicker()
    test_out_of_view_is_told_apart_from_not_found()
    test_no_marker_found_waits_out_blur()
    test_hidden_when_a_calibration_starts()
    test_not_shown_without_a_recording()
    test_ids_differ_from_calibration_and_cells_are_whole_pixels()
    print("ok")
