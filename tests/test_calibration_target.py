"""The calibration target's style is recorded in each session's metadata.json.

Runs standalone: python -m tests.test_calibration_target (from the repo root).
"""
import json
import os
import tempfile

import numpy as np

from scripts.eyetracker.calibration.persistence import (
    CalibrationSnapshot,
    write_session_metadata,
)
from scripts.eyetracker.display.tk_overlay import TkCalibrationOverlay


def _metadata(target_info):
    snap = CalibrationSnapshot(
        pupil_vectors=np.zeros((0, 2)), scene_points=np.zeros((0, 2)),
        screen_points=np.zeros((0, 2)), aruco_screen_centers=np.zeros((0, 2)),
        scene_size=None, screen_size=None, target_info=target_info)
    with tempfile.TemporaryDirectory() as tmp:
        write_session_metadata(tmp, snap, None, 2)
        with open(os.path.join(tmp, "metadata.json")) as f:
            return json.load(f)


def test_target_style_recorded_and_toggles():
    overlay = TkCalibrationOverlay(target_mapper=None)    # no window opened
    styles = []
    for _ in range(3):
        info = overlay.target_info()
        assert _metadata(info)["calibration_target"] == info
        assert ("center_diameter_px" in info) == (info["style"] == "bullseye")
        styles.append(info["style"])
        overlay.toggle_target_style()
    assert styles == ["bullseye", "dot", "bullseye"]


if __name__ == "__main__":
    test_target_style_recorded_and_toggles()
    print("ok")
