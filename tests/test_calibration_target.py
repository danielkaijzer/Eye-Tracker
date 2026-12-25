"""Each session's metadata.json records the calibration target the user saw.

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


def test_target_recorded():
    snap = CalibrationSnapshot(
        pupil_vectors=np.zeros((0, 2)), scene_points=np.zeros((0, 2)),
        screen_points=np.zeros((0, 2)), aruco_screen_centers=np.zeros((0, 2)),
        scene_size=None, screen_size=None)
    with tempfile.TemporaryDirectory() as tmp:
        write_session_metadata(tmp, snap, None, 2)
        with open(os.path.join(tmp, "metadata.json")) as f:
            target = json.load(f)["calibration_target"]
    assert target == {"style": "bullseye", "diameter_px": 40, "cross_px": 10,
                      "center_diameter_px": 8}


if __name__ == "__main__":
    test_target_recorded()
    print("ok")
