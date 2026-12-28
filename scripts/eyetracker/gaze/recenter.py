"""One-point recenter: correct the live gaze from a look at one known point.

Used by 'o' (calibration/routine.py) and at the start of each 'f' run (app.py).
"""
import math
from typing import List, Tuple

import numpy as np

from scripts.eyetracker.gaze.base import GazeMapper


def recenter_gaze(mapper: GazeMapper, cnn, cnn_errors: List[np.ndarray],
                  pupil_xy: np.ndarray, scene_xy: np.ndarray,
                  scene_size: Tuple[int, int]) -> None:
    """Adjust the CNN and the polynomial fit, if there are any, in memory only.

    cnn_errors: predicted - true gaze per sample, in CnnGaze.predict()'s units.
    pupil_xy, scene_xy: the median pupil and point, for the polynomial."""
    if cnn is not None and cnn_errors:
        # Median error over the point, as in extras/simulate_recenter.py.
        error = np.median(cnn_errors, axis=0)
        cnn.recenter(error)
        off = np.linalg.norm(error * scene_size)
        print(f"CNN recentered: gaze was off by {off:.0f}px here.")
    if not mapper.is_fitted():
        return
    before = mapper.predict(pupil_xy)
    shift = mapper.recenter(pupil_xy, scene_xy)
    if shift is None:
        print("Recenter failed: too far from the current calibration — "
              "recalibrate with 'c'.")
        return
    print(f"Polynomial recentered: gaze was off by {math.dist(before, scene_xy):.0f}px "
          f"here (pupil shift {shift[0]:+.1f}, {shift[1]:+.1f}px).")
