"""Scene exposure for a moving-target run, chosen from how bright the markers look.

Used while the run waits to start, then held. As long as the cap allows, since a
steep angle makes the far markers faint, but shorter when the nearest one starts to
wash out.
"""
from typing import Optional

import numpy as np

from scripts.eyetracker.config import (
    TARGET_MARKER_WHITE,
    TARGET_SCENE_EXPOSURE_MAX,
    TARGET_SCENE_EXPOSURE_MIN,
)


def brightest_marker(gray: np.ndarray, corners: dict) -> Optional[float]:
    """White level (0-255) of the brightest marker, from id -> its four corners."""
    levels = []
    for c in corners.values():
        (x0, y0), (x1, y1) = c.min(axis=0).astype(int), c.max(axis=0).astype(int)
        patch = gray[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1]
        if patch.size:
            levels.append(np.percentile(patch, 95))
    return max(levels) if levels else None


def next_exposure(exposure: int, brightest: Optional[float]) -> int:
    """The exposure to try next; the same one if it's fine."""
    low, high = TARGET_MARKER_WHITE
    if brightest is None:       # none found, maybe washed out: go down, then start over
        new = exposure / 2 if exposure / 2 >= TARGET_SCENE_EXPOSURE_MIN else np.inf
    elif brightest > high:
        new = exposure * 0.8
    elif brightest < low:
        new = exposure * 1.15 + 1
    else:
        return exposure
    return int(np.clip(new, TARGET_SCENE_EXPOSURE_MIN, TARGET_SCENE_EXPOSURE_MAX))
