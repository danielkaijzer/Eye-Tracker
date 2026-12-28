"""Keep the CNN's recenter fresh from mouse clicks during a 'w' recording.

People look at what they click, so a click says where the gaze just was. The gaze
shortly before each click is compared with the clicked point, placed in the scene
image through the corner markers. The offset is the median over the last few
clicks, so one click made while looking elsewhere doesn't move it.
See docs/findings.md.
"""
from collections import deque
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from scripts.eyetracker.config import (
    CLICK_GAZE_WINDOW_S,
    CLICK_RECENTER_LAST,
    CLICK_RECENTER_MIN,
)
from scripts.eyetracker.scene.aruco_dict import detect_markers
from scripts.eyetracker.scene.aruco_homography import ArucoHomography
from scripts.eyetracker.scene.marker_search import MAX_CORNER_MISFIT_PX

_MIN_GAZE_SAMPLES = 3
_FRAME_GAP_S = 0.08         # keep a few scene frames, not all: 6 MB each
_MAX_FRAME_AGE_S = 0.15     # from the middle of the gaze window
_DOUBLE_CLICK_S = 0.5       # its second press says nothing new


class ClickRecenter:
    def __init__(self, cnn, target_mapper: ArucoHomography):
        self.cnn = cnn
        self._mapper = target_mapper    # for its lens calibration
        self._gaze: deque = deque(maxlen=120)       # ts, prediction without offset
        self._frames: deque = deque(maxlen=8)       # ts, scene image
        self.clear()

    def clear(self) -> None:
        """Forget earlier clicks, e.g. because 'o' is about to recenter. The
        current offset stays until there are enough new ones."""
        self._errors: deque = deque(maxlen=CLICK_RECENTER_LAST)
        self._last_press = -np.inf
        self._gaze.clear()
        self._frames.clear()

    def add_gaze(self, ts: float, uv: Tuple[float, float]) -> None:
        self._gaze.append((ts, np.array(uv) - self.cnn.offset))

    def add_frame(self, ts: float, scene: np.ndarray) -> None:
        if not self._frames or ts - self._frames[-1][0] >= _FRAME_GAP_S:
            self._frames.append((ts, scene))

    def add_clicks(self, presses: Iterable[Tuple[float, int, int]],
                   layout: Optional[dict]) -> None:
        """presses: (ts, x, y) in screen px. layout: markers.json."""
        for ts, x, y in presses:
            double = ts - self._last_press < _DOUBLE_CLICK_S
            self._last_press = ts
            error = None if double or layout is None else self._error(ts, (x, y), layout)
            if error is None:
                continue
            self._errors.append(error)
            if len(self._errors) < CLICK_RECENTER_MIN:
                continue
            # The errors don't include the offset, so replace it, not add to it.
            offset = np.median(self._errors, axis=0)
            if len(self._errors) == CLICK_RECENTER_MIN:
                print("CNN recentered from clicks; each new one updates it.")
            self.cnn.recenter(offset + self.cnn.offset)

    def _error(self, ts: float, xy, layout: dict) -> Optional[np.ndarray]:
        start, end = CLICK_GAZE_WINDOW_S
        gaze = [g for t, g in self._gaze if ts + start <= t <= ts + end]
        if len(gaze) < _MIN_GAZE_SAMPLES or not self._frames:
            return None
        middle = ts + (start + end) / 2
        t, frame = min(self._frames, key=lambda f: abs(f[0] - middle))
        if abs(t - middle) > _MAX_FRAME_AGE_S:
            return None
        point = self._place(frame, xy, layout)
        if point is None:
            return None
        h, w = frame.shape[:2]
        return np.median(gaze, axis=0) - np.array(point) / (w, h)

    def _place(self, frame: np.ndarray, xy, layout: dict):
        """A screen point in the scene image, from three or four corner markers."""
        corners, ids = detect_markers(frame)
        centers = {int(i): np.array(c) for i, c in layout["marker_centers"].items()}
        found = {} if ids is None else {
            i: c.reshape(4, 2) for i, c in zip(ids.ravel().tolist(), corners)
            if i in centers}
        if len(found) < 3:
            return None
        h = layout["marker_px"] / 2
        square = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
        screen = np.concatenate([square + centers[i] for i in found])
        scene = np.concatenate(list(found.values()))
        H, _ = cv2.findHomography(screen, self._mapper._pixel_to_hspace(scene))
        if H is None:
            return None
        fitted = [self._mapper.project_via_homography(p, H) for p in screen]
        if None in fitted or (np.linalg.norm(np.array(fitted) - scene, axis=1).max()
                              > MAX_CORNER_MISFIT_PX):
            return None
        return self._mapper.project_via_homography(xy, H)
