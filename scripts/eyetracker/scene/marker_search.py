"""Place all four corner markers when some are faint or out of view.

Shared by the labeling (extras/label_recording.py) and the moving target's start
check, so a run starts when its frames can be labeled.
"""
import itertools

import cv2
import numpy as np

from scripts.eyetracker.config import ARUCO_MARKER_PX
from scripts.eyetracker.scene.aruco_dict import detect_markers, get_aruco_dict
from scripts.eyetracker.scene.aruco_homography import ArucoHomography

MAX_CORNER_MISFIT_PX = 3    # drops frames with a badly placed marker corner


def by_id(corners, ids, mapper: ArucoHomography) -> dict:
    """A detector's output as marker id -> its four corners."""
    if ids is None:
        return {}
    return {int(k): c.reshape(4, 2) for c, k in zip(corners, ids.ravel())
            if k in mapper.marker_ids}


def marker_centers(corners: dict, mapper: ArucoHomography) -> dict:
    """Marker id -> center in the scene image, for all four, from id -> the four
    corners of three or four of them. {} if no three have corners that agree on
    where the screen is. All four are used if they agree."""
    h = ARUCO_MARKER_PX / 2
    square = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    anchors = mapper.screen_anchor_points()
    seen = [k for k in mapper.marker_ids if k in corners]
    for n in (4, 3):
        best, best_misfit = {}, MAX_CORNER_MISFIT_PX
        for keep in itertools.combinations(seen, n):
            screen = np.concatenate([square + anchors[k] for k in keep])
            scene = np.concatenate([corners[k] for k in keep])
            H, _ = cv2.findHomography(screen, mapper._pixel_to_hspace(scene))
            if H is None:
                continue
            fitted = [mapper.project_via_homography(p, H) for p in screen]
            centers = {k: mapper.project_via_homography(anchors[k], H) for k in anchors}
            if None in fitted or None in centers.values():
                continue
            misfit = np.linalg.norm(np.array(fitted) - scene, axis=1).max()
            if misfit <= best_misfit:
                best, best_misfit = centers, misfit
        if best:
            return best
    return {}


def sensitive_detector() -> cv2.aruco.ArucoDetector:
    """Finds markers a dim or steeply seen screen makes faint. Slower."""
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshConstant = 3       # default 7: more contrast than they have
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
    return cv2.aruco.ArucoDetector(get_aruco_dict(), params)


def find_markers(img: np.ndarray, mapper: ArucoHomography,
                 sensitive: cv2.aruco.ArucoDetector) -> dict:
    """Marker id -> center in a gray scene image, for all four; {} if fewer than
    three can be placed. Tries harder only when the normal detector misses one."""
    found = by_id(*detect_markers(img), mapper)
    if len(found) == 4:
        return {k: c.mean(axis=0) for k, c in found.items()}
    centers = marker_centers(found, mapper)
    if centers:
        return centers
    for picture in (img, cv2.createCLAHE(4, (8, 8)).apply(img)):
        centers = marker_centers(
            by_id(*sensitive.detectMarkers(picture)[:2], mapper), mapper)
        if centers:
            return centers
    return {}
