"""Filesystem locations for calibration artifacts.

The live mapper model lives in `calibration.json` at the package root, next to
the camera intrinsics (`scene_intrinsics.json`, `eye_intrinsics.json`). Per-session data — eye/scene
frames, `labels.csv`, and `metadata.json` — lives under
`<repo>/data/calibration/session_<timestamp>/`. Camera-rig calibrations produced
by the extrinsics jig live under `<repo>/rig_calibrations/`.
"""
import os


_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(os.path.dirname(_PACKAGE_DIR))


def calibration_path() -> str:
    """The live polynomial model restored at runtime."""
    return os.path.join(_PACKAGE_DIR, "calibration.json")


def scene_intrinsics_path() -> str:
    """Scene-cam intrinsics (K, distortion) produced by the intrinsics tool."""
    return os.path.join(_PACKAGE_DIR, "scene_intrinsics.json")


def eye_intrinsics_path() -> str:
    """Eye-cam intrinsics (K, distortion) from calibrate_eye_intrinsics.py, in
    the app's processed eye-frame geometry (cropped + resized)."""
    return os.path.join(_PACKAGE_DIR, "eye_intrinsics.json")


def dataset_root() -> str:
    """Parent dir holding every captured `session_<timestamp>/`."""
    return os.path.join(_REPO_ROOT, "data", "calibration")


def recordings_root() -> str:
    """Parent dir for full-rate recordings (recording.py). Can be a symlink to
    an external drive."""
    return os.path.join(_REPO_ROOT, "data", "recordings")


def gaze_cnn_path() -> str:
    """The trained gaze CNN the App runs, if there is one (docs/training.md)."""
    return os.path.join(_REPO_ROOT, "data", "gaze_cnn.pt")


def rig_calibrations_root() -> str:
    """Parent dir for camera-rig calibrations (intrinsics + extrinsics) from
    the extrinsics jig. One `<rig_id>.json` per jig run."""
    return os.path.join(_REPO_ROOT, "rig_calibrations")
