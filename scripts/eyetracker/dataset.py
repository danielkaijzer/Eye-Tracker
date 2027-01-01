"""Read collected calibration sessions for analysis.

A session is a directory `session_<ts>/` under `dataset_root()` containing:
- `labels.csv` — one row per accepted sample (the ground-truth pairs),
- the per-sample eye/scene frames, and
- `metadata.json` — camera intrinsics/extrinsics + provenance (sessions captured
  before the JSON-metadata change lack this; they're treated as legacy).

This is the read side of the dataset (the capture pipeline writes it).
`gaze_dataset.py` builds on it for CNN training.
"""
import glob
import json
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from scripts.eyetracker.calibration.paths import dataset_root


def session_dirs(root: Optional[str] = None) -> List[str]:
    """Every `session_<ts>/` under `root` (default `dataset_root()`), sorted."""
    base = root if root is not None else dataset_root()
    return sorted(
        d for d in glob.glob(os.path.join(base, "session_*"))
        if os.path.isdir(d)
    )


def load_session(session_dir: str) -> Tuple[Optional[dict], pd.DataFrame]:
    """Return (metadata, labels). `metadata` is None for legacy sessions with no
    metadata.json. `labels` gains a `session_id` column for joins/concats."""
    df = pd.read_csv(os.path.join(session_dir, "labels.csv"))
    df["session_id"] = os.path.basename(os.path.normpath(session_dir))
    meta_path = os.path.join(session_dir, "metadata.json")
    metadata = None
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            metadata = json.load(f)
    return metadata, df


class Recording:
    """A full-rate recording (recording.py). `frames["eye"]` / `["scene"]` are
    the per-frame tables; read(stream, i) decodes frame i. `target` is the
    moving dot's per-draw log (moving_target.py), or None;
    `clicks` the mouse button presses and releases (clicks.py), or None;
    `cursor` the mouse cursor's path (clicks.py), or None;
    `keys` the times of key presses, not which keys (clicks.py), or None if not logged;
    `corner_markers` the layout of the on-screen markers in a 'w' recording, or None;
    `labels` the per-eye-frame gaze labels (extras/label_recording.py), or None.
    If the screen was recorded (screen_recorder.py), `frames["screen"]` has a row per
    change, not at a fixed rate: use screen_at, not nearest."""

    def __init__(self, session_dir: str):
        with open(os.path.join(session_dir, "metadata.json")) as f:
            self.metadata = json.load(f)
        path = os.path.join(session_dir, "clicks.csv")
        self.clicks = pd.read_csv(path) if os.path.exists(path) else None
        path = os.path.join(session_dir, "cursor.csv")
        self.cursor = pd.read_csv(path) if os.path.exists(path) else None
        path = os.path.join(session_dir, "keys.csv")
        self.keys = pd.read_csv(path) if os.path.exists(path) else None
        path = os.path.join(session_dir, "markers.json")
        self.corner_markers = None
        if os.path.exists(path):
            with open(path) as f:
                self.corner_markers = json.load(f)
        path = os.path.join(session_dir, "target.csv")
        self.target = pd.read_csv(path) if os.path.exists(path) else None
        path = os.path.join(session_dir, "gaze_labels.csv")
        self.labels = (pd.read_csv(path, keep_default_na=False,
                                   na_values={"scene_x": "", "scene_y": "",
                                              "pupil_x": "", "pupil_y": "",
                                              "fit_error_px": ""})
                       if os.path.exists(path) else None)
        self.frames = {}
        self._data = {}
        for name in self.metadata["flip_vertical"]:
            path = os.path.join(session_dir, f"{name}.mjpeg")
            df = pd.read_csv(os.path.join(session_dir, f"{name}_frames.csv"))
            # After a crash the last rows can be cut off or point past the data.
            df = df[df["offset"] + df["size"] <= os.path.getsize(path)]
            self.frames[name] = df.dropna().reset_index(drop=True)
            self._data[name] = path
        path = os.path.join(session_dir, "screen.mjpeg")
        if os.path.exists(path):
            df = pd.read_csv(os.path.join(session_dir, "screen_frames.csv"))
            df = df.dropna(subset=["grab_ms"])      # cut off; prev_ts may be empty
            df = df[df["offset"] + df["size"] <= os.path.getsize(path)]
            self.frames["screen"] = df.reset_index(drop=True)
            self._data["screen"] = path

    def read(self, stream: str, i: int, gray: bool = False) -> Optional[np.ndarray]:
        """Frame i as the App saw it (flipped if the App flips), or None if
        it can't be decoded."""
        row = self.frames[stream].iloc[i]
        with open(self._data[stream], "rb") as f:
            f.seek(int(row["offset"]))
            data = f.read(int(row["size"]))
        img = cv2.imdecode(np.frombuffer(data, np.uint8),
                           cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
        if img is not None and self.metadata["flip_vertical"].get(stream):
            img = cv2.flip(img, 0)
        return img

    def nearest(self, stream: str, ts: float) -> int:
        """Index of the frame whose timestamp is closest to ts."""
        return int((self.frames[stream]["ts"] - ts).abs().values.argmin())

    def screen_at(self, ts: float) -> Optional[int]:
        """Index of the last screen picture taken at or before ts, or None before
        the first. The screen may already have changed if ts is after the next
        picture's prev_ts."""
        i = int(np.searchsorted(self.frames["screen"]["ts"].to_numpy(), ts, "right"))
        return i - 1 if i else None
