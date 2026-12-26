"""Read collected calibration sessions for analysis.

A session is a directory `session_<ts>/` under `dataset_root()` containing:
- `labels.csv` — one row per accepted sample (the ground-truth pairs),
- the per-sample eye/scene frames, and
- `metadata.json` — camera intrinsics/extrinsics + provenance (sessions captured
  before the JSON-metadata change lack this; they're treated as legacy).

This is the read side of the dataset (the capture pipeline writes it). Today the
only consumer is `scripts/extras/measure_gaze_accuracy.py`, which refits the
polynomial from one session.

TODO (CNN training work — build when the training loop actually needs it):
- `load_all(root)`: glob every session's labels.csv into one DataFrame tagged
  with `session_id`, and cache a typed `combined.parquet` (rebuilt when any
  session changes) for fast whole-dataset loads. Add `pyarrow` to requirements
  when this lands — CSV stays the crash-safe capture format, Parquet is the
  consumption format.
- An image-loading layer: this module only returns the labels table; a CNN
  Dataset/DataLoader still needs to read each row's `image_path` (the eye-frame
  PNG) and join it to the label. That belongs with the training code.
- Revisit the access pattern then (per-frame vs per-fixation rows, train/val
  splits, lazy vs eager) — `load_session` may need to grow options.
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
    `corner_markers` the layout of the on-screen markers in a 'w' recording, or None;
    `labels` the per-eye-frame gaze labels (extras/label_recording.py), or None."""

    def __init__(self, session_dir: str):
        with open(os.path.join(session_dir, "metadata.json")) as f:
            self.metadata = json.load(f)
        path = os.path.join(session_dir, "clicks.csv")
        self.clicks = pd.read_csv(path) if os.path.exists(path) else None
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

    def read(self, stream: str, i: int, gray: bool = False) -> Optional[np.ndarray]:
        """Frame i as the App saw it (flipped if the App flips), or None if
        it can't be decoded."""
        row = self.frames[stream].iloc[i]
        with open(self._data[stream], "rb") as f:
            f.seek(int(row["offset"]))
            data = f.read(int(row["size"]))
        img = cv2.imdecode(np.frombuffer(data, np.uint8),
                           cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
        if img is not None and self.metadata["flip_vertical"][stream]:
            img = cv2.flip(img, 0)
        return img

    def nearest(self, stream: str, ts: float) -> int:
        """Index of the frame whose timestamp is closest to ts."""
        return int((self.frames[stream]["ts"] - ts).abs().values.argmin())
