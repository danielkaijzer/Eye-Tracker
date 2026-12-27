"""Training data for the gaze CNN: eye image in, gaze point (scene px) out.

    samples = load_samples()
    for train, test in sitting_folds(samples):
        data = GazeDataset(train)       # works in a torch DataLoader as is
        image, gaze = data[0]

Combines the calibration sessions with the labeled moving-target recordings
(run extras/label_recording.py on those first). Needs no torch.

Split with sitting_folds, never at random: frames from one sitting are nearly
identical, so a random split tests on what it trained on.

To train on another computer, pack the data into one file here and copy it over
(it's images of your eye: keep it off GitHub):

    python -m scripts.eyetracker.gaze_dataset       # -> data/gaze_training.npz
"""
import argparse
import io
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from scripts.eyetracker.calibration.paths import dataset_root, recordings_root
from scripts.eyetracker.dataset import Recording, load_session, session_dirs

# Sessions closer together than this may share one headset placement, so they
# count as one sitting. Fits still carried over between some ~12 min apart.
SITTING_GAP_S = 15 * 60


def _calibration_samples(session: str) -> Optional[pd.DataFrame]:
    meta, df = load_session(session)
    if meta is None or df.empty:
        return None             # aborted
    df = df[~df["fixation_id"].isin(meta.get("superseded_fixation_ids") or [])]
    # Early sessions reused image names: the file holds the last one written.
    df = df.drop_duplicates("image_path", keep="last")
    return pd.DataFrame({
        "source": "calibration", "time": df["timestamp"],
        "path": [os.path.join(session, p) for p in df["image_path"]],
        "offset": 0, "size": 0, "flip": False,      # saved as the App saw it
        "pupil_x": df["pupil_x"], "pupil_y": df["pupil_y"],
        "scene_x": df["scene_target_x"], "scene_y": df["scene_target_y"],
        "scene_w": meta["scene_cam"]["width"], "scene_h": meta["scene_cam"]["height"]})


def _recording_samples(session: str, every_s: float) -> Optional[pd.DataFrame]:
    if not os.path.exists(os.path.join(session, "target.csv")):
        return None             # no known gaze points
    rec = Recording(session)
    if rec.labels is None:
        print(f"[data] {session} skipped: run scripts.extras.label_recording on it")
        return None
    df = rec.labels[rec.labels["use"] == 1]
    df = df[~(df["ts"] // every_s).duplicated()]
    frames = rec.frames["eye"].loc[df["frame"]]
    clock = rec.metadata["clock_anchor"]
    scene = rec.metadata["cameras_at_start"]["scene"]
    return pd.DataFrame({
        "source": "moving_target",
        "time": df["ts"] + clock["unix_s"] - clock["monotonic_s"],
        "path": os.path.join(session, "eye.mjpeg"),
        "offset": frames["offset"].to_numpy(), "size": frames["size"].to_numpy(),
        "flip": bool(rec.metadata["flip_vertical"]["eye"]),
        "pupil_x": df["pupil_x"], "pupil_y": df["pupil_y"],
        "scene_x": df["scene_x"], "scene_y": df["scene_y"],
        "scene_w": scene["native_width"], "scene_h": scene["native_height"]})


def load_samples(calibration: Optional[str] = None, recordings: Optional[str] = None,
                 every_s: float = 0.1) -> pd.DataFrame:
    """One row per eye image with a known gaze point, in time order.

    every_s: take one recorded frame per this long; at 120 fps neighbors are
    nearly the same image. `sitting` numbers the sittings (SITTING_GAP_S)."""
    tables = []
    for d in session_dirs(calibration or dataset_root()):
        tables.append((d, _calibration_samples(d)))
    for d in session_dirs(recordings or recordings_root()):
        tables.append((d, _recording_samples(d, every_s)))
    tables = [t.assign(session=os.path.basename(d)) for d, t in tables
              if t is not None and len(t)]
    if not tables:
        raise ValueError("no labeled sessions found")
    df = pd.concat(tables).sort_values("time", kind="stable").reset_index(drop=True)
    df["sitting"] = (df["time"].diff() > SITTING_GAP_S).cumsum()
    return df


def sitting_folds(samples: pd.DataFrame, k: int = 5
                  ) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
    """k (train, test) splits; each sitting is in exactly one test set. Folds
    are balanced by sample count, and the same samples give the same folds."""
    counts = samples["sitting"].value_counts().sort_index()
    if len(counts) < k:
        raise ValueError(f"{k} folds need {k} sittings; there are {len(counts)}")
    fold, load = {}, [0] * k
    for sitting, n in counts.sort_values(ascending=False, kind="stable").items():
        f = load.index(min(load))
        fold[sitting] = f
        load[f] += n
    of = samples["sitting"].map(fold)
    for f in range(k):
        yield samples[of != f], samples[of == f]


def read_eye(row) -> np.ndarray:
    """A sample's full-size gray eye image, the way up the App sees it."""
    with open(row.path, "rb") as f:
        f.seek(int(row.offset))
        data = f.read(int(row.size) or -1)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"can't decode {row.path} at {row.offset}")
    return cv2.flip(img, 0) if row.flip else img


class GazeDataset:
    """Indexable (image, gaze) pairs, all decoded up front (19 kB each at the
    default size).

    image: float32 (1, height, width), 0-1. gaze: float32 (x, y) as a fraction
    of the scene image; to_px() converts back."""

    def __init__(self, samples: pd.DataFrame, size: Tuple[int, int] = (160, 120),
                 images: Optional[np.ndarray] = None):
        self.samples = samples.reset_index(drop=True)
        self.scene_size = self.samples[["scene_w", "scene_h"]].to_numpy(np.float32)
        self.gaze = (self.samples[["scene_x", "scene_y"]].to_numpy(np.float32)
                     / self.scene_size)
        if images is not None:
            self.images = images
            return
        with ThreadPoolExecutor() as pool:      # OpenCV releases the GIL
            self.images = np.stack(list(pool.map(
                lambda row: cv2.resize(read_eye(row), size,
                                       interpolation=cv2.INTER_AREA),
                self.samples.itertuples())))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.images[i][None].astype(np.float32) / 255, self.gaze[i]

    def to_px(self, gaze: np.ndarray) -> np.ndarray:
        """Predictions for every sample, in order, as scene px."""
        return gaze * self.scene_size

    def save(self, path: str) -> None:
        """Everything training needs in one file; no paths into this machine."""
        table = self.samples.drop(columns=["path", "offset", "size", "flip"])
        np.savez(path, images=self.images, samples=table.to_csv(index=False))

    @classmethod
    def load(cls, path: str) -> "GazeDataset":
        with np.load(path) as f:
            samples = pd.read_csv(io.StringIO(str(f["samples"])))
            return cls(samples, images=f["images"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack the training data into one file.")
    ap.add_argument("--out", default=os.path.join("data", "gaze_training.npz"))
    ap.add_argument("--width", type=int, default=160, help="image width (4:3)")
    ap.add_argument("--every", type=float, default=0.1,
                    help="seconds between frames taken from a recording")
    a = ap.parse_args()
    data = GazeDataset(load_samples(every_s=a.every), (a.width, a.width * 3 // 4))
    data.save(a.out)
    print(f"{a.out}: {len(data)} samples, {data.samples['sitting'].nunique()} "
          f"sittings, {os.path.getsize(a.out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
