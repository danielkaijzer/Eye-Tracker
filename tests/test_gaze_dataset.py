"""Training loader: right image for each label, and no sitting in both halves.

Runs standalone: python -m pytest tests/test_gaze_dataset.py (from the repo root).
"""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from scripts.eyetracker.gaze_dataset import GazeDataset, load_samples, sitting_folds


def _image(level):
    """Top half `level`, bottom half black, so a wrong flip shows."""
    img = np.zeros((480, 640), np.uint8)
    img[:240] = level
    return img


def _calibration(root, name, t0, superseded=()):
    d = root / name
    d.mkdir(parents=True)
    rows = []
    for fix in range(3):
        cv2.imwrite(str(d / f"fix{fix}.png"), _image(50 + 50 * fix))
        rows.append({"image_path": f"fix{fix}.png", "fixation_id": fix,
                     "pupil_x": 1.0, "pupil_y": 2.0, "timestamp": t0 + fix,
                     "scene_target_x": 192.0 * fix, "scene_target_y": 540.0})
    pd.DataFrame(rows).to_csv(d / "labels.csv", index=False)
    (d / "metadata.json").write_text(json.dumps(
        {"scene_cam": {"width": 1920, "height": 1080},
         "superseded_fixation_ids": list(superseded)}))
    return d


def _recording(root, name, wall):
    """120 fps, stored upside down; frame i has brightness i; frame 5 is unusable."""
    d = root / name
    d.mkdir(parents=True)
    n, offset, frames = 60, 0, []
    with open(d / "eye.mjpeg", "wb") as f:
        for i in range(n):
            data = cv2.imencode(".jpg", cv2.flip(_image(100 + i), 0))[1].tobytes()
            f.write(data)
            frames.append({"frame": i, "offset": offset, "size": len(data),
                           "ts": 100 + i / 120})
            offset += len(data)
    pd.DataFrame(frames).to_csv(d / "eye_frames.csv", index=False)
    pd.DataFrame({"ts": [100.0]}).to_csv(d / "target.csv", index=False)
    pd.DataFrame({"frame": range(n), "ts": [f["ts"] for f in frames],
                  "scene_x": np.arange(n) * 10.0, "scene_y": 540.0,
                  "pupil_x": 1.0, "pupil_y": 2.0, "fit_error_px": 1.0,
                  "use": [int(i != 5) for i in range(n)]}
                 ).to_csv(d / "gaze_labels.csv", index=False)
    (d / "metadata.json").write_text(json.dumps(
        {"flip_vertical": {"eye": True},
         "clock_anchor": {"monotonic_s": 100.0, "unix_s": wall},
         "cameras_at_start": {"scene": {"native_width": 1920, "native_height": 1080}}}))
    return d


def test_images_match_their_labels(tmp_path):
    _calibration(tmp_path / "cal", "session_a", 0, superseded=[1])
    _recording(tmp_path / "rec", "session_b", 10_000)
    s = load_samples(str(tmp_path / "cal"), str(tmp_path / "rec"), every_s=1 / 120)
    assert (s["source"] == "calibration").sum() == 2        # superseded one dropped
    data = GazeDataset(s, size=(64, 48))
    assert 190 * 10 / 1920 > data.gaze[:, 0].max()
    for i in range(len(data)):
        image, gaze = data[i]
        assert image.shape == (1, 48, 64) and image.dtype == gaze.dtype == np.float32
        x = gaze[0] * 1920
        level = 50 + 50 * x / 192 if s["source"][i] == "calibration" else 100 + x / 10
        assert abs(image[0, 5, 30] * 255 - level) < 3
        assert image[0, -5, 30] < 0.02                      # right way up
    assert 50 not in (data.to_px(data.gaze)[2:, 0]).round() # frame 5 left out


def test_reused_image_name_keeps_the_last_row(tmp_path):
    d = _calibration(tmp_path / "cal", "session_a", 0)
    df = pd.read_csv(d / "labels.csv")
    df.loc[0, "image_path"] = "fix2.png"
    df.to_csv(d / "labels.csv", index=False)
    s = load_samples(str(tmp_path / "cal"), str(tmp_path / "rec"))
    assert s.loc[s["path"].str.endswith("fix2.png"), "scene_x"].tolist() == [384.0]


def test_recorded_frames_are_thinned(tmp_path):
    _recording(tmp_path / "rec", "session_b", 0)
    s = load_samples(str(tmp_path / "none"), str(tmp_path / "rec"), every_s=0.1)
    assert 5 <= len(s) <= 6


def test_a_sitting_is_never_split(tmp_path):
    cal = tmp_path / "cal"
    for name, t in (("a", 0), ("b", 600), ("c", 5000), ("d", 9000)):
        _calibration(cal, f"session_{name}", t)             # a and b: one sitting
    s = load_samples(str(cal), str(tmp_path / "rec"))
    assert s.groupby("session")["sitting"].first().tolist() == [0, 0, 1, 2]
    tested = []
    for train, test in sitting_folds(s, k=3):
        assert not set(train["sitting"]) & set(test["sitting"])
        assert len(train) + len(test) == len(s)
        tested += test.index.tolist()
    assert sorted(tested) == s.index.tolist()
    with pytest.raises(ValueError):
        next(sitting_folds(s, k=4))
