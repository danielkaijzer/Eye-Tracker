"""Training end to end on made-up eyes: a dark dot whose place gives the gaze.

Skipped where torch isn't installed (GitHub's checks).
"""
import sys

import numpy as np
import pandas as pd
import pytest

from scripts.eyetracker.gaze_dataset import GazeDataset

torch = pytest.importorskip("torch")
from scripts.extras import train_gaze_cnn as T      # noqa: E402


def _data(n=200, sittings=2):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(8, 24, n), rng.uniform(6, 18, n)
    yy, xx = np.mgrid[:24, :32]
    d2 = (xx - x[:, None, None]) ** 2 + (yy - y[:, None, None]) ** 2
    images = np.where(d2 < 9, 20, 150).astype(np.uint8)
    samples = pd.DataFrame({
        "source": "made up", "time": np.arange(n) * 1.0, "session": "s",
        "path": "/secret/place", "offset": 0, "size": 0, "flip": False,
        "sitting": np.arange(n) % sittings, "pupil_x": x, "pupil_y": y,
        "scene_x": x * 60.0, "scene_y": y * 45.0, "scene_w": 1920, "scene_h": 1080})
    return GazeDataset(samples, images=images)


def test_pack_round_trip(tmp_path):
    data, path = _data(), str(tmp_path / "d.npz")
    data.save(path)
    back = GazeDataset.load(path)
    assert (back.images == data.images).all()
    np.testing.assert_allclose(back.gaze, data.gaze, rtol=1e-6)
    assert "path" not in back.samples


def test_augment_moves_the_picture_only():
    x = torch.zeros(64, 1, 48, 64)
    x[:, :, 24, 32] = 1
    out = T.augment(x)
    assert out.shape == x.shape
    peaks = out.flatten(1).argmax(1)
    assert len(peaks.unique()) > 10
    m = round(T.MAX_SHIFT * 64)
    assert ((peaks // 64 - 24).abs() <= m).all() and ((peaks % 64 - 32).abs() <= m).all()


def test_learns_where_the_eye_looks(monkeypatch):
    monkeypatch.setattr(T, "MAX_SHIFT", 0.0)    # here the place is the answer
    monkeypatch.setattr(T, "BATCH", 25)
    torch.manual_seed(0)
    data = _data(300)
    images, gaze = torch.from_numpy(data.images), torch.from_numpy(data.gaze)
    scale = torch.tensor([1920.0, 1080.0])
    model = T.train(images[:200], gaze[:200], scale, epochs=15)
    error = ((T.predict(model, images[200:]) - gaze[200:]) * scale).norm(dim=1)
    assert error.median() < 160                 # guessing the middle: ~320


def test_command_saves_a_model_that_loads(tmp_path, monkeypatch, capsys):
    _data().save(str(tmp_path / "d.npz"))
    monkeypatch.setattr(sys, "argv", ["train", str(tmp_path / "d.npz"), "--folds", "2",
                                      "--epochs", "1"])
    T.main()
    assert "polynomial" in capsys.readouterr().out
    held_out = pd.read_csv(tmp_path / "gaze_cnn_held_out.csv")
    assert len(held_out) == 200 and held_out.notna().all(axis=None)
    saved = torch.load(tmp_path / "gaze_cnn.pt", weights_only=True)
    model = T.GazeNet(*saved["image_size"][::-1])
    model.load_state_dict(saved["model"])
    assert model(torch.zeros(2, 1, 24, 32)).shape == (2, 2)
