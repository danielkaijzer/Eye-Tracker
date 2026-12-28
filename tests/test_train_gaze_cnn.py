"""Training end to end on made-up eyes: a dark dot whose place gives the gaze.

Skipped where torch isn't installed (GitHub's checks).
"""
import sys

import numpy as np
import pandas as pd
import pytest

from scripts.eyetracker.gaze_dataset import GazeDataset

torch = pytest.importorskip("torch")
from scripts.extras import learning_curve as L      # noqa: E402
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


def test_shift_can_differ_across_and_down():
    x = torch.zeros(64, 1, 48, 64)
    x[:, :, 24, 32] = 1
    peaks = T.augment(x, (0.1, 0.0)).flatten(1).argmax(1)
    assert (peaks // 64 == 24).all() and len((peaks % 64).unique()) > 5


def test_rotated_matches_opencv():
    import cv2
    y, x = np.mgrid[:60, :80]
    img = np.exp(-((x - 60) ** 2 + (y - 20) ** 2) / 50).astype(np.float32)
    turned = T.rotated(torch.from_numpy(img)[None, None], torch.tensor([10.0]))[0, 0]
    M = cv2.getRotationMatrix2D((39.5, 29.5), 10, 1)
    want = [cv2.warpAffine(img, m, (80, 60)) for m in
            (M, cv2.getRotationMatrix2D((39.5, 29.5), -10, 1))]
    assert min(np.abs(turned.numpy() - w).max() for w in want) < 0.03
    flat = torch.full((3, 1, 60, 80), 0.5)
    assert torch.allclose(T.rotated(flat, torch.tensor([-5.0, 0.0, 5.0])), flat)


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


def test_larger_images_get_more_layers():
    def grid(h, w):
        return T.GazeNet(h, w).features[:-1](torch.zeros(2, 1, h, w)).shape[1:]
    assert grid(120, 160) == grid(240, 320) == (64, 8, 10)


def test_learning_curve_scores_each_sitting():
    """A constant error counts in raw and not in offset_removed; one per session."""
    test = pd.DataFrame({"sitting": [0] * 4 + [1] * 2, "scene_x": 100.0,
                         "session": list("aabbcc"), "scene_y": 50.0})
    pred = np.array([[130, 50]] * 2 + [[100, 80]] * 2 + [[100, 50]] * 2, float)
    got = L.score(test, pred).set_index("sitting")
    assert got["raw"].tolist() == [30, 0]
    assert got["offset_removed"].tolist() == [0, 0]


def test_learning_curve_command(tmp_path, monkeypatch, capsys):
    _data(sittings=4).save(str(tmp_path / "d.npz"))
    monkeypatch.setattr(sys, "argv", ["curve", str(tmp_path / "d.npz"), "--folds", "2",
                                      "--epochs", "1", "--repeats", "1",
                                      "--sittings", "1", "2"])
    L.main()
    assert "Median error" in capsys.readouterr().out
    out = pd.read_csv(tmp_path / "learning_curve.csv")
    # 2 folds x 2 test sittings, for each of 2 sizes x 2 ways to pick
    assert len(out) == 16 and out.notna().all(axis=None)
    images = out.groupby(["n", "pick"])["images"].mean().unstack()
    assert (images["mixed"] == images["sittings"]).all()
