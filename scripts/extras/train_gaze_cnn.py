"""Train the gaze CNN from a packed data file, and test it on unseen sittings.

    python -m scripts.extras.train_gaze_cnn data/gaze_training.npz

Needs torch, numpy, pandas and opencv-contrib-python, no cameras. For each fold
(gaze_dataset.sitting_folds) it trains on the other sittings and reports the error
on the held-out ones, next to a quadratic fitted from pupil position on the same
split. Those held-out predictions go to a CSV next to the model. Then it trains on
everything and saves that model. The number of epochs is fixed, not picked by the
held-out error, which would flatter the result.

Images are shifted at random while training, with the gaze unchanged: that's
roughly what a headset sitting slightly differently does.
"""
import argparse
import os
import time

import numpy as np
import torch
from torch import nn

from scripts.eyetracker.gaze_dataset import GazeDataset, sitting_folds

BATCH = 128
LEARNING_RATE = 1e-3
MAX_SHIFT = 0.06            # of the image width; ~40 px at 640
MAX_CONTRAST = 0.2
MAX_BRIGHTNESS = 0.1


class GazeNet(nn.Module):
    """(n, 1, height, width) images, 0-1 -> (n, 2) gaze, as a fraction of the
    scene image. No global pooling: where the eye is in the image matters."""

    def __init__(self, height: int, width: int):
        super().__init__()
        layers, channels = [], 1
        for out in (16, 32, 64, 64):
            layers += [nn.Conv2d(channels, out, 3, stride=2, padding=1),
                       nn.BatchNorm2d(out), nn.ReLU()]
            channels = out
        self.features = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            self.features.eval()
            n = self.features(torch.zeros(1, 1, height, width)).shape[1]
            self.features.train()
        self.head = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(128, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 + self.head(self.features(x - 0.5))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random shift (edges repeated), contrast and brightness, per image."""
    n, _, h, w = x.shape
    dev, m = x.device, max(1, round(MAX_SHIFT * w))
    dx = torch.randint(-m, m + 1, (n, 1, 1), device=dev)
    dy = torch.randint(-m, m + 1, (n, 1, 1), device=dev)
    rows = (torch.arange(h, device=dev).view(1, h, 1) + dy).clamp(0, h - 1)
    cols = (torch.arange(w, device=dev).view(1, 1, w) + dx).clamp(0, w - 1)
    x = x[torch.arange(n, device=dev).view(n, 1, 1), 0, rows, cols][:, None]

    def jitter(size):
        return (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * size
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - mean) * (1 + jitter(MAX_CONTRAST)) + mean + jitter(MAX_BRIGHTNESS)


def train(images: torch.Tensor, gaze: torch.Tensor, scale: torch.Tensor,
          epochs: int) -> GazeNet:
    """images: uint8 (n, h, w); gaze: fractions; scale: scene (w, h) in px."""
    model = GazeNet(*images.shape[1:]).to(images.device)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=1e-2)
    batches = max(1, len(images) // BATCH)      # drops the uneven last one
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, LEARNING_RATE, total_steps=epochs * batches)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(images), device=images.device)
        for b in range(batches):
            i = order[b * BATCH:(b + 1) * BATCH]
            out = model(augment(images[i][:, None].float() / 255))
            # Distance in units of 100 px; less swayed by bad labels than squares.
            loss = ((out - gaze[i]) * scale / 100).norm(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict(model: GazeNet, images: torch.Tensor) -> torch.Tensor:
    return torch.cat([model(b[:, None].float() / 255) for b in images.split(512)])


def polynomial(train_df, test_df) -> np.ndarray:
    """Quadratic pupil position -> scene px; its predictions for test_df."""
    pupil = ["pupil_x", "pupil_y"]
    mean, std = train_df[pupil].mean(), train_df[pupil].std()

    def terms(df):
        x, y = ((df[pupil] - mean) / std).to_numpy().T
        return np.stack([np.ones(len(x)), x, y, x * x, y * y, x * y], axis=1)
    coef = np.linalg.lstsq(terms(train_df), train_df[["scene_x", "scene_y"]].to_numpy(),
                           rcond=None)[0]
    return terms(test_df) @ coef


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", help="file made by scripts.eyetracker.gaze_dataset")
    ap.add_argument("--out", help="default: gaze_cnn.pt next to the data")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.epochs < 1:
        ap.error("--epochs must be at least 1")
    out_path = a.out or os.path.join(os.path.dirname(a.data), "gaze_cnn.pt")
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU (slow)"
    data = GazeDataset.load(a.data)
    s = data.samples
    print(f"{len(data)} samples, {s['sitting'].nunique()} sittings, on {name}")
    if len(s[["scene_w", "scene_h"]].drop_duplicates()) > 1:
        raise SystemExit("sessions with different scene image sizes can't be mixed")

    images = torch.from_numpy(data.images).to(device)
    gaze = torch.from_numpy(data.gaze).to(device)
    scale = torch.from_numpy(data.scene_size[0]).to(device)
    truth = s[["scene_x", "scene_y"]].to_numpy()
    cnn, poly = np.full(truth.shape, np.nan), np.full(truth.shape, np.nan)
    cnn_err, poly_err = np.full(len(s), np.nan), np.full(len(s), np.nan)
    print("\nError on sittings not trained on, median px:")
    for f, (tr, te) in enumerate(sitting_folds(s, a.folds)):
        start = time.monotonic()
        i, j = tr.index.to_numpy(), te.index.to_numpy()
        model = train(images[i], gaze[i], scale, a.epochs)
        cnn[j] = (predict(model, images[j]) * scale).cpu().numpy()
        poly[j] = polynomial(tr, te)
        cnn_err[j] = np.linalg.norm(cnn[j] - truth[j], axis=1)
        poly_err[j] = np.linalg.norm(poly[j] - truth[j], axis=1)
        print(f"  fold {f + 1}: CNN {np.median(cnn_err[j]):4.0f}   polynomial "
              f"{np.median(poly_err[j]):4.0f}   sittings "
              f"{sorted(te['sitting'].unique().tolist())}, {len(j)} samples, "
              f"{time.monotonic() - start:.0f} s", flush=True)
    print(f"  all:    CNN {np.median(cnn_err):4.0f}   polynomial "
          f"{np.median(poly_err):4.0f}")
    held_out = os.path.splitext(out_path)[0] + "_held_out.csv"
    s[["session", "sitting", "source", "time", "scene_x", "scene_y", "pupil_x",
       "pupil_y"]].assign(cnn_x=cnn[:, 0], cnn_y=cnn[:, 1], poly_x=poly[:, 0],
                          poly_y=poly[:, 1]).to_csv(held_out, index=False)

    model = train(images, gaze, scale, a.epochs)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                "image_size": [images.shape[2], images.shape[1]],
                "scene_size": data.scene_size[0].tolist(),
                "samples": len(data), "sittings": int(s["sitting"].nunique()),
                "epochs": a.epochs, "seed": a.seed,
                "held_out_median_px": float(np.median(cnn_err))}, out_path)
    print(f"\nTrained on everything and saved: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
