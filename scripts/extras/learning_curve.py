"""Would more sittings still make the gaze CNN better?

    python -m scripts.extras.learning_curve data/gaze_160.npz

Tests on the same held-out sittings as train_gaze_cnn, but trains on only 1, 2, 4...
of the others, picked at random. If the error is still falling at the largest number,
more sittings should help. Each model is trained for the same number of steps, so
the ones with little data aren't also trained less.

For comparison, "mixed" trains on equally many images drawn from all the other
sittings: where it does better, variety matters more than the number of images.

Every sitting counts equally in the averages, however many images it has. Errors are
median scene px: raw, and with each session's own median error removed (about the best
a one-point recenter could do). Every model's results go to a CSV next to the data.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from scripts.extras.train_gaze_cnn import BATCH, predict, train
from scripts.eyetracker.gaze_dataset import GazeDataset, sitting_folds


def score(test: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Median error per sitting of test: raw, and with session offsets removed."""
    e = pd.DataFrame(pred - test[["scene_x", "scene_y"]].to_numpy(), index=test.index)
    centered = e - e.groupby(test["session"]).transform("median")
    errors = pd.DataFrame({"raw": np.linalg.norm(e, axis=1),
                           "offset_removed": np.linalg.norm(centered, axis=1)},
                          index=test.index)
    return errors.groupby(test["sitting"]).median().reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", help="file made by scripts.eyetracker.gaze_dataset")
    ap.add_argument("--out", help="default: learning_curve.csv next to the data")
    ap.add_argument("--sittings", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--repeats", type=int, default=3, help="random picks per fold")
    ap.add_argument("--epochs", type=int, default=40, help="with all the data")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    out_path = a.out or os.path.join(os.path.dirname(a.data), "learning_curve.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU (slow)"
    data = GazeDataset.load(a.data)
    s = data.samples
    print(f"{len(data)} samples, {s['sitting'].nunique()} sittings, on {name}")
    images = torch.from_numpy(data.images).to(device)
    gaze = torch.from_numpy(data.gaze).to(device)
    scale = torch.from_numpy(data.scene_size[0]).to(device)

    folds = list(sitting_folds(s, a.folds))
    most = min(tr["sitting"].nunique() for tr, _ in folds)
    if not 1 <= min(a.sittings) <= max(a.sittings) <= most:
        ap.error(f"--sittings must be 1 to {most}, the most every fold can train on")
    results = []
    for repeat in range(a.repeats):
        for f, (tr, te) in enumerate(folds):
            start = time.monotonic()
            rng = np.random.default_rng([repeat, f])
            order = rng.permutation(tr["sitting"].unique())
            steps = a.epochs * max(1, len(tr) // BATCH)
            for n in a.sittings:
                few = tr.index[tr["sitting"].isin(order[:n])].to_numpy()
                mixed = rng.choice(tr.index.to_numpy(), len(few), replace=False)
                for pick, i in (("sittings", few), ("mixed", mixed)):
                    torch.manual_seed(repeat)
                    epochs = max(1, round(steps / max(1, len(i) // BATCH)))
                    model = train(images[i], gaze[i], scale, epochs)
                    pred = (predict(model, images[te.index.to_numpy()]) * scale)
                    results.append(score(te, pred.cpu().numpy()).assign(
                        repeat=repeat, pick=pick, n=n, images=len(i)))
            pd.concat(results).to_csv(out_path, index=False)
            print(f"  repeat {repeat + 1}/{a.repeats}, fold {f + 1}/{len(folds)}: "
                  f"{time.monotonic() - start:.0f} s", flush=True)

    # Per repeat first, so the spread shows how much the random pick matters.
    per = pd.concat(results).groupby(["n", "pick", "repeat"])[
        ["images", "raw", "offset_removed"]].mean()
    table = per.groupby(["n", "pick"]).mean()
    for c in ("raw", "offset_removed"):
        g = per[c].groupby(["n", "pick"])
        table[c + " range"] = [f"{lo:.0f}-{hi:.0f}" for lo, hi in zip(g.min(), g.max())]
    print("\nMedian error, px, averaged over held-out sittings (range over repeats):")
    print(table.round().astype({"images": int, "raw": int, "offset_removed": int})
          .to_string())
    print(f"\nSaved: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
