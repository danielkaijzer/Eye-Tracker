"""Would a one-point recenter fix the gaze CNN's offset on sittings it never saw?

    python -m scripts.extras.simulate_recenter data/gaze_cnn_held_out.csv

Reads the held-out predictions saved by train_gaze_cnn. In each session it takes one
point (a calibration fixation, or ~1 s of a moving-target run), uses the median error
there as the offset, subtracts it from the rest of the session and scores only that
rest. "Before" is scored on the same samples. Sessions with one target are skipped.
Also in degrees, if the scene camera's lens calibration (scene_intrinsics.json) is there.
"""
import argparse
import json
import os
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd

from scripts.eyetracker.calibration.paths import scene_intrinsics_path

FIXATION = 15           # samples saved per calibration fixation
WINDOW = 10             # ~1 s of a moving-target run, packed at 10 samples/s
MAX_WINDOW_S = 1.5      # longer means there was a gap (blink) in it
MODELS = ("cnn", "poly")


def recenter_points(session: pd.DataFrame) -> List[np.ndarray]:
    """Row positions of each point one could recenter on."""
    n = FIXATION if session["source"].iloc[0] == "calibration" else WINDOW
    points = [np.arange(i, i + n) for i in range(0, len(session) - n + 1, n)]
    if n == WINDOW:
        t = session["time"].to_numpy()
        points = [p for p in points if t[p[-1]] - t[p[0]] <= MAX_WINDOW_S]
    return points


def by_distance_to_middle(session: pd.DataFrame, points: List[np.ndarray]) -> np.ndarray:
    """Indices of points, the one nearest the middle of the targets first."""
    gaze = session[["scene_x", "scene_y"]].to_numpy()
    middle = (gaze.min(axis=0) + gaze.max(axis=0)) / 2
    return np.argsort([np.linalg.norm(np.median(gaze[p], axis=0) - middle)
                       for p in points], kind="stable")


def error(session: pd.DataFrame, model: str) -> np.ndarray:
    return (session[[f"{model}_x", f"{model}_y"]].to_numpy()
            - session[["scene_x", "scene_y"]].to_numpy())


def dist(e: np.ndarray) -> np.ndarray:
    return np.linalg.norm(e, axis=1)


def degrees_between(a: np.ndarray, b: np.ndarray, lens: dict) -> np.ndarray:
    """Angle at the scene camera between two sets of scene image points."""
    def rays(p):
        xy = cv2.undistortPoints(p.reshape(-1, 1, 2).astype(float), np.array(lens["K"]),
                                 np.array(lens["dist"])).reshape(-1, 2)
        r = np.column_stack([xy, np.ones(len(xy))])
        return r / np.linalg.norm(r, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((rays(a) * rays(b)).sum(axis=1), -1, 1)))


def simulate(df: pd.DataFrame, lens: Optional[dict] = None):
    """(per-sample errors with the middle point, per-session medians for every
    recenter point, per pair of sessions in a sitting the carried-over offset)."""
    samples, anypoint, carried = [], [], []
    offsets = {}
    for name, s in df.groupby("session", sort=False):
        s = s.sort_values("time", kind="stable")
        points = recenter_points(s)
        if len(points) < 2:
            continue
        order = by_distance_to_middle(s, points)
        info = {"session": name, "sitting": s["sitting"].iloc[0],
                "source": s["source"].iloc[0]}
        for m in MODELS:
            e = error(s, m)
            for rank, k in enumerate(order):
                rest = np.delete(e, points[k], axis=0)
                offset = np.median(e[points[k]], axis=0)
                after = dist(rest - offset)
                anypoint.append({**info, "model": m, "rank": rank / (len(order) - 1),
                                 "before": np.median(dist(rest)),
                                 "after": np.median(after)})
                if rank == 0:
                    best = dist(rest - np.median(rest, axis=0))
                    table = pd.DataFrame({
                        **info, "model": m, "before": dist(rest), "after": after,
                        "best": best})
                    if lens is not None:
                        truth = np.delete(s[["scene_x", "scene_y"]].to_numpy(),
                                          points[k], axis=0)
                        table["before_deg"] = degrees_between(truth + rest, truth, lens)
                        table["after_deg"] = degrees_between(truth + rest - offset,
                                                             truth, lens)
                    samples.append(table)
                    offsets[name, m] = offset, s["time"].iloc[0], info["sitting"], rest
    for (name, m), (own, t1, sitting, e) in offsets.items():
        for (other, m0), (offset, t0, sitting0, _) in offsets.items():
            if m0 == m and sitting0 == sitting and t0 < t1:
                carried.append({"model": m, "sitting": sitting,
                                "from": other, "to": name, "minutes": (t1 - t0) / 60,
                                "before": np.median(dist(e)),
                                "carried": np.median(dist(e - offset)),
                                "own": np.median(dist(e - own))})
    return pd.concat(samples), pd.DataFrame(anypoint), pd.DataFrame(carried)


def movement(df: pd.DataFrame, model: str = "cnn") -> np.ndarray:
    """How far predictions move, across and down, when gaze moves 100 px: the median
    over sessions. Below 100 = squeezed toward the middle."""
    return np.median([[100 * np.polyfit(s[f"scene_{c}"], s[f"{model}_{c}"], 1)[0]
                       for c in "xy"]
                      for _, s in df.groupby("session") if len(s) >= 100], axis=0)


def summary(samples: pd.DataFrame, by=None) -> pd.DataFrame:
    groups = samples.groupby(["model"] + ([by] if by else []))
    out = groups[["before", "after", "best"]].quantile([0.5, 0.9]).unstack()
    out.columns = [f"{c} {'median' if q == 0.5 else 'p90'}" for c, q in out.columns]
    return out.round().astype(int)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", help="held-out predictions from train_gaze_cnn")
    df = pd.read_csv(ap.parse_args().csv)
    lens = None
    if os.path.exists(scene_intrinsics_path()):
        with open(scene_intrinsics_path()) as f:
            lens = json.load(f)
    samples, anypoint, carried = simulate(df, lens)
    print(f"{samples['session'].nunique()} of {df['session'].nunique()} sessions used. "
          "Error in scene px; best = the session's own median error removed.")
    across, down = movement(df)
    print(f"When gaze moves 100 px, the CNN's moves {across:.0f} across, {down:.0f} down.")
    if lens is not None:
        print("\nDegrees, over all samples:")
        print(samples.groupby("model")[["before_deg", "after_deg"]].agg(
            ["mean", "median", lambda e: e.quantile(0.9)])
            .rename(columns={"<lambda_0>": "p90"}).round(2).to_string())
    for by in (None, "source", "sitting"):
        print(f"\n{'Overall' if by is None else 'By ' + by}:")
        print(summary(samples, by).to_string())

    middle = anypoint[anypoint["rank"] == 0]
    print("\nPer session, median, recentered on the middle point:")
    print(middle.drop(columns="rank").round({"before": 0, "after": 0})
          .pivot(index=["sitting", "session"], columns="model",
                 values=["before", "after"]).astype(int).to_string())

    print("\nAny recenter point (session medians, averaged over sessions):")
    bins = pd.cut(anypoint["rank"], [-1, 0, 0.5, 1], labels=["middle", "inner half",
                                                            "outer half"])
    per = anypoint.groupby(["model", bins, "session"], observed=True)[
        ["before", "after"]].mean()
    print(per.groupby(["model", "rank"], observed=True).mean().round().to_string())
    gain = anypoint["after"] < anypoint["before"]
    print("share of points that help:", gain.groupby(anypoint["model"]).mean()
          .round(2).to_dict())
    spread = anypoint.groupby(["model", "session"])["after"].agg(["min", "median", "max"])
    print("best / typical / worst point, averaged over sessions:")
    print(spread.groupby("model").mean().round().to_string())

    print("\nOffset carried over from an earlier session of the sitting:")
    age = pd.cut(carried["minutes"], [0, 5, 15, 30, 1000],
                 labels=["<5 min", "5-15", "15-30", ">30"])
    groups = carried.groupby(["model", age], observed=True)
    print(groups[["before", "carried", "own"]].mean().round()
          .assign(pairs=groups.size(),
                  helped=groups.apply(lambda g: (g["carried"] < g["before"]).sum()))
          .to_string())
    cnn = carried[carried["model"] == "cnn"]
    print(cnn.groupby("sitting")[["before", "carried", "own"]].mean().round()
          .assign(pairs=cnn.groupby("sitting").size()).to_string())


if __name__ == "__main__":
    main()
