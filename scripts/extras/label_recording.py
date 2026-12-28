"""Label a moving-target recording: where the dot was, and which frames to use.

Writes gaze_labels.csv into the session, one row per eye frame (read it through
dataset.Recording.labels). Nothing is deleted or changed: unusable frames stay,
marked use=0 with the reason. Safe to rerun; it overwrites its own output.

The dot's screen position (target.csv) is mapped into the scene image through
the four ArUco markers, both interpolated to the eye frame's timestamp. One marker
may be out of view: the corners of the other three say where it is. Reasons, first
match wins:
    no_dot      before the dot started or after it ended
    pupil       pupil not found (blink), or within BLINK_PAD_S of that
    markers     fewer than three markers seen in the scene frames around it, or
                three that don't agree
    jump        the eye hasn't settled yet after the dot jumped
    off_target  the eye was somewhere else: the pupil disagrees with a simple
                pupil -> scene fit from other parts of the recording

Run:  python -m scripts.extras.label_recording [session dir]   (default: latest)
"""
import argparse
import json
import math
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from scripts.eyetracker.calibration.paths import recordings_root
from scripts.eyetracker.config import ARUCO_MARKER_PX
from scripts.eyetracker.dataset import Recording, session_dirs
from scripts.eyetracker.pupil.pupil_labs import make_detector_2d
from scripts.eyetracker.scene.aruco_dict import detect_markers
from scripts.eyetracker.scene.aruco_homography import ArucoHomography

MIN_CONFIDENCE = 0.6
BLINK_PAD_S = 0.1           # half-closed lids around a blink shift the center
MAX_MARKER_GAP_S = 0.07     # two scene frames
JUMP_SETTLE_S = 0.5         # docs/findings.md
MAX_CORNER_MISFIT_PX = 3    # drops frames with a badly placed marker corner
OFF_TARGET_PX = 100         # ~3 degrees; the fit itself is good to ~0.5


def _detect_pupils(args) -> list:
    """(x, y, confidence, diameter) per frame; the diameter is the ellipse's long
    axis, which looking sideways doesn't shorten."""
    session, frames = args
    cv2.setNumThreads(1)
    rec, det, out = Recording(session), make_detector_2d(), []
    for i in frames:
        img = rec.read("eye", i, gray=True)
        r = det.detect(np.ascontiguousarray(img)) if img is not None else None
        out.append((*r["ellipse"]["center"], r["confidence"], max(r["ellipse"]["axes"]))
                   if r else (math.nan, math.nan, 0.0, math.nan))
    return out


def add_missing_center(corners: dict, mapper: ArucoHomography) -> dict:
    """Marker id -> center in the scene image, from id -> its four corners. If one of
    the four markers is missing, its center is worked out from the others' corners,
    unless those disagree."""
    centers = {k: c.mean(axis=0) for k, c in corners.items()}
    missing = [k for k in mapper.marker_ids if k not in corners]
    if len(missing) != 1:
        return centers
    h = ARUCO_MARKER_PX / 2
    square = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    anchors = mapper.screen_anchor_points()
    seen = [k for k in mapper.marker_ids if k in corners]
    screen = np.concatenate([square + anchors[k] for k in seen])
    scene = np.concatenate([corners[k] for k in seen])
    H, _ = cv2.findHomography(screen, mapper._pixel_to_hspace(scene))
    if H is None:
        return centers
    fitted = [mapper.project_via_homography(p, H) for p in screen]
    center = mapper.project_via_homography(anchors[missing[0]], H)
    if center is None or None in fitted:
        return centers
    if np.linalg.norm(fitted - scene, axis=1).max() <= MAX_CORNER_MISFIT_PX:
        centers[missing[0]] = np.array(center)
    return centers


def _detect_marker_centers(args) -> list:
    session, frames, mapper = args
    cv2.setNumThreads(1)
    rec, out = Recording(session), []
    for i in frames:
        img = rec.read("scene", i, gray=True)
        found = {}
        if img is not None:
            corners, got = detect_markers(img)
            if got is not None:
                found = add_missing_center(
                    {int(k): c.reshape(4, 2) for c, k in zip(corners, got.ravel())
                     if k in mapper.marker_ids}, mapper)
        out.append([found.get(k, (math.nan, math.nan)) for k in mapper.marker_ids])
    return out


def _near(ts: np.ndarray, bad: np.ndarray, pad: float) -> np.ndarray:
    """True where ts is within pad of any bad timestamp."""
    if len(bad) == 0:
        return np.zeros(len(ts), bool)
    j = np.searchsorted(bad, ts)
    before = np.abs(ts - bad[np.maximum(j - 1, 0)])
    after = np.abs(bad[np.minimum(j, len(bad) - 1)] - ts)
    return np.minimum(before, after) <= pad


def _bracketed(ts: np.ndarray, good: np.ndarray, gap: float) -> np.ndarray:
    """True where ts lies between two good timestamps at most gap apart."""
    j = np.searchsorted(good, ts)
    inside = (j > 0) & (j < len(good))
    j = np.clip(j, 1, len(good) - 1)
    return inside & (good[j] - good[j - 1] <= gap)


def fit_error(pupil: np.ndarray, scene: np.ndarray, ts: np.ndarray,
              usable: np.ndarray) -> np.ndarray:
    """Distance (px) from each label to a robust quadratic pupil -> scene fit
    made without that part of the recording. NaN where not usable."""
    err = np.full(len(ts), np.nan)
    if usable.sum() < 100:
        return err
    mean, std = pupil[usable].mean(axis=0), pupil[usable].std(axis=0)
    x, y = ((pupil - mean) / std).T
    A = np.stack([np.ones(len(x)), x, y, x * x, y * y, x * y], axis=1)
    fold = ((ts - ts[usable][0]) // 5).astype(int) % 5      # 5 s blocks
    for f in range(5):
        train, test = usable & (fold != f), usable & (fold == f)
        w = np.ones(train.sum())
        for _ in range(8):      # reweight so off-target moments don't pull it
            B = np.linalg.lstsq(A[train] * w[:, None], scene[train] * w[:, None],
                                rcond=None)[0]
            e = np.linalg.norm(A[train] @ B - scene[train], axis=1)
            w = 1 / np.sqrt(np.maximum(e / 20, 1))
        err[test] = np.linalg.norm(A[test] @ B - scene[test], axis=1)
    return err


def label(session: str, workers: int = 5) -> pd.DataFrame:
    rec = Recording(session)
    if rec.target is None:
        raise SystemExit(f"{session} has no target.csv (not a finished "
                         "moving-target recording)")
    with open(os.path.join(session, "target.json")) as f:
        screen = json.load(f)["screen"]
    mapper = ArucoHomography()
    mapper.set_screen_size(screen["width"], screen["height"])
    ids = mapper.marker_ids

    n_eye, n_scene = len(rec.frames["eye"]), len(rec.frames["scene"])
    with Pool(workers) as pool:
        eye = pool.map(_detect_pupils, [(session, c) for c in
                       np.array_split(np.arange(n_eye), 40)], chunksize=1)
        marks = pool.map(_detect_marker_centers, [(session, c, mapper) for c in
                         np.array_split(np.arange(n_scene), 40)], chunksize=1)
    pupil = np.array(sum(eye, []))
    marks = np.array(sum(marks, []), dtype=float)

    ts = rec.frames["eye"]["ts"].to_numpy()
    seen = ~np.isnan(marks).any(axis=(1, 2))
    scene_ts = rec.frames["scene"]["ts"].to_numpy()[seen]
    marks = marks[seen]
    if len(scene_ts) < 2:
        raise SystemExit("three or more markers were never visible")
    dot = rec.target
    dot_ts = dot["ts"].to_numpy()
    row = np.clip(np.searchsorted(dot_ts, ts, side="right") - 1, 0, len(dot) - 1)
    kind = dot["kind"].to_numpy()[row]
    segment = dot["segment"].to_numpy()[row]
    segment_start = dot.groupby("segment")["ts"].min()
    since = ts - segment_start.loc[segment].to_numpy()

    has_dot = (ts >= dot_ts[0]) & (ts <= dot_ts[-1])
    has_marks = _bracketed(ts, scene_ts, MAX_MARKER_GAP_S)
    blink = _near(ts, ts[pupil[:, 2] < MIN_CONFIDENCE], BLINK_PAD_S)
    settling = (kind == "jump") & (since < JUMP_SETTLE_S)

    xs, ys = np.interp(ts, dot_ts, dot["x"]), np.interp(ts, dot_ts, dot["y"])
    centers = np.stack([np.interp(ts, scene_ts, marks[:, i, j])
                        for i in range(4) for j in range(2)], axis=1)
    scene = np.full((n_eye, 2), np.nan)
    marker_ids = np.array(ids)
    for i in np.flatnonzero(has_dot & has_marks):
        H, _ = mapper._homography_from(centers[i].reshape(4, 1, 2), marker_ids)
        xy = None if H is None else mapper.project_via_homography((xs[i], ys[i]), H)
        if xy is not None:
            scene[i] = xy

    reason = np.full(n_eye, "", dtype=object)
    for mask, name in ((~has_dot, "no_dot"), (blink, "pupil"),
                       (np.isnan(scene[:, 0]), "markers"), (settling, "jump")):
        reason[mask & (reason == "")] = name
    err = fit_error(pupil[:, :2], scene, ts, reason == "")
    reason[err > OFF_TARGET_PX] = "off_target"

    kind = np.where(has_dot, kind, "")
    return pd.DataFrame({
        "frame": np.arange(n_eye), "ts": ts,
        "scene_x": scene[:, 0].round(2), "scene_y": scene[:, 1].round(2),
        "pupil_x": pupil[:, 0].round(3), "pupil_y": pupil[:, 1].round(3),
        "confidence": pupil[:, 2].round(3), "kind": kind, "segment": segment,
        "fit_error_px": err.round(1), "use": (reason == "").astype(int),
        "reason": reason})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", nargs="?")
    session = ap.parse_args().session
    if session is None:
        done = [d for d in session_dirs(recordings_root())
                if os.path.exists(os.path.join(d, "target.csv"))]
        if not done:
            raise SystemExit("no moving-target recordings found")
        session = done[-1]
    df = label(session)
    path = os.path.join(session, "gaze_labels.csv")
    df.to_csv(path, index=False, float_format="%.6f")
    during = df[df["reason"] != "no_dot"]
    print(f"{path}\n  {df['use'].sum()} usable frames, "
          f"{100 * during['use'].mean():.1f}% of the {len(during)} while the dot "
          "was moving")
    for name, n in during.loc[during["use"] == 0, "reason"].value_counts().items():
        print(f"  dropped {n:5d}  {name}")
    print(f"  median fit error of usable frames: "
          f"{during.loc[during['use'] == 1, 'fit_error_px'].median():.0f} px")


if __name__ == "__main__":
    main()
