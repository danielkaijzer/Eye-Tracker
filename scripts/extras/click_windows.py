"""Cut recordings into labelled windows: is a click about to happen?

Every STEP_S, the last 0.4 s (--window) of eye frames is one window. Its label is 1 if a
click comes LEAD_S after its end, 0 if none comes for a while. Writes into each
session (nothing is changed; safe to rerun):
    pupil.csv           pupil position and size per eye frame (reused on the next run)
    click_windows.csv   one row per window: end time, first and last eye frame,
                        label, seconds to the next click, and `kind`:
                        fixating / moving (at the window's end) / no_pupil

Left out: window ends too close to a click or just outside LEAD_S, windows that
reach back to an earlier click, ends while the button is held, and the recording's
edges (clicks there are on the App's own windows).

With 2+ recordings it also tests whether pupil movement and size predict clicks on a
recording not trained on: simple models for an image CNN to beat. AUC: 0.5 = guessing, 1 = perfect. "Fixating only" is
the one that matters: "the eyes stopped" can't explain a good score there. The
chance range comes from the same test with the clicks shifted in time. Size also
follows screen brightness and is slow (~0.5-1 s), so try longer windows for it.

Run:  python -m scripts.extras.click_windows [session dir ...]
      (default: every 'w' recording with clicks)
"""
import argparse
import os

# Small matrices: extra math threads only slow it down. Must come before numpy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.extras.label_recording import MIN_CONFIDENCE, _detect_pupils  # noqa: E402
from scripts.eyetracker.calibration.paths import recordings_root  # noqa: E402
from scripts.eyetracker.dataset import Recording, session_dirs  # noqa: E402

STEP_S = 0.05
LEAD_S = (0.10, 0.20)       # yes: the next click is this long after the window ends
CLEAR_S = 0.5               # no: no click for at least this long
AFTER_CLICK_S = 0.2         # eyes react to the click; the window starts after that
EDGE_S = 2.5
FIXATION_PX = 1.5           # pupil range over that time; moving eyes are far above it
MIN_TRACKED = 0.8           # share of the window's frames with a pupil


def label_ends(ends: np.ndarray, presses: np.ndarray, releases: np.ndarray,
               window: float = 0.4):
    """(label, seconds to next press) per window end; label is -1 if left out."""
    p = np.concatenate([[-np.inf], np.sort(presses), [np.inf]])
    j = np.searchsorted(p, ends, side="right")
    until, since = p[j] - ends, ends - p[j - 1]
    label = np.full(len(ends), -1)
    label[(until >= LEAD_S[0]) & (until <= LEAD_S[1])] = 1
    label[until > CLEAR_S] = 0
    label[since < window + AFTER_CLICK_S] = -1
    r = np.concatenate([[-np.inf], np.sort(releases)])
    last_release = r[np.searchsorted(r, ends, side="right") - 1]
    label[p[j - 1] > last_release] = -1         # still held down
    return label, until


def all_windows(pupil: pd.DataFrame, window: float = 0.4,
                still_s: float = 0.1) -> pd.DataFrame:
    """Every window in one recording, not labelled yet. `fixating` means the eyes
    were still for the last `still_s`."""
    ts = pupil["ts"].to_numpy()
    ends = np.arange(ts[0] + max(EDGE_S, window), ts[-1] - EDGE_S, STEP_S)
    first = np.searchsorted(ts, ends - window)
    last = np.searchsorted(ts, ends, side="right") - 1
    fix_first = np.searchsorted(ts, ends - still_s)
    xy = pupil[["x", "y"]].to_numpy()
    ok = pupil["confidence"].to_numpy() >= MIN_CONFIDENCE
    expected = window / np.median(np.diff(ts))
    kind = []
    for a, f, b in zip(first, fix_first, last + 1):
        if ok[a:b].sum() < MIN_TRACKED * expected or ok[f:b].sum() < 3:
            kind.append("no_pupil")
        else:
            still = np.hypot(*np.ptp(xy[f:b][ok[f:b]], axis=0)) < FIXATION_PX
            kind.append("fixating" if still else "moving")
    return pd.DataFrame({"end_ts": ends, "first_frame": first, "last_frame": last,
                         "kind": kind})


def cut(pupil: pd.DataFrame, presses: np.ndarray, releases: np.ndarray,
        window: float = 0.4, still_s: float = 0.1) -> pd.DataFrame:
    """The labelled window table for one recording."""
    df = all_windows(pupil, window, still_s)
    label, until = label_ends(df["end_ts"].to_numpy(), presses, releases, window)
    df.insert(3, "label", label)
    df.insert(4, "to_click_s", until)
    return df[df["label"] >= 0].reset_index(drop=True)


def pupil_features(pupil: pd.DataFrame, ends: np.ndarray, window: float = 0.4) -> dict:
    """Features per window and model. movement: path length and range in each
    quarter, and net movement. size: each quarter's diameter relative to the
    window's own mean, so a brighter screen or closer camera doesn't count."""
    ts, good = pupil["ts"].to_numpy(), pupil["confidence"] >= MIN_CONFIDENCE
    n = 4 * round(25 * window)
    t = ends[:, None] + np.linspace(-window, 0, n)
    x, y, size = (np.interp(t, ts[good], pupil.loc[good, c])
                  for c in ("x", "y", "diameter"))
    xy = np.stack([x, y], axis=2)
    q = xy.reshape(len(ends), 4, n // 4, 2)
    path = np.linalg.norm(np.diff(q, axis=2), axis=3).sum(axis=2)
    spread = np.linalg.norm(np.ptp(q, axis=2), axis=2)
    net = np.linalg.norm(xy[:, -1] - xy[:, 0], axis=1)[:, None]
    movement = np.log(np.hstack([path, spread, net]) + 0.1)
    size = size.reshape(len(ends), 4, n // 4).mean(axis=2)
    size = size / size.mean(axis=1, keepdims=True) - 1
    return {"movement": movement, "size": size, "both": np.hstack([movement, size])}


def fit_logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ridge logistic regression, both classes weighted equally."""
    x = np.column_stack([np.ones(len(x)), x])
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    b, ridge = np.zeros(x.shape[1]), np.eye(x.shape[1])
    ridge[0, 0] = 1e-6
    for _ in range(15):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        h = (x * (w * p * (1 - p))[:, None]).T @ x + ridge
        b += np.linalg.solve(h, x.T @ (w * (y - p)) - ridge @ b)
    return b


def auc(score: np.ndarray, y: np.ndarray) -> float:
    if y.min() == y.max():
        return np.nan
    rank = pd.Series(score).rank().to_numpy()
    n1 = y.sum()
    return (rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def held_out_auc(data: list) -> dict:
    """Mean AUC over recordings, each scored by a model trained on the others.
    `data` has (features, labels, fixating) per recording."""
    out = {"all": [], "fixating": []}
    for i, (x, y, fix) in enumerate(data):
        for name, only_fix in (("all", False), ("fixating", True)):
            tx, ty = (np.concatenate([(d[k][d[2]] if only_fix else d[k])
                                      for j, d in enumerate(data) if j != i])
                      for k in (0, 1))
            vx, vy = (x[fix], y[fix]) if only_fix else (x, y)
            if len(vy) == 0 or ty.min() == ty.max():
                continue
            mean, std = tx.mean(axis=0), tx.std(axis=0) + 1e-9
            b = fit_logistic((tx - mean) / std, ty)
            out[name].append(auc((vx - mean) / std @ b[1:], vy))
    return {k: np.nanmean(v) if v else np.nan for k, v in out.items()}


def shifted(pupil: pd.DataFrame, clicks, rng) -> tuple:
    """The clicks moved by one random amount, wrapping around the recording."""
    t0, t1 = pupil["ts"].iloc[0] + EDGE_S, pupil["ts"].iloc[-1] - EDGE_S
    by = rng.uniform(5, t1 - t0 - 5)
    return tuple(t0 + (c - t0 + by) % (t1 - t0) for c in clicks)


_tracked: list = []         # set before the workers fork


def _scores(seed) -> dict:
    """held_out_auc per model; with a seed, on shifted clicks (chance)."""
    rng = None if seed is None else np.random.default_rng(seed)
    labels = []
    for pupil, clicks, ends, _, _, window in _tracked:
        if rng is not None:
            clicks = shifted(pupil, clicks, rng)
        labels.append(label_ends(ends, *clicks, window)[0])
    out = {}
    for model in ("movement", "size", "both"):
        data = [(x[model][lab >= 0], lab[lab >= 0], fix[lab >= 0])
                for (_, _, _, x, fix, _), lab in zip(_tracked, labels)]
        for name, value in held_out_auc(data).items():
            out[model, name] = value
    return out


def load(session: str, workers: int = 5):
    """(pupil table, (press times, release times)) for one recording."""
    rec = Recording(session)
    path = os.path.join(session, "pupil.csv")
    pupil = pd.read_csv(path) if os.path.exists(path) else None
    if pupil is None or "diameter" not in pupil:
        n = len(rec.frames["eye"])
        with Pool(workers) as pool:
            found = pool.map(_detect_pupils, [(session, c) for c in
                             np.array_split(np.arange(n), 40)], chunksize=1)
        pupil = pd.DataFrame(np.array(sum(found, [])),
                             columns=["x", "y", "confidence", "diameter"])
        pupil.insert(0, "ts", rec.frames["eye"]["ts"])
        pupil.to_csv(path, index_label="frame", float_format="%.6f")
    c = rec.clicks[rec.clicks["button"] == 1]
    return pupil, tuple(c.loc[c["action"] == a, "ts"].to_numpy()
                        for a in ("press", "release"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--shuffles", type=int, default=500, help="for the chance range")
    ap.add_argument("--window", type=float, default=0.4, help="seconds of eye frames")
    ap.add_argument("--still", type=float, default=0.1,
                    help="seconds the eyes must be still to count as fixating")
    args = ap.parse_args()
    sessions = args.sessions
    if not sessions:
        for d in session_dirs(recordings_root()):
            rec = Recording(d)
            if (rec.metadata["phase"] == "recording" and rec.clicks is not None
                    and (rec.clicks["action"] == "press").any()):
                sessions.append(d)
    if not sessions:
        raise SystemExit("no recordings with clicks found")

    loaded = []
    for d in sessions:
        pupil, clicks = load(d)
        df = cut(pupil, *clicks, args.window, args.still)
        df.to_csv(os.path.join(d, "click_windows.csv"), index=False, float_format="%.6f")
        loaded.append((pupil, clicks, df))
        used = (df["end_ts"] + df["to_click_s"])[df["label"] == 1].round(3).nunique()
        print(f"{os.path.basename(os.path.normpath(d))}: {used} of {len(clicks[0])} "
              "clicks usable")
        print(pd.crosstab(df["label"].map({1: "  click", 0: "  no click"}), df["kind"])
              .rename_axis(index=None, columns=None).to_string())
    if len(loaded) < 2:
        return

    # Only the labels change when the clicks are shifted, so the rest is done once.
    for pupil, clicks, _ in loaded:
        df = all_windows(pupil, args.window, args.still)
        df = df[df["kind"] != "no_pupil"]
        ends = df["end_ts"].to_numpy()
        _tracked.append((pupil, clicks, ends, pupil_features(pupil, ends, args.window),
                         (df["kind"] == "fixating").to_numpy(), args.window))
    real = _scores(None)
    with Pool(5) as pool:
        chance = pd.DataFrame(pool.map(_scores, range(args.shuffles), chunksize=10))
    print("\nPredicting clicks on recordings not trained on, AUC (chance range):")
    print(f"  {'':10s}{'all windows':20s}fixating only")
    for model in ("movement", "size", "both"):
        cells = []
        for name in ("all", "fixating"):
            lo, hi = chance[model, name].quantile([0.025, 0.975])
            cells.append(f"{real[model, name]:.2f} ({lo:.2f}-{hi:.2f})")
        print(f"  {model:10s}{cells[0]:20s}{cells[1]}")


if __name__ == "__main__":
    main()
