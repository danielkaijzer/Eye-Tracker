"""Click windows: labels around clicks, and what gets left out.

Runs standalone: python -m tests.test_click_windows (from the repo root).
"""
import numpy as np
import pandas as pd

from scripts.extras.click_windows import auc, cut, label_ends, pupil_features


def _label(end, presses, releases=None):
    releases = [p + 0.1 for p in presses] if releases is None else releases
    return label_ends(np.array([end]), np.array(presses), np.array(releases))[0][0]


def test_labels_around_a_click():
    assert _label(9.85, [10.0]) == 1
    assert _label(9.95, [10.0]) == -1       # too late to count as predicting
    assert _label(9.6, [10.0]) == -1        # borderline
    assert _label(9.0, [10.0]) == 0
    assert _label(9.0, []) == 0


def test_windows_never_reach_back_to_an_earlier_click():
    assert _label(10.5, [10.0]) == -1
    assert _label(10.7, [10.0]) == 0
    assert _label(10.35, [10.0, 10.5]) == -1        # second half of a double click


def test_no_windows_while_the_button_is_held():
    assert _label(11.0, [10.0], [12.0]) == -1
    assert _label(12.0, [10.0], [11.9]) == 0


def test_cut_finds_the_frames_and_the_kind():
    ts = 100 + np.arange(2400) / 120
    x = np.where(ts < 110, 300.0, 300 + 100 * (ts - 110))      # still, then gliding
    pupil = pd.DataFrame({"ts": ts, "x": x, "y": 200.0, "confidence": 1.0})
    pupil.loc[(ts > 104) & (ts < 105), "confidence"] = 0.0
    df = cut(pupil, np.array([108.0]), np.array([108.1]))
    assert (ts[df["last_frame"]] <= df["end_ts"] + 1e-6).all()      # no peeking ahead
    assert (df["last_frame"] - df["first_frame"]).between(46, 49).all()
    assert set(df["kind"][df["end_ts"].between(104.5, 105)]) == {"no_pupil"}
    assert set(df["kind"][df["end_ts"].between(106, 109.9)]) == {"fixating"}
    assert set(df["kind"][df["end_ts"] > 110.2]) == {"moving"}
    assert (df["label"] == 1).sum() in (2, 3)


def test_longer_windows():
    presses, releases = np.array([10.0]), np.array([10.1])
    assert label_ends(np.array([11.0]), presses, releases, 0.4)[0][0] == 0
    assert label_ends(np.array([11.0]), presses, releases, 2.0)[0][0] == -1


def test_size_ignores_the_level_but_sees_a_change():
    ts = np.arange(480) / 120
    pupil = pd.DataFrame({"ts": ts, "x": 300.0, "y": 200.0, "confidence": 1.0,
                          "diameter": 50.0})
    ends = np.array([3.0])
    assert np.allclose(pupil_features(pupil, ends, 1.0)["size"], 0)
    pupil["diameter"] = 50 + 5 * ts
    grow = pupil_features(pupil, ends, 1.0)["size"][0]
    assert (np.diff(grow) > 0).all()
    pupil["diameter"] *= 2
    assert np.allclose(pupil_features(pupil, ends, 1.0)["size"][0], grow)


def test_auc():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([1, 2, 3, 4]), y) == 1
    assert auc(np.array([4, 3, 2, 1]), y) == 0
    assert auc(np.zeros(4), y) == 0.5


if __name__ == "__main__":
    test_labels_around_a_click()
    test_windows_never_reach_back_to_an_earlier_click()
    test_no_windows_while_the_button_is_held()
    test_cut_finds_the_frames_and_the_kind()
    test_longer_windows()
    test_size_ignores_the_level_but_sees_a_change()
    test_auc()
    print("ok")
