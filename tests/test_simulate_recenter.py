"""The recenter simulation on made-up sessions with a known constant offset."""
import numpy as np
import pandas as pd

from scripts.extras.simulate_recenter import (by_distance_to_middle, degrees_between,
                                              movement, recenter_points, simulate)


def _session(name, start, targets, offset, source="calibration", step=0.1):
    xy = np.repeat(np.array(targets, float), 15, axis=0)
    e = np.array(offset, float)
    return pd.DataFrame({
        "session": name, "sitting": 0, "source": source,
        "time": start + np.arange(len(xy)) * step,
        "scene_x": xy[:, 0], "scene_y": xy[:, 1],
        "cnn_x": xy[:, 0] + e[0], "cnn_y": xy[:, 1] + e[1],
        "poly_x": xy[:, 0], "poly_y": xy[:, 1]})


GRID = [(100, 100), (500, 100), (300, 200), (100, 300), (500, 300)]


def test_removes_a_constant_offset_and_leaves_its_point_out():
    df = pd.concat([_session("a", 0, GRID, (30, 40)), _session("one", 900, GRID[:1], (9, 9)),
                    _session("b", 120, GRID, (30, 40))], ignore_index=True)
    samples, anypoint, carried = simulate(df)
    cnn = samples[samples["model"] == "cnn"]
    assert set(cnn["session"]) == {"a", "b"}        # one target: skipped
    assert len(cnn) == 2 * 15 * 4
    assert (cnn["before"] == 50).all() and np.allclose(cnn["after"], 0)
    assert len(anypoint) == 2 * 2 * 5
    pair = carried[carried["model"] == "cnn"]
    assert list(pair["from"]) == ["a"] and list(pair["minutes"]) == [2]
    assert np.allclose(pair["carried"], 0)


def test_middle_point_and_gaps():
    s = _session("a", 0, GRID, (0, 0))
    assert by_distance_to_middle(s, recenter_points(s))[0] == 2
    run = _session("m", 0, GRID, (0, 0), source="moving_target")
    assert len(recenter_points(run)) == 7           # 75 samples in windows of 10
    run.loc[5:, "time"] += 5
    assert len(recenter_points(run)) == 6           # the first now has a gap in it


def test_movement_measures_the_squeeze():
    g = np.random.default_rng(0).uniform(0, 1000, (200, 2))
    df = pd.DataFrame({"session": np.repeat(["a", "b"], 100), "scene_x": g[:, 0],
                       "scene_y": g[:, 1], "cnn_x": 0.9 * g[:, 0] + 50,
                       "cnn_y": 0.8 * g[:, 1]})
    np.testing.assert_allclose(movement(df), [90, 80])


def test_degrees():
    lens = {"K": [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]], "dist": [0, 0, 0, 0, 0]}
    middle, right = np.array([[960.0, 540.0]]), np.array([[1960.0, 540.0]])
    np.testing.assert_allclose(degrees_between(middle, right, lens), 45)
    df = _session("a", 0, GRID, (30, 40))
    cnn = simulate(df, lens)[0].query("model == 'cnn'")
    assert (cnn["before_deg"] > 1).all() and np.allclose(cnn["after_deg"], 0, atol=1e-4)
