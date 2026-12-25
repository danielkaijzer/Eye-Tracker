"""One-point recenter: shifts the live fit, never refits or saves it.

Runs standalone: python -m tests.test_recenter (from the repo root).
"""
from unittest import mock

import numpy as np

from scripts.eyetracker.calibration.collector import SampleCollector
from scripts.eyetracker.calibration.routine import CalibrationRoutine
from scripts.eyetracker.calibration import routine as routine_mod
from scripts.eyetracker.calibration.targets import CenterPattern
from scripts.eyetracker.gaze.polynomial import PolynomialGazeMapper
from tests.test_fixation_ids import SCREEN, _FakeTargetMapper, _pupil_for

SLIP = np.array([18.0, -11.0])
GRID = [(x, y) for y in (220, 540, 860) for x in (220, 960, 1700)]


def _fitted():
    """A curved pupil -> scene mapping, fitted on the unslipped pupil."""
    rng = np.random.default_rng(0)
    pupil = np.array([_pupil_for(p, rng) for p in GRID], dtype=float)
    d = pupil - pupil.mean(0)
    scene = np.array(GRID, float) + 0.02 * np.column_stack([d[:, 0] ** 2, d[:, 0] * d[:, 1]])
    mapper = PolynomialGazeMapper(degree=2)
    mapper.fit(pupil, scene)
    return mapper, pupil, scene


def _max_err(mapper, pupil, scene):
    return max(np.linalg.norm(np.array(mapper.predict(p)) - s) for p, s in zip(pupil, scene))


def test_recenter_undoes_a_pupil_shift_everywhere():
    mapper, pupil, scene = _fitted()
    base = _max_err(mapper, pupil, scene)
    slipped = pupil + SLIP
    assert _max_err(mapper, slipped, scene) > base + 20
    for _ in range(2):                       # repeating it must not accumulate
        np.testing.assert_allclose(
            mapper.recenter(slipped[4], mapper._map(pupil[4])), -SLIP, atol=1e-3)
    assert _max_err(mapper, slipped, scene) < base + 0.1
    mapper.load_state_dict(mapper.state_dict())      # reload = original fit
    assert _max_err(mapper, pupil, scene) < base + 0.1


def test_unreachable_target_leaves_fit_unchanged():
    mapper = PolynomialGazeMapper(degree=2)
    mapper.load_state_dict({"poly_coeffs_x": np.zeros(6), "poly_coeffs_y": np.zeros(6)})
    assert mapper.recenter((100.0, 100.0), (500.0, 500.0)) is None
    assert mapper.predict((100.0, 100.0)) == (0.0, 0.0)


def test_routine_recenters_without_refitting_or_saving(tmp_path):
    mapper, _, _ = _fitted()
    coeffs = mapper.coeffs_x.copy()
    routine = CalibrationRoutine(
        pattern=CenterPattern(),
        collector=SampleCollector(samples=5, inliers=4, pupil_std_thresh=12.0,
                                  scene_std_thresh=10.0, warmup=0),
        target_mapper=_FakeTargetMapper(), mapper=mapper, recenter=True)
    labels = tmp_path / "labels.csv"
    frame = np.zeros((4, 4, 3), np.uint8)
    with mock.patch.object(routine_mod, "begin_session", return_value=(str(tmp_path), str(labels))), \
         mock.patch.object(routine_mod, "save_calibration") as save, \
         mock.patch.object(routine_mod, "write_session_metadata") as meta:
        routine.start(*SCREEN)
        assert len(routine.targets) == 1
        target = routine.targets[0]
        pupil = _pupil_for(target, np.random.default_rng(1)) + SLIP
        routine.begin_capture()
        while routine.is_collecting:
            routine.tick(pupil_center=pupil, eye_frame=frame, scene_frame=frame, confidence=1.0)
    assert not routine.is_active
    np.testing.assert_allclose(mapper.predict(pupil), target, atol=1.0)
    np.testing.assert_array_equal(mapper.coeffs_x, coeffs)
    save.assert_not_called()
    assert meta.call_args.kwargs["phase"] == "recenter"


if __name__ == "__main__":
    import pathlib
    import tempfile
    test_recenter_undoes_a_pupil_shift_everywhere()
    test_unreachable_target_leaves_fit_unchanged()
    with tempfile.TemporaryDirectory() as tmp:
        test_routine_recenters_without_refitting_or_saving(pathlib.Path(tmp))
    print("ok")
