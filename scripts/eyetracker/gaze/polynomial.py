"""Bivariate polynomial gaze mapper.

Supports degree 2 (6 coeffs: [1, x, y, x^2, y^2, xy]) and
degree 3 (10 coeffs: degree-2 + [x^3, y^3, x^2 y, x y^2]).

Two independent least-squares fits — one for scene_x, one for scene_y.
LOO error = leave-one-out reprojection error in scene-cam pixels;
per-point LOO errors are returned for extras/measure_gaze_accuracy.py.
The App calibrates at degree 2; degree 3 is for sessions recorded with the
removed detailed and multi-pose calibrations.

Possible optimization, not needed at current grid sizes: the hat-matrix identity
(LOO residual = ordinary residual / (1 − hᵢᵢ)) avoids the per-point refits. A
half-finished attempt once zeroed every LOO error; tests/test_polynomial_loo.py
guards against that.
"""
import math
from typing import Optional

import numpy as np

from scripts.eyetracker.gaze.base import FitReport, GazeMapper, XY


_SUPPORTED_DEGREES = (2, 3)
_FEATURE_COUNT = {2: 6, 3: 10}


def _build_features(gx: float, gy: float, degree: int) -> np.ndarray:
    if degree == 2:
        return np.array([1.0, gx, gy, gx * gx, gy * gy, gx * gy])
    if degree == 3:
        return np.array([
            1.0, gx, gy,
            gx * gx, gy * gy, gx * gy,
            gx * gx * gx, gy * gy * gy,
            gx * gx * gy, gx * gy * gy,
        ])
    raise ValueError(f"Unsupported polynomial degree: {degree}")


class PolynomialGazeMapper(GazeMapper):
    def __init__(self, degree: int = 2):
        if degree not in _SUPPORTED_DEGREES:
            raise ValueError(f"degree must be one of {_SUPPORTED_DEGREES}, got {degree}")
        self.degree = degree
        self.coeffs_x: Optional[np.ndarray] = None
        self.coeffs_y: Optional[np.ndarray] = None
        # Added to every pupil position before the polynomial (see recenter).
        self.pupil_offset = np.zeros(2)

    def set_degree(self, degree: int) -> None:
        """Change the active degree. Invalidates any previous fit."""
        if degree not in _SUPPORTED_DEGREES:
            raise ValueError(f"degree must be one of {_SUPPORTED_DEGREES}, got {degree}")
        if degree != self.degree:
            self.degree = degree
            self.coeffs_x = None
            self.coeffs_y = None

    def fit(self, pupil_pts: np.ndarray, scene_pts: np.ndarray) -> FitReport:
        pupil_pts = np.asarray(pupil_pts)
        scene_pts = np.asarray(scene_pts)
        n = len(pupil_pts)
        k = _FEATURE_COUNT[self.degree]
        if n < k:
            raise ValueError(
                f"Need at least {k} calibration points for degree {self.degree}, have {n}."
            )
        if len(scene_pts) != n:
            raise ValueError(
                f"pupil_pts ({n}) and scene_pts ({len(scene_pts)}) length mismatch."
            )

        A = np.zeros((n, k))
        bx = np.zeros(n)
        by = np.zeros(n)
        for i, (pp, sp) in enumerate(zip(pupil_pts, scene_pts)):
            A[i] = _build_features(pp[0], pp[1], self.degree)
            bx[i] = sp[0]
            by[i] = sp[1]

        cx, _, _, _ = np.linalg.lstsq(A, bx, rcond=None)
        cy, _, _, _ = np.linalg.lstsq(A, by, rcond=None)
        self.coeffs_x = cx
        self.coeffs_y = cy
        self.pupil_offset = np.zeros(2)

        # Leave-one-out reprojection error, degree-agnostic: for each point,
        # refit on the other n-1 rows and measure the held-out residual in
        # scene-cam pixels. Only trustworthy at n >= k + 1 (at n == k the refit
        # is underdetermined); the configured grids are all above that.
        errors = np.zeros(n)
        for i in range(n):
            A_loo = np.delete(A, i, axis=0)
            cx_loo, _, _, _ = np.linalg.lstsq(A_loo, np.delete(bx, i), rcond=None)
            cy_loo, _, _, _ = np.linalg.lstsq(A_loo, np.delete(by, i), rcond=None)
            errors[i] = math.hypot(A[i] @ cx_loo - bx[i], A[i] @ cy_loo - by[i])

        return FitReport(n_points=n,
                         loo_avg_err=float(np.mean(errors)),
                         loo_max_err=float(np.max(errors)),
                         per_point_errs=errors)

    def predict(self, pupil_xy: XY) -> XY:
        if not self.is_fitted():
            raise RuntimeError("PolynomialGazeMapper.predict() called before fit().")
        x, y = self._map(np.asarray(pupil_xy, dtype=float) + self.pupil_offset)
        return float(x), float(y)

    def _map(self, pupil: np.ndarray) -> np.ndarray:
        feat = _build_features(pupil[0], pupil[1], self.degree)
        return np.array([feat @ self.coeffs_x, feat @ self.coeffs_y])

    def recenter(self, pupil_xy: XY, scene_xy: XY) -> Optional[XY]:
        """Shift the pupil input, not the gaze output: headset slip moves the
        pupil in the eye image, and the polynomial is curved, so an output
        shift that is right at one point is wrong elsewhere (22 vs 33 px mean
        error on the next run, 2026-12-25; docs/findings.md)."""
        if not self.is_fitted():
            return None
        seen = np.asarray(pupil_xy, dtype=float)
        target = np.asarray(scene_xy, dtype=float)
        p = seen.copy()
        for _ in range(30):    # Newton, with steps capped to stay stable
            here = self._map(p)
            jac = np.column_stack([self._map(p + step) - here for step in np.eye(2)])
            delta = np.linalg.lstsq(jac, target - here, rcond=None)[0]
            p = p + np.clip(delta, -15.0, 15.0)
        if not np.linalg.norm(self._map(p) - target) < 1.0:    # also catches NaN
            return None
        self.pupil_offset = p - seen
        return float(self.pupil_offset[0]), float(self.pupil_offset[1])

    def is_fitted(self) -> bool:
        return self.coeffs_x is not None and self.coeffs_y is not None

    def state_dict(self) -> dict:
        if not self.is_fitted():
            return {}
        return {
            "poly_coeffs_x": self.coeffs_x,
            "poly_coeffs_y": self.coeffs_y,
            "poly_degree": self.degree,
        }

    def load_state_dict(self, state: dict) -> None:
        cx = np.asarray(state["poly_coeffs_x"])
        cy = np.asarray(state["poly_coeffs_y"])
        degree = state.get("poly_degree")
        if degree is None:
            degree = next((d for d, k in _FEATURE_COUNT.items() if k == len(cx)), None)
            if degree is None:
                raise ValueError(
                    f"Cannot infer polynomial degree from {len(cx)} coefficients."
                )
        self.degree = int(degree)
        self.pupil_offset = np.zeros(2)
        self.coeffs_x = cx
        self.coeffs_y = cy
