"""GazeMapper interface — pluggable pupil-pixel -> scene-cam-pixel mapper.

Today's only implementation is `PolynomialGazeMapper` (2nd or 3rd degree bivariate
polynomial). Future candidates: thin-plate spline, weighted least-squares.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


XY = Tuple[float, float]


@dataclass
class FitReport:
    """Diagnostic info from a single .fit() call. Used to print / warn."""
    n_points: int
    loo_avg_err: float    # leave-one-out reprojection error, mean (px)
    loo_max_err: float    # leave-one-out reprojection error, max (px)
    # Per-point LOO errors in capture order, same length as the input arrays.
    # Used by the two-pass recapture path to identify worst fixations.
    per_point_errs: Optional[np.ndarray] = None


class GazeMapper(ABC):
    @abstractmethod
    def fit(self, pupil_pts: np.ndarray, scene_pts: np.ndarray) -> FitReport:
        """Fit the mapping from pupil-pixel to scene-cam-pixel coordinates.
        pupil_pts: (N, 2) array; scene_pts: (N, 2) array."""

    @abstractmethod
    def predict(self, pupil_xy: XY) -> XY:
        """Return the scene-cam pixel for the given pupil pixel.
        Caller is responsible for clipping / smoothing."""

    def recenter(self, pupil_xy: XY, scene_xy: XY) -> Optional[XY]:
        """Adjust the current fit so `pupil_xy` maps to `scene_xy`, e.g. after
        the headset slipped. Returns the pupil shift applied (px), or None if
        unsupported or no shift works; the fit is then unchanged. Dropped by
        the next fit() / load_state_dict()."""
        return None

    @abstractmethod
    def is_fitted(self) -> bool:
        """True iff fit() has been called or load_state_dict() restored coefficients."""

    @abstractmethod
    def state_dict(self) -> dict:
        """Serialize fit state (e.g. coefficients) to a plain dict.
        Persistence layer turns this into npz / json / whatever."""

    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        """Restore fit state from a dict produced by state_dict()."""
