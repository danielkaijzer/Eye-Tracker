"""CalibrationRoutine — the calibration state machine.

Owns:
- the active target list (from a TargetPattern)
- the current fixation index, captured-vector buffer, skipped-index list
- a SampleCollector for per-fixation variance gating
- the per-session image dump dir + labels.csv path
- a queue of "pending" CSV rows + image paths that are flushed on Accept
  or thrown away on Reject / Skip

Does NOT own the Tk overlay — the overlay reads routine state and the App
loop drives it. The routine signals completion by setting `is_active` to
False; the App is responsible for calling overlay.close() in response.

With `recenter=True` the captured point adjusts the current gaze instead of
fitting a new calibration.
"""
import math
import os
import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from scripts.eyetracker.calibration.collector import (
    CollectorAccept,
    CollectorReject,
    SampleCollector,
)
from scripts.eyetracker.calibration.persistence import (
    CalibrationSnapshot,
    append_label_rows,
    begin_session,
    save_calibration,
    write_session_metadata,
)
from scripts.eyetracker.calibration.targets import TargetPattern
from scripts.eyetracker.config import ARUCO_IDS, CALIB_SAMPLE_TIMEOUT_S
from scripts.eyetracker.gaze.base import FitReport, GazeMapper
from scripts.eyetracker.gaze.polynomial import PolynomialGazeMapper
from scripts.eyetracker.pupil.gating import JumpGate
from scripts.eyetracker.scene.aruco_homography import ArucoHomography


_LOG_THROTTLE_S = 1.0


def _fmt_ts(ts: Optional[float]) -> str:
    """labels.csv cell for a frame timestamp (host monotonic s, µs precision)."""
    return "" if ts is None else f"{ts:.6f}"


class CalibrationRoutine:
    def __init__(self,
                 pattern: TargetPattern,
                 collector: SampleCollector,
                 target_mapper: ArucoHomography,
                 mapper: GazeMapper,
                 jump_gate: Optional[JumpGate] = None,
                 mapper_degree: int = 2,
                 recenter: bool = False,
                 cnn=None,
                 label: str = "calibration"):
        self.pattern = pattern
        self.collector = collector
        self.target_mapper = target_mapper
        self.mapper = mapper
        self.jump_gate = jump_gate
        # Polynomial degree to apply when fitting via this routine. The
        # mapper is shared between routines, so we set its degree just
        # before fitting rather than at construction time.
        self.mapper_degree = mapper_degree
        # True = don't refit: shift the existing fit so the captured point is
        # right (GazeMapper.recenter). Saved with phase="recenter".
        self.recenter = recenter
        # The live gaze.cnn.CnnGaze, if any; a recenter corrects it too.
        self.cnn = cnn
        self._cnn_errors: List[np.ndarray] = []     # this point, per sample
        # Used in console output.
        self.label = label

        # State machine fields. is_active is the public "are we calibrating
        # right now" flag; -1 sentinel for current_idx means inactive.
        self.is_active: bool = False
        self.is_collecting: bool = False
        self.current_idx: int = -1
        self.targets: List[Tuple[int, int]] = []
        self.skipped_indices: List[int] = []
        self.captured_pupil: List[np.ndarray] = []
        self.captured_scene: List[np.ndarray] = []
        # On-screen target per captured fixation, index-matched to
        # captured_pupil/scene.
        self.captured_screen: List[Tuple[int, int]] = []
        # Session-unique fixation id: labels.csv `fixation_id` + image names.
        # One per capture attempt, so a retried point doesn't reuse an id.
        self._fixation_id: int = -1
        self._next_fixation_id: int = 0
        self.screen_width: Optional[int] = None
        self.screen_height: Optional[int] = None
        # Set externally (by App / wiring) once the scene camera reports its
        # actual frame size; used at save time to record scene_width/height.
        self.scene_size: Optional[Tuple[int, int]] = None
        # Set by the App: per-camera capture settings (exposure, timestamp
        # source + clock fit), merged into metadata.json eye_cam / scene_cam.
        self.camera_info: Optional[Callable[[], dict]] = None
        self.session_dir: Optional[str] = None
        self.labels_path: Optional[str] = None

        # Transient status line rendered by the overlay (collector-reject
        # reason, stall timeout, manual abort). Cleared when a new capture
        # starts. Console prints alone are invisible behind the
        # fullscreen overlay — this is the on-screen copy.
        self.notice: str = ""
        # Timestamp of the last sample landed while collecting; drives the
        # stall timeout. Refreshed by warmup frames so warmup doesn't count.
        self._last_sample_ts: float = 0.0

        # Pending state cleared on every reject / advance / skip.
        self._pending_rows: list = []
        self._pending_image_paths: List[str] = []

        # Throttle timestamps for spammy frame-rate-driven logs.
        self._last_no_scene_log_ts = 0.0
        self._last_aruco_log_ts = 0.0

    # ---- View accessors used by the overlay ----------------------------------

    @property
    def total_points(self) -> int:
        return len(self.targets)

    @property
    def collecting_sample_count(self) -> int:
        return self.collector.sample_count()

    # ---- Lifecycle -----------------------------------------------------------

    def start(self, screen_width: int, screen_height: int) -> None:
        """Initialize for a new calibration session. Call after the screen
        size has been determined (e.g. after the Tk overlay sized its root)."""
        self.is_active = True
        self.is_collecting = False
        self.current_idx = 0
        self.targets = self.pattern.generate(screen_width, screen_height)
        self.skipped_indices = []
        self.captured_pupil = []
        self.captured_scene = []
        self.captured_screen = []
        self._next_fixation_id = 0
        self.notice = ""
        self.screen_width = screen_width
        self.screen_height = screen_height
        self._pending_rows = []
        self._pending_image_paths = []
        self.collector.reset()
        if self.jump_gate is not None:
            self.jump_gate.reset()

        self.session_dir, self.labels_path = begin_session()

        model = ("adjusts the current gaze" if self.recenter
                 else f"degree-{self.mapper_degree} polynomial")
        print(f"{self.label.capitalize()} started ({self.total_points} "
              f"point{'s' if self.total_points != 1 else ''}, {model}) on "
              f"{screen_width}x{screen_height} screen.")
        print(f"  Dataset: {self.session_dir}")
        print("  Look at the RED dot and press 'c'.")

    def begin_capture(self) -> None:
        """User pressed 'c' on an idle target. Start the per-fixation buffer."""
        if not self.is_active or self.is_collecting:
            return
        self.is_collecting = True
        self.notice = ""
        self._last_sample_ts = time.time()
        self._cnn_errors = []
        self._fixation_id = self._next_fixation_id
        self._next_fixation_id += 1
        self.collector.begin()

    def skip(self) -> None:
        """User pressed 's'. Mark current target skipped, advance or finish."""
        if not self.is_active:
            return
        if self.current_idx < 0 or self.current_idx >= self.total_points:
            return

        if self.is_collecting:
            self._discard_pending()
            self.is_collecting = False
            self.collector.reset()

        self.notice = ""
        self.skipped_indices.append(self.current_idx)
        print(f"Skipped point {self.current_idx + 1}/{self.total_points}.")
        self._advance_or_finish()

    def abort_capture(self, reason: str = "Aborted — press 'c' to retry.") -> None:
        """Abandon the in-progress fixation (Esc key, or the stall timeout):
        throw away pending rows/images and return to the idle "press 'c'"
        state on the SAME point. skip() by contrast advances past the point."""
        if not (self.is_active and self.is_collecting):
            return
        self._discard_pending()
        self.is_collecting = False
        self.collector.reset()
        self.notice = reason
        print(f"  {reason}")

    # ---- Per-frame drive -----------------------------------------------------

    def tick(self, *,
             pupil_center: Optional[np.ndarray],
             eye_frame: Optional[np.ndarray],
             scene_frame: Optional[np.ndarray],
             confidence: float,
             eye_ts: Optional[float] = None,
             scene_ts: Optional[float] = None) -> None:
        """Called every frame from the App loop. Only does work when
        `is_collecting` is True. The pupil_center/eye_frame are produced by
        the pupil pipeline; pass them straight in. eye_ts/scene_ts are the
        frames' capture timestamps (CameraSource.last_timestamp), logged per
        sample so eye and scene frames can be aligned offline."""
        if not (self.is_active and self.is_collecting):
            return
        # Stall check first — the early-returns below (no pupil, no scene,
        # no homography) are exactly the conditions that used to leave a
        # point "collecting" forever while the user drifted off-target.
        now = time.time()
        if now - self._last_sample_ts > CALIB_SAMPLE_TIMEOUT_S:
            self.abort_capture(
                f"Timed out ({CALIB_SAMPLE_TIMEOUT_S:.0f}s without a usable "
                "sample) — adjust and press 'c' to retry.")
            return
        if pupil_center is None or eye_frame is None:
            return
        if self.collector.consume_warmup_frame():
            # Warmup frames don't count toward the stall clock.
            self._last_sample_ts = now
            return

        if scene_frame is None:
            self._throttled("_last_no_scene_log_ts",
                            "  No scene camera — cannot calibrate in scene-cam mode.")
            return

        # The App already ran process_frame() (one ArUco detection) on this
        # exact frame before handing it to us — solve from that cache instead
        # of paying a second detection pass per frame.
        H, _ = self.target_mapper.cached_homography()
        if H is None:
            self._throttled("_last_aruco_log_ts",
                            "  [aruco] not all 4 markers visible")
            return

        tx, ty = self.targets[self.current_idx]
        target_uv = self.target_mapper.project_via_homography((tx, ty), H)
        if target_uv is None:
            self._throttled("_last_aruco_log_ts",
                            "  [aruco] degenerate homography projection")
            return
        target_u, target_v = target_uv

        sample_idx = self.collector.sample_count()
        img_name = f"fix{self._fixation_id:02d}_sample{sample_idx:02d}.png"
        scene_img_name = f"fix{self._fixation_id:02d}_sample{sample_idx:02d}_scene.png"
        img_path = os.path.join(self.session_dir, img_name)
        scene_img_path = os.path.join(self.session_dir, scene_img_name)
        cv2.imwrite(img_path, eye_frame)
        cv2.imwrite(scene_img_path, scene_frame)

        px = float(pupil_center[0])
        py = float(pupil_center[1])
        self._pending_rows.append([
            img_name, self._fixation_id, tx, ty,
            f"{px:.3f}", f"{py:.3f}", f"{confidence:.4f}", f"{time.time():.3f}",
            f"{target_u:.3f}", f"{target_v:.3f}",
            _fmt_ts(eye_ts), _fmt_ts(scene_ts),
        ])
        self._pending_image_paths.append(img_path)
        self._pending_image_paths.append(scene_img_path)

        if self.recenter and self.cnn is not None:
            gaze = self.cnn.predict(cv2.cvtColor(eye_frame, cv2.COLOR_BGR2GRAY))
            self._cnn_errors.append(
                gaze - np.array([target_u, target_v]) / self.scene_size)

        result = self.collector.add(np.array(pupil_center, dtype=float),
                                    np.array([target_u, target_v], dtype=float))
        self._last_sample_ts = now
        if result is None:
            return
        if isinstance(result, CollectorReject):
            print(f"  {result.reason}")
            self.notice = result.reason
            self._discard_pending()
            self.is_collecting = False
            self.collector.reset()
            return
        assert isinstance(result, CollectorAccept)
        self._accept(result)

    # ---- Internals -----------------------------------------------------------

    def _accept(self, result: CollectorAccept) -> None:
        self.captured_pupil.append(result.pupil_median)
        self.captured_scene.append(result.scene_median)
        self.captured_screen.append(self.targets[self.current_idx])
        self._log_aruco_check(result.scene_median)
        append_label_rows(self.labels_path, self._pending_rows)
        self._pending_rows = []
        self._pending_image_paths = []
        self.is_collecting = False
        self.collector.reset()
        self._advance_or_finish()

    def _log_aruco_check(self, scene_median: np.ndarray) -> None:
        try:
            H_chk, reproj_err = self.target_mapper.cached_homography()
        except Exception as e:
            print(f"  ArUco detection error for fixation {self.current_idx}: {e}")
            return
        if H_chk is None:
            print(f"  ArUco: not all 4 markers visible for fixation {self.current_idx}")
            return
        tx, ty = self.targets[self.current_idx]
        proj_chk = self.target_mapper.project_via_homography((tx, ty), H_chk)
        if proj_chk is None:
            return
        u, vp = proj_chk
        err = math.sqrt((u - scene_median[0]) ** 2 + (vp - scene_median[1]) ** 2)
        print(f"  ArUco check: fixation {self.current_idx} predicted "
              f"({u:.1f},{vp:.1f}) vs label-median "
              f"({scene_median[0]:.1f},{scene_median[1]:.1f}), "
              f"err={err:.1f}px (reproj={reproj_err:.1f}px)")

    def _advance_or_finish(self) -> None:
        if self.current_idx + 1 >= self.total_points:
            self._finish()
        else:
            self.current_idx += 1
            captured = len(self.captured_pupil)
            if not self.is_collecting:
                # Only print after a successful capture, not after a skip
                if captured > 0 and (captured + len(self.skipped_indices)
                                     == self.current_idx):
                    print(f"  Captured {captured}/{self.total_points}. "
                          "Look at next dot, press 'c'.")

    def _finish(self) -> None:
        n = len(self.captured_pupil)
        skipped = len(self.skipped_indices)
        if self.recenter:
            self._recenter(n)
            self._end()
            return
        if isinstance(self.mapper, PolynomialGazeMapper):
            self.mapper.set_degree(self.mapper_degree)
        min_pts = self._min_fit_points()
        if n < min_pts:
            print(f"Not enough non-skipped points to fit "
                  f"({n} captured, {skipped} skipped). "
                  f"Need at least {min_pts}.")
            self._end()
            return

        try:
            report = self.mapper.fit(np.array(self.captured_pupil),
                                     np.array(self.captured_scene))
        except ValueError as e:
            print(str(e))
            self._end()
            return

        self._report_and_save(report)
        self._end()

    def _recenter(self, n: int) -> None:
        """Finish a one-point recenter: adjust the live fit (if there is one)
        and the CNN, in memory. calibration.json keeps the original, so 'l'
        undoes this."""
        if n < 1:
            print("No point captured — nothing adjusted.")
            return
        if self._cnn_errors:
            # Median error over the point, as in extras/simulate_recenter.py.
            error = np.median(self._cnn_errors, axis=0)
            self.cnn.recenter(error)
            off = np.linalg.norm(error * self.scene_size)
            print(f"CNN recentered: gaze was off by {off:.0f}px here.")
        if self.session_dir is not None:
            write_session_metadata(self.session_dir, self._build_snapshot(),
                                   report=None, degree=self.mapper_degree,
                                   phase="recenter")
        if not self.mapper.is_fitted():
            return
        before = self.mapper.predict(self.captured_pupil[0])
        shift = self.mapper.recenter(self.captured_pupil[0], self.captured_scene[0])
        if shift is None:
            print("Recenter failed: too far from the current calibration — "
                  "recalibrate with 'c'.")
            return
        moved = math.dist(before, self.captured_scene[0])
        print(f"Polynomial recentered: gaze was off by {moved:.0f}px here "
              f"(pupil shift {shift[0]:+.1f}, {shift[1]:+.1f}px). "
              "'l' restores the saved calibration.")

    def _min_fit_points(self) -> int:
        if isinstance(self.mapper, PolynomialGazeMapper):
            return {2: 6, 3: 10}[self.mapper.degree]
        return 6

    def _report_and_save(self, report: FitReport) -> None:
        skipped = len(self.skipped_indices)
        print(f"Polynomial calibration fitted ({report.n_points} points, "
              f"{skipped} skipped, degree {self.mapper_degree}).")
        print(f"  LOO error: avg={report.loo_avg_err:.1f}px, "
              f"max={report.loo_max_err:.1f}px")
        snapshot = self._build_snapshot()
        scene_w = snapshot.scene_size[0] if snapshot.scene_size is not None else 640
        # 4% of scene-cam width is a rough "is the fit usable" threshold;
        # caller can override by inspecting report directly.
        err_threshold = 0.04 * scene_w
        if report.loo_avg_err > err_threshold:
            print(f"  WARNING: High error (>{err_threshold:.0f}px at this "
                  "scene-cam resolution) — consider recalibrating.")
        source_session = (os.path.basename(os.path.normpath(self.session_dir))
                          if self.session_dir else None)
        save_calibration(snapshot, self.mapper, source_session=source_session)
        if self.session_dir is not None:
            write_session_metadata(self.session_dir, snapshot, report,
                                   self.mapper_degree)
        print("Calibration Complete!")

    def _end(self) -> None:
        self.is_active = False
        self.is_collecting = False
        self.current_idx = -1

    def _build_snapshot(self) -> CalibrationSnapshot:
        anchors = self.target_mapper.screen_anchor_points()
        aruco_screen_centers = (
            np.array([anchors[i] for i in ARUCO_IDS], dtype=float)
            if anchors else np.zeros((0, 2), dtype=float)
        )
        screen_size = ((self.screen_width, self.screen_height)
                       if self.screen_width is not None and self.screen_height is not None
                       else None)
        return CalibrationSnapshot(
            pupil_vectors=np.array(self.captured_pupil),
            scene_points=np.array(self.captured_scene),
            screen_points=np.array(self.captured_screen),
            aruco_screen_centers=aruco_screen_centers,
            scene_size=self.scene_size,
            screen_size=screen_size,
            camera_info=self.camera_info() if self.camera_info else None,
        )

    def _discard_pending(self) -> None:
        for p in self._pending_image_paths:
            try:
                os.remove(p)
            except OSError:
                pass
        self._pending_rows = []
        self._pending_image_paths = []

    def _throttled(self, ts_field: str, msg: str) -> None:
        now = time.time()
        last = getattr(self, ts_field)
        if now - last >= _LOG_THROTTLE_S:
            print(msg)
            setattr(self, ts_field, now)
