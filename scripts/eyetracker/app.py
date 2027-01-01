"""App — main run loop.

Construct an `App` with concrete instances of every replaceable axis
(camera sources, pupil detector, gates, gaze mapper + smoother, target
mapper, calibration routine, calibration overlay, runtime display) and
call `.run()`. The wiring of which concrete classes to use lives in
`__main__.py`, not here.
"""
import json
import os
import subprocess
import sys
import time
from typing import Optional

import cv2
import numpy as np

from scripts.eyetracker.calibration.routine import CalibrationRoutine
from scripts.eyetracker.cameras.base import CameraSource
from scripts.eyetracker.cameras.utils import crop_to_aspect_ratio
from scripts.eyetracker.display.base import CalibrationOverlay, Display
from scripts.eyetracker.gaze.base import GazeMapper
from scripts.eyetracker.gaze.click_recenter import ClickRecenter
from scripts.eyetracker.gaze.recenter import recenter_gaze
from scripts.eyetracker.gaze.smoothing import OneEuroSmoother
from scripts.eyetracker.pupil.base import PupilDetector
from scripts.eyetracker.pupil.gating import ConfidenceGate, JumpGate
from scripts.eyetracker.cameras.exposure_settle import settle_exposure
from scripts.eyetracker.config import (
    CORNER_CHECK_S,
    CORNER_MARKER_IDS,
    EXPOSURE_STEP_COARSE,
    EXPOSURE_STEP_FINE,
    EYE_EXPOSURE,
    EYE_EXPOSURE_STEP,
    EYE_EXPOSURE_TARGET_MEDIAN,
    TARGET_FIRST_HOLD_S,
    TARGET_SCENE_EXPOSURE_MAX,
)
from scripts.eyetracker.recording import StreamRecorder
from scripts.eyetracker.corner_markers import NONE_FOUND, corners_out_of_view
from scripts.eyetracker.scene.aruco_dict import detect_markers
from scripts.eyetracker.moving_target import preview_line
from scripts.eyetracker.scene.aruco_homography import ArucoHomography
from scripts.eyetracker.scene.marker_exposure import brightest_marker, next_exposure
from scripts.eyetracker.scene.marker_search import (
    by_id,
    find_markers,
    marker_centers,
    sensitive_detector,
)


_GATE_LOG_THROTTLE_S = 1.0
_TARGET_CHECK_S = 0.25      # faint-marker search + previews, before the dot starts
_RECENTER_MIN_SAMPLES = 5   # in the dot's first second, or the old recenter stays
_CORNER_NAMES = ("top left", "top right", "bottom right", "bottom left")

# A live USB eye cam occasionally drops a frame (read() returns None) without
# being gone for good — the eye module's bridge is flaky. Tolerate a burst of
# consecutive failures before declaring the stream dead, so one hiccup doesn't
# silently end the whole session. ~100 frames ≈ a couple seconds of dead stream.
_MAX_EYE_READ_FAILURES = 100


class App:
    def __init__(self,
                 *,
                 eye_cam: CameraSource,
                 scene_cam: Optional[CameraSource],
                 pupil: PupilDetector,
                 conf_gate: ConfidenceGate,
                 jump_gate: JumpGate,
                 mapper: GazeMapper,
                 smoother: OneEuroSmoother,
                 target_mapper: ArucoHomography,
                 quick_routine: CalibrationRoutine,
                 recenter_routine: CalibrationRoutine,
                 overlay: CalibrationOverlay,
                 display: Display,
                 cnn=None,
                 cnn_smoother: Optional[OneEuroSmoother] = None):
        self.eye_cam = eye_cam
        self.scene_cam = scene_cam
        self.pupil = pupil
        self.conf_gate = conf_gate
        self.jump_gate = jump_gate
        self.mapper = mapper
        self.smoother = smoother
        self.target_mapper = target_mapper
        self.quick_routine = quick_routine
        self.recenter_routine = recenter_routine
        # `routine` is the currently-active calibration state machine.
        # `_start_calibration` reassigns it to whichever routine the hotkey
        # selected (quick calibration or recenter).
        self.routine = quick_routine
        # All routines that need scene_size + jump_gate wired before use.
        self._all_routines = (quick_routine, recenter_routine)
        self.overlay = overlay
        self.display = display
        # gaze.cnn.CnnGaze, or None if there's no trained model; runs next to
        # the polynomial and needs no calibration.
        self.cnn = cnn
        self.cnn_smoother = cnn_smoother
        self.click_recenter = None if cnn is None else ClickRecenter(cnn, target_mapper)

        # Per-frame mutable state, all owned by the App instance.
        self.last_pupil_center: Optional[np.ndarray] = None
        self.last_confidence: float = 0.0
        # last_eye_frame is the CLEAN crop (saved into the dataset);
        # last_eye_frame_annotated has the pupil ellipse / status drawings
        # and feeds the display + the calibration preview.
        self.last_eye_frame: Optional[np.ndarray] = None
        self.last_eye_gray: Optional[np.ndarray] = None
        self.last_eye_frame_annotated: Optional[np.ndarray] = None
        self.last_scene_frame: Optional[np.ndarray] = None
        # Capture timestamps (host monotonic s) of last_eye_frame /
        # last_scene_frame; see CameraSource.last_timestamp.
        self.last_eye_ts: Optional[float] = None
        self.last_scene_ts: Optional[float] = None
        self._last_gate_log_ts: float = 0.0
        self.recorder: Optional[StreamRecorder] = None    # set while recording
        # Moving-target process, while one runs, and how many of its scene
        # frames had enough markers / a pupil (needed to label them).
        self._target_proc: Optional[subprocess.Popen] = None
        # Corner-marker process, during a plain ('w') recording.
        self._markers_proc: Optional[subprocess.Popen] = None
        self._markers_checked_ts = 0.0
        self._markers_layout: Optional[dict] = None     # markers.json
        self._markers_checks = 0
        self._markers_checks_ok = 0
        self._target_frames = 0
        self._target_frames_ok = 0
        self._target_pupil_ok = 0
        self._target_waiting = False        # until the dot starts
        self._target_checked_ts = 0.0
        self._target_old_exposure: Optional[int] = None     # to put back after
        self._target_faint_ok = False       # last faint-marker search
        # Recenter on the dot while it rests at the center, before it moves:
        # (CNN error or None, pupil, dot in the scene image) per frame.
        self._target_center = (0.0, 0.0)
        self._target_recenter_until: Optional[float] = None
        self._target_recenter: list = []
        self._sensitive_detector = sensitive_detector()

    # ---- entry point --------------------------------------------------------

    def run(self) -> None:
        if not self.eye_cam.open():
            print(f"Error: could not open eye camera ({self.eye_cam}).")
            return
        if self.scene_cam is not None and not self.scene_cam.open():
            self.scene_cam = None
        if self.scene_cam is not None:
            print(f"Scene cam: {self.scene_cam.width}x{self.scene_cam.height}")
            scene_size = (self.scene_cam.width, self.scene_cam.height)
            for routine in self._all_routines:
                routine.scene_size = scene_size

        for routine in self._all_routines:
            routine.jump_gate = self.jump_gate
            routine.camera_info = self._camera_info
        if EYE_EXPOSURE is None:
            self._settle_eye_exposure()
        self.display.open()

        print("Controls: 'c' = calibrate, "
              "'o' = one-point recenter, "
              "'w' = start / stop full-rate recording, "
              "'f' = follow a moving dot while recording, "
              "'r' = reset pupil 3D model, "
              "'q' = quit, space = pause")
        print("Scene exposure: '[' / ']' = darker / brighter (fine), "
              "'{' / '}' = darker / brighter (coarse) — also works during "
              "calibration")
        print("Eye exposure (locked; not during calibration): 'e' = re-settle "
              "to target, ',' / '.' = darker / brighter")
        print("During calibration: Esc = abort the current point and retry, "
              "'p' = camera preview, '-' / '=' = marker brightness")

        try:
            self._loop()
        finally:
            self._stop_recording()
            self.overlay.close()
            self.eye_cam.release()
            if self.scene_cam is not None:
                self.scene_cam.release()
            self.display.close()

    def _loop(self) -> None:
        consecutive_read_failures = 0
        while True:
            eye_frame = self.eye_cam.read()
            if eye_frame is None:
                # Don't treat a single dropped frame as end-of-stream — that
                # exits the app mid-session and looks like a mysterious crash.
                # Skip the frame and keep going; only give up after a sustained
                # outage (camera actually unplugged/dead).
                consecutive_read_failures += 1
                if consecutive_read_failures >= _MAX_EYE_READ_FAILURES:
                    print(f"[camera] eye cam returned no frame "
                          f"{consecutive_read_failures}x in a row — stopping.")
                    break
                if consecutive_read_failures == 1:
                    print("[camera] eye cam dropped a frame; retrying…")
                time.sleep(0.01)
                continue
            consecutive_read_failures = 0

            if self.recorder is not None and self.recorder.error:
                self._stop_recording()
            if self._target_proc is not None and self._target_proc.poll() is not None:
                self._stop_recording()

            report = self.recorder.click_report() if self.recorder is not None else None
            if report:
                print(f"[record] {report}")

            self.last_eye_ts = self.eye_cam.last_timestamp
            self._process_eye_frame(eye_frame)

            was_calibration_active = self.routine.is_active
            # Read the scene before tick() so each sample pairs this pass's eye
            # and scene frames, not the previous pass's scene frame.
            if self.scene_cam is not None:
                ext_frame = self.scene_cam.read()
                if ext_frame is not None:
                    self.last_scene_frame = ext_frame.copy()
                    self.last_scene_ts = self.scene_cam.last_timestamp
                    # One ArUco detection per frame, cached — the routine's
                    # tick() reuses it via cached_homography(). Only needed
                    # while calibrating (routine, overlay HUD, preview) or
                    # showing the moving target (its status line); on full-res 1080p it costs ~21 ms/frame
                    # on the Jetson, so outside calibration just clear the
                    # cache.
                    detect = self.routine.is_active or self._target_proc is not None
                    self.target_mapper.process_frame(
                        self.last_scene_frame if detect else None)
                    if self._target_proc is not None:
                        self._send_target_status()
                    if self._markers_proc is not None:
                        self._check_corner_markers()

                    gaze_xy = None
                    if self.mapper.is_fitted() and not self.routine.is_active:
                        gaze_xy = self._predict_gaze_scene_xy()
                    cnn_xy = None
                    if self.cnn is not None and not self.routine.is_active:
                        cnn_xy = self._predict_cnn_scene_xy()
                        if self._markers_proc is not None:
                            self._recenter_from_clicks()
                    self.display.show_scene(ext_frame, gaze_xy, cnn_xy)

            if self.routine.is_collecting:
                self.routine.tick(
                    pupil_center=self.last_pupil_center,
                    eye_frame=self.last_eye_frame,
                    scene_frame=self.last_scene_frame,
                    confidence=self.last_confidence,
                    eye_ts=self.last_eye_ts,
                    scene_ts=self.last_scene_ts,
                )

            if self.routine.is_active and self.overlay.is_open():
                self.overlay.exposure_status = self._exposure_overlay_text()
                self.overlay.pupil_ok = self.last_pupil_center is not None
                if self.overlay.preview_enabled:
                    self.overlay.preview_scene = self._annotated_scene_preview()
                    self.overlay.preview_eye = self._eye_preview()
                self.overlay.render(self.routine)
                self.overlay.pump()

            tk_key = self.overlay.poll_key()
            cv_key, raw = self.display.poll_key()
            key = tk_key or cv_key
            if not self._handle_key(key, raw):
                break

            # A calibration session can end either inside tick() above (the last
            # point was captured) or inside _handle_key() just above (the user
            # skipped the last point, which runs _finish()). Check the
            # active->inactive transition after both so the overlay is always
            # closed. Missing the skip-to-finish case leaves the Tk window
            # frozen open — and a later restart then spawns a second Tk root,
            # which is the "image pyimageN doesn't exist" crash.
            if was_calibration_active and not self.routine.is_active:
                self.overlay.close()
                if self.recorder is not None:
                    self._show_corner_markers()
                # Reset the gaze smoother so the new fit starts clean.
                self.smoother.reset()
                if self.cnn_smoother is not None:
                    self.cnn_smoother.reset()

    # ---- per-stage helpers --------------------------------------------------

    def _camera_info(self) -> dict:
        """Per-camera capture settings for session metadata: exposure in force
        and what eye_frame_ts / scene_frame_ts are."""
        info = {}
        for name, cam in (("eye", self.eye_cam), ("scene", self.scene_cam)):
            if cam is not None:
                exp = cam.exposure_value()
                info[name] = {**cam.capture_mode(),
                              "exposure_ms": None if exp is None else exp / 10.0,
                              "timestamp_source": cam.last_timestamp_source,
                              "timestamp_clock": cam.timestamp_clock_info()}
        return info

    def _process_eye_frame(self, frame: np.ndarray) -> None:
        """Crop, run pupil detector, gate, draw, send to display."""
        frame = crop_to_aspect_ratio(frame)
        self.last_eye_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.last_eye_gray = gray

        sample = self.pupil.detect(gray)
        confidence = sample.confidence if sample is not None else 0.0
        self.last_confidence = confidence

        accepted = None
        reject_reason = None
        if sample is None:
            reject_reason = "no detection"
        elif not self.conf_gate.accept(confidence):
            reject_reason = self.conf_gate.describe_reject(confidence)
        else:
            accepted = self.jump_gate.accept(sample.center)
            if accepted is None:
                reject_reason = self.jump_gate.describe_reject(
                    sample.center, confidence)

        if accepted is not None:
            self.last_pupil_center = accepted
            cv2.circle(frame, sample.center_px, 4, (0, 255, 0), -1)
            if sample.ellipse is not None:
                cv2.ellipse(frame, sample.ellipse, (20, 255, 255), 2)
            text = (f"Pupil: ({sample.center[0]:.1f}, {sample.center[1]:.1f})  "
                    f"conf={confidence:.2f}")
            cv2.putText(frame, text, (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            self.last_pupil_center = None
            cv2.circle(frame, (15, 15), 8, (0, 0, 255), -1)
            cv2.putText(frame, "SKIP", (28, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            if reject_reason is not None and reject_reason != "no detection":
                now = time.time()
                if now - self._last_gate_log_ts >= _GATE_LOG_THROTTLE_S:
                    print(f"[gate] reject: {reject_reason}")
                    self._last_gate_log_ts = now

        exposure_text = self._exposure_overlay_text()
        if exposure_text:
            cv2.putText(frame, exposure_text, (10, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        if self.recorder is not None:
            cv2.putText(frame, self.recorder.status(), (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        self.last_eye_frame_annotated = frame
        self.display.show_eye(frame)

    def _annotated_scene_preview(self, max_width: int = 560
                                 ) -> Optional[np.ndarray]:
        """Scene-cam view for the calibration overlay preview: clipped
        (blown-out) pixels tinted solid red, detected markers outlined,
        downscaled. The tint is applied before the outlines so a marker
        drowning in bloom shows red with no green box around it."""
        if self.last_scene_frame is None:
            return None
        preview = self.last_scene_frame.copy()
        clipped = preview.max(axis=2) >= 250
        preview[clipped] = (0, 0, 255)
        self.target_mapper.draw_cached_detections(preview)
        h, w = preview.shape[:2]
        if w > max_width:
            preview = cv2.resize(preview,
                                 (max_width, int(h * max_width / w)),
                                 interpolation=cv2.INTER_AREA)
        return preview

    def _eye_preview(self, max_width: int = 380) -> Optional[np.ndarray]:
        """Downscaled annotated eye frame (pupil ellipse + status drawings)
        for the calibration overlay preview."""
        frame = self.last_eye_frame_annotated
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w <= max_width:
            return frame
        return cv2.resize(frame, (max_width, int(h * max_width / w)),
                          interpolation=cv2.INTER_AREA)

    def _predict_gaze_scene_xy(self) -> Optional[tuple]:
        """Return (x, y) in scene-cam pixels, smoothed and clipped, or None
        if no current pupil sample."""
        if self.last_pupil_center is None or self.scene_cam is None:
            return None
        pred = self.mapper.predict(
            (float(self.last_pupil_center[0]), float(self.last_pupil_center[1]))
        )
        return self._clip_to_scene(self.smoother.add(pred))

    def _predict_cnn_scene_xy(self) -> Optional[tuple]:
        """Same for the CNN. None without a pupil: it would still answer for a
        closed eye."""
        if self.last_pupil_center is None or self.scene_cam is None:
            return None
        u, v = self.cnn.predict(self.last_eye_gray)
        if self._markers_proc is not None:
            self.click_recenter.add_gaze(self.last_eye_ts, (u, v))
        return self._clip_to_scene(self.cnn_smoother.add(
            (u * self.scene_cam.width, v * self.scene_cam.height)))

    def _clip_to_scene(self, xy) -> tuple:
        avg_u, avg_v = xy
        sw = self.scene_cam.width
        sh = self.scene_cam.height
        return (int(np.clip(avg_u, 0, sw - 1)),
                int(np.clip(avg_v, 0, sh - 1)))

    # ---- key dispatch -------------------------------------------------------

    def _handle_key(self, key: Optional[str], raw: int) -> bool:
        """Returns True to continue the loop, False to quit."""
        if key == 'q':
            return False
        if raw == ord(' '):
            self.display.wait_for_pause()
        elif key == 'c':
            if not self.routine.is_active:
                self._start_calibration(self.quick_routine)
            elif not self.routine.is_collecting:
                self.routine.begin_capture()
        elif key == 'o':
            if not self.routine.is_active:
                if self.mapper.is_fitted() or self.cnn is not None:
                    self._start_calibration(self.recenter_routine)
                else:
                    print("Nothing to recenter — calibrate ('c') first.")
        elif key == 'f' or (key == '\x1b' and self._target_proc is not None):
            if self._target_proc is None:
                self._start_moving_target()
            else:
                self._stop_recording()
        elif key == 'w':
            if self.recorder is None:
                self._start_recording()
                self._markers_checks = self._markers_checks_ok = 0
                self._markers_layout = None
                if self.click_recenter is not None:
                    self.click_recenter.clear()
                self._show_corner_markers()
            else:
                self._stop_recording()
        elif key == 's':
            if self.routine.is_active:
                self.routine.skip()
        elif key == 'esc':
            # Abort the in-progress fixation, stay on the same point
            # (no-op unless collecting).
            self.routine.abort_capture()
        elif key == 'r':
            self.pupil.reset()
            print("Pupil 3D model reset — give it ~30s to reconverge.")
        elif key == '[':
            self._nudge_exposure(-1, EXPOSURE_STEP_FINE)
        elif key == ']':
            self._nudge_exposure(+1, EXPOSURE_STEP_FINE)
        elif key == '{':
            self._nudge_exposure(-1, EXPOSURE_STEP_COARSE)
        elif key == '}':
            self._nudge_exposure(+1, EXPOSURE_STEP_COARSE)
        elif key == '-':
            self.overlay.nudge_marker_white(-1)
        elif key == '=':
            self.overlay.nudge_marker_white(+1)
        elif key == 'p':
            if self.routine.is_active:
                self.overlay.toggle_preview()
        elif key in ('e', ',', '.'):
            if self.routine.is_active or self.recorder is not None:
                # One session, one exposure: it's recorded per session and
                # sets where frame timestamps sit relative to mid-exposure.
                print("[exposure] eye exposure is locked during calibration "
                      "and recording")
            elif key == 'e':
                self._settle_eye_exposure()
            else:
                self._nudge_eye_exposure(-1 if key == ',' else +1)
        return True

    # ---- recording -----------------------------------------------------------

    def _start_recording(self, phase: str = "recording") -> None:
        cams = {"eye": self.eye_cam}
        if self.scene_cam is not None:
            cams["scene"] = self.scene_cam
        recorder = StreamRecorder(cams, self._camera_info, screen=phase == "recording")
        try:
            print(f"[record] recording to {recorder.start(phase)} ('w' stops)")
        except OSError as e:
            print(f"[record] could not start: {e}")
            return
        self.recorder = recorder

    def _marker_process(self, module: str) -> subprocess.Popen:
        """Start a screen-drawing helper for the current recording. It quits
        when its stdin closes."""
        cmd = [sys.executable, "-m", f"scripts.eyetracker.{module}",
               self.recorder.session_dir]
        white = getattr(self.overlay, "marker_white_level", None)
        if white is not None:
            cmd += ["--white", str(white)]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, bufsize=1)

    @staticmethod
    def _end_process(proc: subprocess.Popen) -> int:
        try:
            proc.stdin.close()      # tells it to quit
        except OSError:
            pass
        try:
            return proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait()

    def _show_corner_markers(self) -> None:
        if (self.recorder is not None and self.scene_cam is not None
                and self._markers_proc is None and sys.platform.startswith("linux")):
            self._markers_proc = self._marker_process("corner_markers")

    def _check_corner_markers(self) -> None:
        """Every so often, tell the marker process which corners are outside
        the scene image. Not every frame: detection costs ~20 ms."""
        now = time.monotonic()
        if now - self._markers_checked_ts < CORNER_CHECK_S:
            return
        self._markers_checked_ts = now
        if self._markers_layout is None:
            try:
                with open(os.path.join(self.recorder.session_dir, "markers.json")) as f:
                    self._markers_layout = json.load(f)
            except (OSError, ValueError):
                return          # the process is still starting
        corners, ids = detect_markers(self.last_scene_frame)
        found = {} if ids is None else {
            i: c.reshape(4, 2) for i, c in zip(ids.ravel().tolist(), corners)
            if i in CORNER_MARKER_IDS}
        self._markers_checks += 1
        self._markers_checks_ok += len(found) == len(CORNER_MARKER_IDS)
        h, w = self.last_scene_frame.shape[:2]
        out = corners_out_of_view(found, self._markers_layout, (w, h))
        try:
            self._markers_proc.stdin.write(
                (NONE_FOUND if out is None else " ".join(out)) + "\n")
        except OSError:
            pass    # it exited (its message is on the terminal)

    def _recenter_from_clicks(self) -> None:
        self.click_recenter.add_frame(self.last_scene_ts, self.last_scene_frame)
        self.click_recenter.add_clicks(self.recorder.new_clicks(), self._markers_layout)

    def _hide_corner_markers(self) -> None:
        if self._markers_proc is not None:
            self._end_process(self._markers_proc)
            self._markers_proc = None

    def _start_moving_target(self) -> None:
        """Record while a dot moves around the screen (moving_target.py)."""
        if self.routine.is_active or self.recorder is not None:
            print("[target] finish the calibration or recording first")
            return
        if self.scene_cam is None:
            print("[target] needs the scene camera")
            return
        # Adjusted until the dot starts (_send_target_status), and back after the
        # recording stops, so cameras_at_stop in its metadata has the one used.
        self._target_old_exposure = self.scene_cam.exposure_value()
        self.scene_cam.set_exposure(TARGET_SCENE_EXPOSURE_MAX)
        self._start_recording(phase="moving_target")
        if self.recorder is None:
            self._restore_scene_exposure()
            return
        self._target_frames = self._target_frames_ok = self._target_pupil_ok = 0
        self._target_waiting, self._target_faint_ok = True, False
        self._target_recenter_until, self._target_recenter = None, []
        self._target_proc = self._marker_process("moving_target")

    def _adjust_target_exposure(self, gray: np.ndarray, found: dict) -> None:
        old = self.scene_cam.exposure_value()
        if old is None:
            return
        brightest = brightest_marker(gray, found)
        if brightest is None and self._target_faint_ok:
            brightest = 0       # only the faint-marker search finds them
        new = next_exposure(old, brightest)
        if new != old:
            self.scene_cam.set_exposure(new)

    def _restore_scene_exposure(self) -> None:
        old, self._target_old_exposure = self._target_old_exposure, None
        if old is not None:
            self.scene_cam.set_exposure(old)

    def _send_target_status(self) -> None:
        """Tell the dot's process whether this frame can be labeled and, until
        the dot starts, what the cameras see."""
        folder, lines = self.recorder.session_dir, []
        if self._target_waiting:
            try:
                with open(os.path.join(folder, "target.json")) as f:
                    screen = json.load(f)["screen"]
            except (OSError, ValueError):
                return          # the process is still starting
            self.target_mapper.set_screen_size(screen["width"], screen["height"])
            if os.path.exists(os.path.join(folder, "target.csv")):
                self._target_waiting = False
                self._target_center = (screen["width"] / 2, screen["height"] / 2)
                self._target_recenter_until = time.monotonic() + TARGET_FIRST_HOLD_S
                # Count only the run itself, not the wait.
                self._target_frames = self._target_frames_ok = self._target_pupil_ok = 0
        found = by_id(*self.target_mapper.cached_detections(), self.target_mapper)
        markers_ok = len(found) == 4 or bool(marker_centers(found, self.target_mapper))
        now = time.monotonic()
        if self._target_recenter_until is not None:
            if now < self._target_recenter_until:
                self._add_recenter_sample(found)
            else:
                self._target_recenter_until = None
                self._recenter_on_target()
        if self._target_waiting and now - self._target_checked_ts >= _TARGET_CHECK_S:
            self._target_checked_ts = now
            gray = cv2.cvtColor(self.last_scene_frame, cv2.COLOR_BGR2GRAY)
            self._target_faint_ok = markers_ok or bool(find_markers(
                gray, self.target_mapper, self._sensitive_detector))
            self._adjust_target_exposure(gray, found)
            for name, image in (("scene", self._annotated_scene_preview()),
                                ("eye", self._eye_preview())):
                if image is not None:
                    lines.append(preview_line(name, image))
        if self._target_waiting:
            markers_ok = markers_ok or self._target_faint_ok
        self._target_frames += 1
        self._target_frames_ok += markers_ok
        self._target_pupil_ok += self.last_pupil_center is not None
        if self.last_pupil_center is None:
            status = "pupil not detected"
        elif not markers_ok:
            missing = [name for i, name in zip(self.target_mapper.marker_ids, _CORNER_NAMES)
                       if i not in found]
            status = "can't see marker " + ", ".join(missing) + " (needs any 3)"
        else:
            status = "ok"
        try:
            self._target_proc.stdin.write("".join(lines) + status + "\n")
        except OSError:
            pass    # it just exited; the loop notices on its next pass

    def _add_recenter_sample(self, found: dict) -> None:
        if self.last_pupil_center is None:
            return
        centers = marker_centers(found, self.target_mapper)
        if not centers:         # too faint for the normal search
            gray = cv2.cvtColor(self.last_scene_frame, cv2.COLOR_BGR2GRAY)
            centers = find_markers(gray, self.target_mapper, self._sensitive_detector)
        if not centers:
            return
        ids = self.target_mapper.marker_ids
        H, _ = self.target_mapper._homography_from(
            np.array([centers[i] for i in ids], dtype=float).reshape(4, 1, 2),
            np.array(ids))
        dot = None if H is None else self.target_mapper.project_via_homography(
            self._target_center, H)
        if dot is None:
            return
        error = None
        if self.cnn is not None:
            size = (self.scene_cam.width, self.scene_cam.height)
            error = np.array(self.cnn.predict(self.last_eye_gray)) - np.array(dot) / size
        self._target_recenter.append((error, self.last_pupil_center, dot))

    def _recenter_on_target(self) -> None:
        """The same correction as 'o', from the dot's first second."""
        samples, self._target_recenter = self._target_recenter, []
        if len(samples) < _RECENTER_MIN_SAMPLES:
            print("[target] pupil or markers missing at the start: not recentered")
            return
        errors, pupils, dots = zip(*samples)
        recenter_gaze(self.mapper, self.cnn, [e for e in errors if e is not None],
                      np.median(pupils, axis=0), np.median(dots, axis=0),
                      (self.scene_cam.width, self.scene_cam.height))
        self.smoother.reset()
        if self.cnn_smoother is not None:
            self.cnn_smoother.reset()

    def _end_target_process(self) -> None:
        proc, self._target_proc = self._target_proc, None
        code = self._end_process(proc)
        n = max(self._target_frames, 1)
        print(f"[target] {'finished' if code == 0 else 'stopped early'}; pupil "
              f"found in {100 * self._target_pupil_ok / n:.0f}% and enough markers "
              f"in {100 * self._target_frames_ok / n:.0f}% of checked frames")

    def _stop_recording(self) -> None:
        if self._target_proc is not None:
            self._end_target_process()
        self._hide_corner_markers()
        if self.recorder is None:
            return
        recorder, self.recorder = self.recorder, None
        streams = recorder.stop()
        self._restore_scene_exposure()
        for name, s in streams.items():
            print(f"[record] {name}: {s['frames']} frames in {s['duration_s']:.1f} s, "
                  f"{s['bytes'] / 1e6:.0f} MB, {s['missing_frames']} missing, "
                  f"{s['overflowed_frames']} lost to a slow disk"
                  + (f". STOPPED EARLY: {s['error']}" if s["error"] else ""))
        screen = recorder.screen_summary
        if screen is not None and screen.get("checks"):
            print(f"[record] screen: {screen['frames']} pictures, "
                  f"{screen['bytes'] / 1e6:.0f} MB, {screen['cpu_percent']:.0f}% of a CPU "
                  f"core, longest gap between checks {1e3 * screen['longest_gap_s']:.0f} ms"
                  + (f". STOPPED EARLY: {screen['error']}" if screen["error"] else ""))
        elif screen is not None:
            print(f"[record] screen NOT recorded: {screen['error']}")
        if recorder.click_count is not None:
            today = (f", {recorder.earlier_clicks + recorder.click_count} today"
                     if recorder.phase == "recording" else "")
            print(f"[record] {recorder.click_count} mouse clicks{today}")
        if recorder.phase == "recording" and self._markers_checks:
            print(f"[record] all 4 corner markers seen in "
                  f"{100 * self._markers_checks_ok / self._markers_checks:.0f}% "
                  "of checks")

    # ---- exposure controls ---------------------------------------------------

    def _nudge_exposure(self, direction: int, step_fraction: float) -> None:
        if self.scene_cam is None:
            return
        if not self.scene_cam.nudge_exposure(direction, step_fraction):
            print("[exposure] scene cam has no exposure control")

    def _settle_eye_exposure(self) -> None:
        """Software AE, once: set the eye cam's manual exposure so the eye
        image median hits the target, then leave it (cameras/exposure_settle)."""
        res = settle_exposure(self.eye_cam, EYE_EXPOSURE_TARGET_MEDIAN)
        if res is None:
            print("[exposure] eye cam has no exposure control; it runs on its "
                  "own auto exposure (unknown per-frame exposure)")
            return
        status = "locked" if res.converged else f"locked ({res.note})"
        print(f"[exposure] eye: {res.value / 10:.1f} ms, image median "
              f"{res.median:.0f} (target {EYE_EXPOSURE_TARGET_MEDIAN}), {status}. "
              "Headset on? 'e' re-settles, ',' / '.' adjust.")

    def _nudge_eye_exposure(self, direction: int) -> None:
        value = self.eye_cam.exposure_value()
        if value is None:
            print("[exposure] eye cam has no exposure control")
            return
        if self.eye_cam.set_exposure(value + direction * EYE_EXPOSURE_STEP):
            print(f"[exposure] eye: {self.eye_cam.exposure_value() / 10:.1f} ms")

    def _exposure_overlay_text(self) -> str:
        """One-line summary of the eye + scene cams' exposure state; empty
        parts are dropped for cams without exposure control."""
        parts = []
        eye = self.eye_cam.exposure_value()
        if eye is not None:
            parts.append(f"eye:{eye / 10:.1f}ms")
        if self.scene_cam is not None:
            state = self.scene_cam.exposure_status()
            if state is not None:
                parts.append(f"scene:{state}")
        return "  ".join(parts)

    def _start_calibration(self, routine: CalibrationRoutine) -> None:
        self._hide_corner_markers()     # they'd cover the calibration's own
        if self.click_recenter is not None:
            self.click_recenter.clear()     # an 'o' is newer than earlier clicks
        self.routine = routine
        sw, sh = self.overlay.open()
        self.target_mapper.set_screen_size(sw, sh)
        if self.scene_cam is not None:
            self.routine.scene_size = (self.scene_cam.width, self.scene_cam.height)
        self.routine.start(sw, sh)
