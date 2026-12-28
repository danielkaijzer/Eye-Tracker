"""Entry point: `python -m scripts.eyetracker`.

This is the only place that decides which concrete implementation of each
ABC to use. Swap a class here (e.g. PolynomialGazeMapper -> TpsGazeMapper)
and nothing else needs to change.
"""
import argparse
import faulthandler
import functools
import os

import cv2

# Dump a Python-level stack to stderr on a fatal signal (segfault/abort). The
# pupil_detectors/pye3d C extensions can crash the process with no traceback;
# this makes the next such crash show exactly where it died. Harmless otherwise.
faulthandler.enable()

from scripts.eyetracker.app import App
from scripts.eyetracker.calibration.collector import SampleCollector
from scripts.eyetracker.calibration.paths import gaze_cnn_path
from scripts.eyetracker.calibration.routine import CalibrationRoutine
from scripts.eyetracker.calibration.targets import CenterPattern, GridPattern
from scripts.eyetracker.cameras.discovery import (
    detect_cameras,
    eye_first,
    identify_camera,
    pick_scene_index,
)
from scripts.eyetracker.cameras.opencv_source import IS_LINUX, CameraSettings, OpenCVCamera
from scripts.eyetracker.config import (
    GAZE_BETA,
    GAZE_D_CUTOFF,
    GAZE_MIN_CUTOFF,
    CALIB_DETAILED_COLS,
    CALIB_DETAILED_DEGREE,
    CALIB_DETAILED_MARGIN,
    CALIB_DETAILED_RECAPTURE_WORST,
    CALIB_DETAILED_ROWS,
    CALIB_INLIERS,
    CALIB_MULTIPOSE_COLS,
    CALIB_MULTIPOSE_DEGREE,
    CALIB_MULTIPOSE_MARGIN,
    CALIB_MULTIPOSE_ROWS,
    CALIB_POSES,
    CALIB_VALIDATION_DEGREE,
    CALIB_QUICK_COLS,
    CALIB_QUICK_DEGREE,
    CALIB_QUICK_MARGIN,
    CALIB_QUICK_ROWS,
    CALIB_SAMPLES,
    CALIB_SCENE_STD_THRESH,
    CALIB_STD_THRESH,
    CALIB_WARMUP,
    CONF_THRESH,
    EYE_USB_SERIAL,
    EYE_UVC_ID,
    EYE_CAM_FLIP_VERTICAL,
    EYE_EXPOSURE,
    EYE_CAM_FOCAL_LENGTH_PX,
    EYE_CAM_FPS,
    EYE_CAM_RESOLUTION,
    PUPIL_BUFFER_SIZE,
    PUPIL_JUMP_THRESH,
    SCENE_EXPOSURE,
    SCENE_REQUEST_HEIGHT,
    SCENE_REQUEST_WIDTH,
    SCENE_UVC_ID,
)
from scripts.eyetracker.display.cv_display import CvDisplay
from scripts.eyetracker.display.selection_gui import SelectionGui
from scripts.eyetracker.display.tk_overlay import TkCalibrationOverlay
from scripts.eyetracker.gaze.polynomial import PolynomialGazeMapper
from scripts.eyetracker.gaze.smoothing import OneEuroSmoother
from scripts.eyetracker.pupil.gating import ConfidenceGate, JumpGate
from scripts.eyetracker.pupil.process import ProcessPupilDetector
from scripts.eyetracker.pupil.pupil_labs import PupilLabsDetector
from scripts.eyetracker.scene.aruco_homography import ArucoHomography


def _eye_cam_settings() -> CameraSettings:
    # uvc_id enables the exposure controller, which opens the cam in manual
    # exposure (see config.EYE_EXPOSURE).
    width, height = EYE_CAM_RESOLUTION
    mode = (dict(request_width=width, request_height=height, request_fps=EYE_CAM_FPS)
            if IS_LINUX else {})
    return CameraSettings(flip_vertical=EYE_CAM_FLIP_VERTICAL,
                          uvc_id=EYE_UVC_ID, exposure=EYE_EXPOSURE, **mode)


def _scene_cam_settings() -> CameraSettings:
    return CameraSettings(request_width=SCENE_REQUEST_WIDTH,
                          request_height=SCENE_REQUEST_HEIGHT,
                          uvc_id=SCENE_UVC_ID,
                          exposure=SCENE_EXPOSURE)


def _load_cnn():
    """The trained gaze CNN, or None: the App works without it."""
    path = gaze_cnn_path()
    if not os.path.exists(path):
        print("Gaze CNN: no trained model (docs/training.md)")
        return None
    try:
        from scripts.eyetracker.gaze.cnn import CnnGaze     # slow: loads torch
        cnn = CnnGaze(path)
    except Exception as e:      # no torch, or a file from another version
        print(f"Gaze CNN: not used: {type(e).__name__}: {e}")
        return None
    print(f"Gaze CNN: loaded, green dot, no calibration needed "
          f"({cnn.held_out_median_px:.0f} px median on unseen sittings)")
    return cnn


def _build_app(eye_index: int, scene_index: int) -> App:
    eye_cam = OpenCVCamera(eye_index, _eye_cam_settings())
    scene_cam = OpenCVCamera(scene_index, _scene_cam_settings())

    target_mapper = ArucoHomography()
    # Shared mapper — each routine sets its desired degree before fitting,
    # so whichever routine ran most recently is reflected in `mapper.degree`.
    mapper = PolynomialGazeMapper(degree=CALIB_QUICK_DEGREE)
    collector_kwargs = dict(
        samples=CALIB_SAMPLES,
        inliers=CALIB_INLIERS,
        pupil_std_thresh=CALIB_STD_THRESH,
        scene_std_thresh=CALIB_SCENE_STD_THRESH,
        warmup=CALIB_WARMUP,
    )
    quick_routine = CalibrationRoutine(
        pattern=GridPattern(rows=CALIB_QUICK_ROWS, cols=CALIB_QUICK_COLS,
                            margin=CALIB_QUICK_MARGIN),
        collector=SampleCollector(**collector_kwargs),
        target_mapper=target_mapper,
        mapper=mapper,
        mapper_degree=CALIB_QUICK_DEGREE,
        recapture_worst_n=0,
        label="quick calibration",
    )
    detailed_routine = CalibrationRoutine(
        pattern=GridPattern(rows=CALIB_DETAILED_ROWS, cols=CALIB_DETAILED_COLS,
                            margin=CALIB_DETAILED_MARGIN),
        collector=SampleCollector(**collector_kwargs),
        target_mapper=target_mapper,
        mapper=mapper,
        mapper_degree=CALIB_DETAILED_DEGREE,
        recapture_worst_n=CALIB_DETAILED_RECAPTURE_WORST,
        label="detailed calibration",
    )
    multipose_routine = CalibrationRoutine(
        pattern=GridPattern(rows=CALIB_MULTIPOSE_ROWS, cols=CALIB_MULTIPOSE_COLS,
                            margin=CALIB_MULTIPOSE_MARGIN),
        collector=SampleCollector(**collector_kwargs),
        target_mapper=target_mapper,
        mapper=mapper,
        mapper_degree=CALIB_MULTIPOSE_DEGREE,
        recapture_worst_n=0,  # pose-ambiguous; disabled in multi-pose
        num_poses=CALIB_POSES,
        label="multi-pose calibration",
    )
    validation_routine = CalibrationRoutine(
        pattern=GridPattern(rows=CALIB_DETAILED_ROWS, cols=CALIB_DETAILED_COLS,
                            margin=CALIB_DETAILED_MARGIN),
        collector=SampleCollector(**collector_kwargs),
        target_mapper=target_mapper,
        mapper=mapper,
        mapper_degree=CALIB_VALIDATION_DEGREE,
        recapture_worst_n=0,
        fit_on_finish=False,  # collect-only; never touches the live fit
        label="validation",
    )
    cnn = _load_cnn()
    recenter_routine = CalibrationRoutine(
        pattern=CenterPattern(),
        collector=SampleCollector(**collector_kwargs),
        target_mapper=target_mapper,
        mapper=mapper,
        recenter=True,
        cnn=cnn,
        label="one-point recenter",
    )
    return App(
        eye_cam=eye_cam,
        scene_cam=scene_cam,
        pupil=ProcessPupilDetector(functools.partial(
            PupilLabsDetector, focal_length_px=EYE_CAM_FOCAL_LENGTH_PX)),
        conf_gate=ConfidenceGate(threshold=CONF_THRESH),
        jump_gate=JumpGate(threshold_px=PUPIL_JUMP_THRESH,
                           buffer_size=PUPIL_BUFFER_SIZE),
        mapper=mapper,
        smoother=OneEuroSmoother(min_cutoff=GAZE_MIN_CUTOFF,
                                 beta=GAZE_BETA,
                                 d_cutoff=GAZE_D_CUTOFF),
        target_mapper=target_mapper,
        quick_routine=quick_routine,
        detailed_routine=detailed_routine,
        multipose_routine=multipose_routine,
        validation_routine=validation_routine,
        recenter_routine=recenter_routine,
        overlay=TkCalibrationOverlay(target_mapper=target_mapper),
        display=CvDisplay(with_scene=True),
        cnn=cnn,
        cnn_smoother=OneEuroSmoother(min_cutoff=GAZE_MIN_CUTOFF,
                                     beta=GAZE_BETA,
                                     d_cutoff=GAZE_D_CUTOFF),
    )


def _run_video(path: str) -> None:
    """Standalone path for replaying a recorded eye-cam video.
    No scene cam, no calibration UI — just pupil detection."""
    pupil = PupilLabsDetector(focal_length_px=EYE_CAM_FOCAL_LENGTH_PX)
    conf_gate = ConfidenceGate(threshold=CONF_THRESH)
    jump_gate = JumpGate(threshold_px=PUPIL_JUMP_THRESH,
                         buffer_size=PUPIL_BUFFER_SIZE)
    display = CvDisplay(with_scene=False)
    display.open()

    from scripts.eyetracker.cameras.utils import crop_to_aspect_ratio
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = crop_to_aspect_ratio(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sample = pupil.detect(gray)
            if sample is not None and conf_gate.accept(sample.confidence):
                accepted = jump_gate.accept(sample.center)
                if accepted is not None:
                    cv2.circle(frame, sample.center_px, 4, (0, 255, 0), -1)
                    if sample.ellipse is not None:
                        cv2.ellipse(frame, sample.ellipse, (20, 255, 255), 2)
            display.show_eye(frame)
            key, raw = display.poll_key()
            if key == 'q':
                break
            if raw == ord(' '):
                display.wait_for_pause()
    finally:
        cap.release()
        display.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m scripts.eyetracker")
    parser.add_argument("--pick-camera", action="store_true",
                        help="choose the eye camera, or a video file to replay, "
                             "in a dialog instead of finding the cameras automatically")
    args = parser.parse_args()

    note = ""
    if IS_LINUX and not args.pick_camera:
        eye_index, eye = identify_camera("eye", EYE_UVC_ID, EYE_USB_SERIAL)
        scene_index, scene = identify_camera("scene", SCENE_UVC_ID)
        if eye_index is not None and scene_index is not None:
            print(f"Eye cam: /dev/video{eye_index} ({eye}), "
                  f"scene cam: /dev/video{scene_index} ({scene})")
            _build_app(eye_index, scene_index).run()
            return
        problems = [why for idx, why in ((eye_index, eye), (scene_index, scene))
                    if idx is None]
        note = f"Asking which camera to use: {'; '.join(problems)}."
        print(note)

    cameras = eye_first(detect_cameras(), EYE_UVC_ID)
    result = SelectionGui().pick(cameras, note)
    if result is None:
        return
    kind, val = result
    if kind == "camera":
        eye_index = int(val)
        scene_index = pick_scene_index(eye_index, cameras, SCENE_UVC_ID)
        print(f"Eye cam index {eye_index}, scene cam index {scene_index}")
        _build_app(eye_index, scene_index).run()
    elif kind == "video":
        _run_video(str(val))


if __name__ == "__main__":
    main()
