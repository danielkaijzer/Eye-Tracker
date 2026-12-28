"""Tunable constants, grouped by concern.

Lives at the package root so any module can `from scripts.eyetracker.config import X`
without crossing concerns. Anything you'd reach for to retune behavior lives here.
"""
import math


# ---- Eye camera --------------------------------------------------------------
# Eye frames are center-cropped to 4:3 and resized to EYE_CAM_RESOLUTION
# (cameras/utils.py) before pupil detection, so pupil coordinates and saved eye
# images are 640x480 whatever mode the camera runs in.
# STALE: EYE_CAM_FOV_DEG (80° diagonal) is the retired Sonix GC0308's lens. The
# Arducam OV9281's lens is ~70° horizontal (3d-files/MEASUREMENTS.md), and the
# effective FOV of the cropped frame depends on the camera's native mode. This
# value sets pye3d's focal length and is written to metadata.json; see TODO.md
# (Capture architecture). EYE_CAM_FOV_IS_DIAGONAL controls the focal-length math.
EYE_CAM_RESOLUTION = (640, 480)
EYE_CAM_FOV_DEG = 80.0
EYE_CAM_FOV_IS_DIAGONAL = True


def _compute_eye_focal_length_px():
    w, h = EYE_CAM_RESOLUTION
    ref = math.sqrt(w * w + h * h) if EYE_CAM_FOV_IS_DIAGONAL else w
    return (ref / 2.0) / math.tan(math.radians(EYE_CAM_FOV_DEG / 2.0))


EYE_CAM_FOCAL_LENGTH_PX = _compute_eye_focal_length_px()

# Native mode requested from the eye cam (Linux; macOS keeps its default): MJPG at
# EYE_CAM_RESOLUTION and this rate, the OV9281's maximum. Pinned so sessions stay
# comparable. 100 fps, the driver default used until 2026-12-25, has the same
# framing. Changing the mode can move the eye image, invalidates eye intrinsics /
# extrinsics, and may change the timestamp offset (docs/timestamping.md).
EYE_CAM_FPS = 120

# Software vertical flip of the eye image (the camera has no hardware flip
# control). Depends on how the camera sits in the headset mount: the Mac-era
# rig needed True; the current Jetson rig shows the eye upright with False.
# Orientation doesn't affect gaze accuracy (the polynomial is fit in whatever
# frame the pupil is detected in), but calibrations saved with one setting
# don't transfer to the other.
EYE_CAM_FLIP_VERTICAL = False

# The eye camera's exposure isn't driven from the app yet; it runs on the
# camera's auto exposure. (An older eye cam couldn't disable AE over UVC.) The
# current Arducam OV9281 can, verified on Linux 2026-09-23: manual
# exposure_time_absolute 5-99 (0.5-9.9 ms at 100 fps) scales the image as
# expected. In auto mode it does NOT report the exposure it picked (the control
# keeps the last manual value), so the real exposure can't be logged. Pin it
# (manual) if exposure-dependent timing matters; see docs/timestamping.md.
# Gain/exposure from the terminal: docs/uvc_exposure_cheatsheet.md
# (id 0x0c45:0x6366, a Sonix bridge id shared by other cams).
# On Linux the app finds the eye cam by this USB id; the serial decides if
# several connected cameras share it.
EYE_UVC_ID = "0x0c45:0x6366"
EYE_USB_SERIAL = "UC762"

# Eye cam exposure, in UVC exposure_time_absolute units (100 us). The eye cam
# is always opened in manual mode (its own auto exposure off), so one session
# has one known exposure (recorded in metadata.json), which pins where a
# frame's timestamp sits relative to mid-exposure (docs/timestamping.md).
# None = settle once at startup to EYE_EXPOSURE_TARGET_MEDIAN (software AE,
# cameras/exposure_settle.py) and keep it; an int = use exactly that. It then
# only changes on request ('e' re-settles, ',' / '.' step by
# EYE_EXPOSURE_STEP), never during a calibration. Longest usable exposure is
# the frame period (82 at 120 fps).
EYE_EXPOSURE = None
# Median gray the camera's own AE chose on the eye in well-calibrated sessions
# (2026-09-23: 89-107; only the glint saturates).
EYE_EXPOSURE_TARGET_MEDIAN = 96
EYE_EXPOSURE_STEP = 5


# ---- Scene camera ------------------------------------------------------------
SCENE_REQUEST_WIDTH = 1920
SCENE_REQUEST_HEIGHT = 1080

# USB vendor:product of the scene cam (Realtek OV5640): picks it on Linux and
# selects it for exposure control. The scene cam is manual-only and
# `exposure-time-abs` genuinely drives sensor integration time (range 1-10000).
# SCENE_EXPOSURE is the initial value applied at startup, in 100 us units; None
# leaves the device default (332). Short, because head motion blurs the screen
# markers away. 10 ms is one refresh of the 100 Hz monitor.
SCENE_UVC_ID = "0x0bda:0xd565"
SCENE_EXPOSURE = 100


# ---- Exposure controls -------------------------------------------------------
# Linux goes through v4l2-ctl (cameras/v4l2.py). On macOS OpenCV/AVFoundation
# can't set exposure, so we shell out to uvc-util (jtfrey/uvc-util): build it and
# put it on PATH or set UVC_UTIL_PATH (see requirements.txt).
#
# Two nudge sizes for the '[' / ']' (fine) and '{' / '}' (coarse) hotkeys, each
# a fraction of the exposure-time range (1-10000): fine ≈ 10 units, coarse ≈ 500.
EXPOSURE_STEP_FINE = 0.001
EXPOSURE_STEP_COARSE = 0.05


# ---- Calibration monitor -----------------------------------------------------
# Physical specs of the monitor the calibration overlay is drawn on. The pixel
# size is NOT configured here — the Tk overlay reads it at runtime — these only
# annotate session metadata.json (e.g. to convert screen px to mm / visual
# angle offline). Current rig: Jetson + Philips 221V8LB (21.5" 1920x1080 VA),
# active area 476.64 x 268.11 mm per the Philips datasheet (0.24825 mm pitch).
# The panel's EDID misreports its size (xrandr says 1394x784 mm), so don't
# trust auto-detected mm. Update these if you calibrate on a different screen.
SCREEN_MODEL = "Philips 221V8LB"
SCREEN_PHYSICAL_MM = (476.64, 268.11)


# ---- Display window ----------------------------------------------------------
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480


# ---- Pupil detection ---------------------------------------------------------
# Library confidence = min(0.99, support/circ) * (support/total_edges)^2.
# Clean pupils typically score > 0.8; 0.25 is permissive.
CONF_THRESH = 0.25

# Largest pupil the 2D detector accepts (long axis, px in the 640x480 image). The
# library's default of 100 silently rejected pupils that open wide in a dark room
# (97-110 px on the rig); the iris is ~200 px.
PUPIL_MAX_DIAMETER_PX = 150

# Outlier rejection on pupil center. A fast saccade to an extreme-gaze
# angle moves the pupil ~200-300 px in a single 30fps frame, so the
# threshold needs to accommodate that — only catches catastrophic flips.
PUPIL_BUFFER_SIZE = 7
PUPIL_JUMP_THRESH = 400.0


# ---- Gaze smoothing (1€ filter) ----------------------------------------------
# min_cutoff: low-speed cutoff (Hz). Lower = steadier fixations, more lag.
# beta: speed coefficient. Higher = tracks saccades faster, less smoothing.
# d_cutoff: cutoff on the speed estimate; rarely needs tuning.
GAZE_MIN_CUTOFF = 1.0
GAZE_BETA = 0.05
GAZE_D_CUTOFF = 1.0


# ---- Calibration -------------------------------------------------------------
# Active calibration target: a red disc (easy to find) with a black cross and a
# small center dot to aim at (after Thaler et al. 2013). The label assumes the
# user looks at the exact center; the plain 40 px dot used before 2026-12-25 was
# ~25 scene px wide, so gaze near its edge was mislabeled by up to ~12 px.
CALIB_TARGET_RADIUS_PX = 20
CALIB_TARGET_CROSS_PX = 10           # cross line width
CALIB_TARGET_CENTER_RADIUS_PX = 4    # center dot

CALIB_SAMPLES = 15
CALIB_INLIERS = 10
CALIB_STD_THRESH = 12.0
CALIB_SCENE_STD_THRESH = 10.0
CALIB_WARMUP = 5
# Abort a stuck fixation: while collecting, if no sample has landed for this
# long (pupil lost, markers dropped, glare), stop collecting and return to the
# idle "press 'c'" state on the same point instead of hanging until the user
# drifts and pollutes the capture. Warmup frames don't count toward the clock.
CALIB_SAMPLE_TIMEOUT_S = 5.0

# Quick cal: 3x3 grid (9 pts = 4 corners + 4 edge midpoints + center) with a
# degree-2 polynomial (6 coeffs, so 1.5x overdetermined — enough to average out
# pupil jitter while keeping the per-axis x^2/y^2 edge correction).
CALIB_QUICK_ROWS = 3
CALIB_QUICK_COLS = 3
CALIB_QUICK_MARGIN = 220
CALIB_QUICK_DEGREE = 2

# Detailed cal: 5x4 grid (20 pts) degree-3 polynomial (10 coeffs, so 2x
# overdetermined). Smaller margin pushes targets closer to the edges
# (where the polynomial bends hardest); 2-pass recapture trims outliers.
# Margin must clear the ArUco quiet zone + active-target halo (~30px):
# 140 quiet zone + 30 halo + 10 slack = 180.
CALIB_DETAILED_ROWS = 4
CALIB_DETAILED_COLS = 5
CALIB_DETAILED_MARGIN = 180
CALIB_DETAILED_DEGREE = 3
CALIB_DETAILED_RECAPTURE_WORST = 5

# Multi-pose cal ('m'): run a grid at several head orientations in ONE session
# (without removing the headset) so the eye sweeps a wider range than a head-on
# screen allows, extending pupil/scene coverage toward the full oculomotor
# range. Each pose is captured static; the user repositions only between poses.
# CALIB_POSES grids x CALIB_MULTIPOSE_(ROWS*COLS) points feed a single fit, so
# keep the grid modest. Recapture is disabled in multi-pose (pose-ambiguous).
# 3 = head-on + left + right (horizontal coverage), which is most of the gain
# for a much shorter session. Bump toward 5 to add the down/up poses (vertical
# coverage) at the cost of more user effort; CALIB_POSE_GUIDANCE supports up to
# 5 before falling back to a generic prompt.
CALIB_POSES = 3
CALIB_MULTIPOSE_ROWS = 3
CALIB_MULTIPOSE_COLS = 4
CALIB_MULTIPOSE_MARGIN = 180
CALIB_MULTIPOSE_DEGREE = 3
# Guidance shown per 1-based pose. Poses beyond this list fall back to a
# generic prompt (see CalibrationRoutine.next_pose_guidance).
CALIB_POSE_GUIDANCE = (
    "look head-on — face the screen squarely",
    "turn your head LEFT, keep looking at the screen",
    "turn your head RIGHT, keep looking at the screen",
    "tilt your head DOWN (chin down), keep looking at the screen",
    "tilt your head UP (chin up), keep looking at the screen",
)

# Validation capture ('v'): runs the detailed grid but fits nothing and leaves
# the live calibration untouched — it saves a session tagged phase="validation"
# whose held-out (pupil, scene-label) pairs measure_gaze_accuracy.py reads via
# --val. Run it at a steep head angle to probe accuracy outside the calibrated
# region.
CALIB_VALIDATION_DEGREE = 3


# ---- Moving target ('f') -----------------------------------------------------
# A dot to follow during a full-rate recording (moving_target.py): glides
# between random points with a short rest at each. No jumps: the eye needs ~0.5 s
# to settle after one, and glides track just as accurately (docs/findings.md).
TARGET_DURATION_S = 30              # short, so it gets run often: see findings.md
TARGET_DRAW_HZ = 100
# Scene exposure (100 us units) for the run: set from the markers while it waits to
# start, then held, then back to what it was. The max is longer than SCENE_EXPOSURE to
# find markers a steep angle makes faint; 33 ms blurs them (docs/findings.md).
TARGET_SCENE_EXPOSURE_MIN = 20
TARGET_SCENE_EXPOSURE_MAX = 200
TARGET_MARKER_WHITE = (205, 235)    # wanted level of the brightest marker, of 255
TARGET_GLIDE_PX_S = (200, 450)      # average speed (peak ~1.6x); error grows above
TARGET_HOLD_S = (0.2, 0.5)
TARGET_EDGE_MARGIN_PX = 60


# ---- ArUco corner markers ----------------------------------------------------
# IDs: 0=TL, 1=TR, 2=BR, 3=BL.
ARUCO_DICT_NAME = "DICT_4X4_50"
ARUCO_MARKER_PX = 120
ARUCO_QUIET_ZONE_PX = 140
ARUCO_IDS = (0, 1, 2, 3)
# Displayed brightness (0-255) of the marker white cells AND quiet zones —
# they must match or detection contrast suffers. Full white can bloom/clip on
# the scene cam; dropping toward grey keeps the cells in the sensor's linear
# range. ArUco thresholds adaptively so grey-on-black still detects; keep
# comfortably above the black cells. Adjustable live with '-' / '=' during
# calibration (steps of ARUCO_WHITE_STEP, floor at ARUCO_WHITE_MIN).
ARUCO_WHITE_LEVEL = 255
ARUCO_WHITE_STEP = 15
ARUCO_WHITE_MIN = 60

# Smaller click-through markers shown during 'w' recordings (corner_markers.py).
# Same corner order, other ids. Smaller is less in the way but lost sooner to motion
# blur than 72 px (docs/findings.md, Cameras).
CORNER_MARKER_IDS = (4, 5, 6, 7)
CORNER_MARKER_PX = 72               # 12 px per cell
CORNER_MARKER_ZONE_PX = 84
CORNER_CHECK_S = 0.4                # how often to look for them during a recording
