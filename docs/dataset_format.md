# Dataset & calibration on-disk format

The pipeline records calibration/collection sessions as a **dataset of record** for
later analysis and CNN training. Each artifact uses the format that fits its job —
JSON for small structured/provenance data, CSV for append-during-capture sample
rows, image files for frames.

## Layout

```
data/calibration/
  session_<ts>/
    metadata.json            # per-session record (intrinsics, extrinsics, provenance)
    labels.csv               # one row per accepted sample
    fixNN_sampleNN.png       # eye-cam frame
    fixNN_sampleNN_scene.png # scene-cam frame
data/recordings/             # full-rate recordings (key 'w'); may be a symlink
  session_<ts>/
    metadata.json
    eye.mjpeg, scene.mjpeg   # original camera JPEGs, back to back
    eye_frames.csv, scene_frames.csv   # one row per frame
    screen.mjpeg, screen_frames.csv    # the screen, one row per change ('w', Linux)
scripts/eyetracker/
  scene_intrinsics.json      # scene-cam intrinsics (K, dist)
  eye_intrinsics.json        # eye-cam intrinsics, in the app's cropped 640x480 frames
rig_calibrations/
  <rig_id>.json              # written by scripts/extras/calibrate_extrinsics.py
```

## Artifacts

### `session_<ts>/metadata.json` — the dataset record
Self-contained: each session inlines a snapshot of the active intrinsics/extrinsics
so it stays interpretable even if the cameras or central calibration files change.
Fields the pipeline does not yet produce are `null` placeholders (filled later by the
extrinsics jig and richer per-frame capture).

```json
{ "session_id": "session_<ts>", "created_at": "<iso>", "timestamp": 0.0,
  "phase": "calibration",
  "subject_id": null, "glasses": null, "headset_model_version": null, "kappa_deg": null,
  "software": { "pupil_detector": null, "pye3d": null, "app_git_sha": null },
  "screen":   { "width": w, "height": h },
  "scene_cam":{ "width": w, "height": h, "fps": 30.0, "identifier": null,
                "native_width": w, "native_height": h, "pixel_format": "MJPG",
                "exposure_ms": 33.2, "timestamp_source": "uvc_pts",
                "timestamp_clock": "device clock ... MHz (... ppm), envelope residual ... ms" },
  "eye_cam":  { "width": w, "height": h, "fps": 120.6, "fov_deg": 80.0, "identifier": null,
                "native_width": 640, "native_height": 480, "pixel_format": "MJPG",
                "exposure_ms": 6.3, "timestamp_source": "uvc_pts", "timestamp_clock": "..." },
  "aruco":    { "dict_name": "...", "dict_id": n, "marker_px": n, "quiet_zone_px": n,
                "ids": [...], "screen_centers": [[x, y], ...] },
  "calibration_target": { "style": "bullseye", "diameter_px": 40, "cross_px": 10,
                          "center_diameter_px": 8 },
  "rig_calibration_id": null,
  "intrinsics": { "eye": null, "scene": { "K": [[...]], "dist": [...], "reproj_rms": n } },
  "extrinsics": null,
  "fit": { "degree": 2, "n_points": n, "loo_avg_px": n, "loo_max_px": n } }
```

`calibration_target` is the on-screen target the user looked at, sizes in screen px.
Sessions without the field, and three from 2026-12-25 marked `"dot"`, used a plain
40 px dot.

`phase` is `"calibration"` or `"recenter"` (one point, used to adjust the live gaze;
`fit` is null). Sessions from before 2026-12-28 can also be `"validation"` (held out,
never fitted; `fit` is null too).

`fps` is measured from the frames the camera delivered, not how many the app used.
`native_*` / `pixel_format` are the camera's own mode; eye `width` / `height` are the
processed 640x480 frame. Sessions without them ran the eye cam at 640x480, 100 fps.

### `data/recordings/session_<ts>/` — full-rate recordings
Every frame each camera delivered, as its original JPEG bytes. Read with
`dataset.Recording`. `*_frames.csv` has `frame, offset, size` (bytes into the
`.mjpeg`), `ts` (host monotonic seconds, same clock as `eye_frame_ts` /
`scene_frame_ts` in `labels.csv`), `ts_source`, `buffer_ts` (host arrival)
and `read_ts` (when the app took it from the driver; not in the first recordings). If
frames are missing while `read_ts - buffer_ts` is large, the app was too slow; if it
isn't, they were lost before reaching it.
`metadata.json` has the capture settings at start and stop, `clock_anchor` (the
same instant in monotonic and wall-clock time), `flip_vertical` (frames are stored
unflipped; `Recording` applies it) and, per stream, `missing_frames` (gaps in the
timestamps) and `overflowed_frames` (disk too slow). `streams` is null if the App
crashed; the frames up to about the last second are still readable.

`clicks.csv` (Linux/X11) has a row per mouse button press and release: `ts` (when the
X server got it, ms resolution, same clock as the frames), `recv_ts` (when the logger
got it), `button` (1 left, 2 middle, 3 right, 8/9 side; the wheel isn't logged),
`action`, and `x`, `y` in screen px. It covers every window, so it can include clicks
on the camera windows, e.g. to focus them before pressing `w`. `metadata.json`
`clicks` has the press count and screen size; null if clicks weren't logged.

`cursor.csv` (Linux/X11, recordings after 2026-12-27) is the cursor's path: `ts` (same
clock as `clicks.csv`), `x`, `y` in screen px. The first row is where it was at the start;
after that there's a row only when it moved, at most 250 a second, so between rows it
was still.

`keys.csv` (Linux/X11, recordings after 2026-12-29) has one column, `ts`: when a key was
pressed, in any window (same clock as `clicks.csv`). Which key is never saved. Use it to
tell typing from reading. A file with only the header means nothing was typed; no file
means it wasn't logged. `metadata.json` `keys` has the press count.

`screen.mjpeg` and `screen_frames.csv` (`w` recordings, Linux/X11, after 2027-01-01) are the
whole screen at full resolution, same pixels as `clicks.csv`. It's checked 10 times a second
(`config.SCREEN_FPS`) and saved only when something changed, as a JPEG. `frame, offset, size`
work as for the cameras. `ts` (same clock as the frames) is when the picture was taken, `grab_ms`
how long that took, so `ts` is off by at most half of it. `prev_ts` is the check before, when the
screen still showed the previous picture: the change came between `prev_ts` and `ts`. Empty for
the first picture, which comes about a second after the cameras start. Read with
`Recording.screen_at(ts)` and `read("screen", i)`.
- The mouse cursor isn't in the pictures (X draws it separately): use `cursor.csv`.
- The corner markers and the "out of view" message are, and so are the App's windows if visible.
- `metadata.json` `screen` has the number of checks, the time of the last one (the last picture
  held until then), `longest_gap_s` between checks and `error`; null if it wasn't recorded.

`flash.csv` (only if `extras/check_screen_sync.py` ran): `ts, on`, when its square flipped.

`markers.json` (`w` recordings, Linux/X11): layout of the four click-through corner
markers, `marker_centers` in screen px by ArUco id. Ids 4-7, so they can't be mixed up
with the calibration's 0-3. They're hidden while a calibration runs. Use them to map
screen positions such as clicks into the scene image.

`hints.csv` (same recordings): `ts, text`, a row each time the "out of view" message at
the top of the screen appears, changes or clears (empty text). It draws the eyes, so
leave those moments out of anything about natural gaze.

An optional `notes` string in `metadata.json`, added by hand, says what was imperfect about a
recording (e.g. the wearer looked away). Nothing reads it yet. It isn't in `gaze_labels.csv`
because relabeling overwrites that file.

Moving-target recordings (key `f`, `phase: "moving_target"`) add:
- `target.csv`: one row per draw (~100 Hz): `ts` (host monotonic, when the draw was
  sent; the screen shows it up to a refresh plus the display lag later), `x`, `y`
  (screen px), `kind` (`glide` or `hold` = resting; the first recording,
  `session_20261225_195656`, also has `jump` = appeared here, then resting) and `segment` (index into the path).
- The scene exposure may change until the dot starts, then it's held: the run's own is
  `cameras_at_stop` in `metadata.json`, not `cameras_at_start`.
- `target.json`: random seed, screen size, `marker_centers` (screen px, by ArUco id)
  and the planned path.

`target.csv` is missing if the run was stopped before the dot started moving.

`python -m scripts.extras.label_recording [session]` then adds `gaze_labels.csv`, one
row per eye frame: `scene_x`, `scene_y` (where the dot was, raw scene-cam px),
`pupil_x`, `pupil_y`, `confidence`, `kind`, `segment`, `fit_error_px`, `use` (1 =
train on it) and `reason` (why not: `no_dot`, `pupil`, `markers`, `jump`,
`off_target`). Nothing in the recording is changed or deleted. Labels take the dot
as shown the moment it was drawn, so display lag is not corrected.

### `labels.csv` — per-sample ground truth
`pupil_x` / `pupil_y` are sub-pixel, in the 640x480 eye image. Sessions up to
2026-12-25 18:59 stored them rounded to whole pixels, which adds error (one pupil px
is ~18 scene px of gaze); the saved eye images can be re-detected to recover it.

Columns (see `LABELS_CSV_HEADER` in `calibration/persistence.py`):
`image_path, fixation_id, x_screen, y_screen, pupil_x, pupil_y, confidence,
timestamp, scene_target_x, scene_target_y, eye_frame_ts, scene_frame_ts`. Appended row-by-row during capture so a
mid-session crash keeps what was already written. `fixation_id` is unique within a
session (one per capture attempt, so rejected/aborted attempts leave gaps) and
names the images (`fix<id>_sample<n>.png`). In sessions from the detailed and
multi-pose calibrations (removed 2026-12-28), a screen point can appear under
several ids: once per pose, or twice if it was recaptured. `metadata.json`'s
`superseded_fixation_ids` (those sessions only) lists the ids a recapture
replaced; drop them to reproduce the live fit. Sessions from before 2026-09-23
reused ids across poses/recapture passes (and overwrote those images), so their
`fixation_id` is unreliable there. Richer per-frame fields
(ellipse params, pye3d 3D vectors, normalized-image paths) from
`docs/data_collection.md` are added as the pipeline starts producing them.

`timestamp` is wall-clock (`time.time()`) when the sample was taken.
`eye_frame_ts` / `scene_frame_ts` are the capture times of the eye and scene
frames the sample came from, in seconds on the host monotonic clock (Linux
`CLOCK_MONOTONIC`, same as `time.monotonic()`), so they're comparable to each
other and to any other monotonic timestamp logged on the same machine.
Normally they're each camera's own PTS converted to host time through its SCR
clock samples (`cameras/uvc_clock.py`, ~0.001 ms frame-to-frame jitter, no
drift); that marks when the camera starts sending the frame, a fixed
per-camera delay after exposure (measured by
`scripts/extras/flash_sync_test.py`). If the UVC metadata isn't available they
fall back to host arrival times (~2 ms jitter). `metadata.json`
`eye_cam` / `scene_cam` record `timestamp_source` + `timestamp_clock` (the
clock fit) and `exposure_ms` (manual exposure in force, null if unknown). The
eye cam runs at one locked manual exposure per session (`config.EYE_EXPOSURE`).
All absent in sessions recorded before these fields existed.

### `rig_calibrations/<rig_id>.json` — camera-rig calibration (planned)
Written by `scripts/extras/calibrate_extrinsics.py` from a jig capture. Sessions don't
reference it yet: `rig_calibration_id` and `extrinsics` in `metadata.json` are still
null (see `TODO.md`).

```json
{ "rig_id": "<ts>", "created_at": "<iso>", "notes": null,
  "intrinsics": {
    "eye":   { "K": [[...]], "dist": [...], "image_width": 640, "image_height": 480,
               "reproj_rms": r, "source": "eye_intrinsics.json" },
    "scene": { ...same keys... } },
  "extrinsics_eye_to_scene": {
    "R": [[...]], "t": [...], "units": "mm", "method": "calibrateRobotWorldHandEye/SHAH",
    "residual_rot_deg": { "mean": x, "max": x }, "residual_trans_mm": { "mean": x, "max": x } },
  "capture": { "n_pairs": n, "pose_diversity_deg": x, "eye_board": "small",
               "scene_board": "large", "board_b_to_a": { "R": [[...]], "t": [...] } } }
```

`extrinsics_eye_to_scene` maps eye-cam coordinates to scene-cam coordinates:
`p_scene = R @ p_eye + t`, in mm. The intrinsics are copied in so the record is
self-contained; the eye intrinsics describe the app's processed eye frames (4:3 crop,
resized to 640x480), not the camera's native mode.

## Loading for analysis / training

`scripts/eyetracker/dataset.py`:
- `load_session(dir) -> (metadata, DataFrame)` — one session.
- `session_dirs(root)` — list every `session_<ts>/` under a root.

`scripts/eyetracker/gaze_dataset.py` (CNN training):
- `load_samples()`: one table of every eye image with a known gaze point, from the
  calibration sessions and the labeled moving-target recordings.
- `sitting_folds(samples)`: train/test splits that keep each sitting whole. Sessions
  under 15 min apart count as one sitting, since the headset may not have moved.
- `GazeDataset(samples)`: decoded, resized images and gaze as a fraction of the scene
  image; usable in a torch `DataLoader`.

`scripts/extras/measure_gaze_accuracy.py --session <dir>` refits the polynomial from
a session and reports LOO error in px and degrees.
