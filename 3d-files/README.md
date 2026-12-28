# 3D-printed camera mounts

Parametric OpenSCAD designs for the eye and scene camera mounts. Open a `.scad`
file, set `show = ...` near the top, then press F5 to preview or F6 to render and
export an STL. Hardware dimensions are in [MEASUREMENTS.md](MEASUREMENTS.md).

## Current designs (printed and in use)

| Camera | File | Notes |
|---|---|---|
| Eye (UC-844 Rev.B, IR) | [`eye_cam/uc844_mount_v9_DK.scad`](eye_cam/uc844_mount_v9_DK.scad) | Frame + two arms; clamps to the rod with the stock white clips. Needs `clip_ref.stl` in the same folder. |
| Scene (HUAQUE HQ-L103) | [`scene_cam/scene_cam_top_mount_v2.scad`](scene_cam/scene_cam_top_mount_v2.scad) | Backing plate + parametric `rod_clip()`, so no STL import is needed. |

When a new version replaces one of these, move the old file into `archive/`.

## Glasses: known limits

What to remember about the current glasses until they're replaced:

- **The eye camera can twist.** Its clamp is as tight as it gets, but the glasses' bottom
  rod is rounded (~3 x 5 mm, [MEASUREMENTS.md](MEASUREMENTS.md)), so a touch can still turn
  the camera slightly. The scene camera is stable.
- **The headset slips.** It isn't strapped tight, so it slides when looking down for a while.
- Together, the eye image moved up to ~49 px and ~3° between runs on one day
  (`docs/findings.md`). In the eye image the two look alike.
- **When recording:** don't touch the eye camera during a run. Press `o` after touching it,
  after looking down for long, or when the gaze dot is off.
- **Before changing the glasses or a mount:** run the jig calibration on the old setup. It
  can't be measured afterwards. Repeat it a few times, nudging the camera in between, to see
  how much the camera-to-camera angle varies.
- **Cheap fixes to try:** a thin rubber or heat-shrink sleeve on the rod under the clamp, a
  line drawn across clamp and rod to show when it has turned, and a sports strap.
- **Proper fix:** 3D-printed glasses with a flat, keyed rod that the clamp can't turn on.

## Calibration jig

The eye↔scene extrinsics jig isn't 3D printed. It's three stainless steel sheets held at
roughly 90° with L brackets, with printed ChArUco boards pasted on
(`scripts/extras/generate_charuco_board.py --board print`) so the eye cam and the scene cam
each see a board on a different sheet. The angles don't need to be exact: the extrinsics
solver only needs the jig to be rigid (`scripts/extras/calibrate_extrinsics.py`; its
docstring has the capture workflow). An earlier 3D-printed design was never built; it's in
git history.

## Archive

`archive/` keeps earlier iterations for reference. They aren't maintained.

- `archive/eye_cam/`: `uc844_mount_v1`–`v8`, `glasses_rod_adapter.scad` (the peg
  adapter that v3's integrated clamp replaced), the v6 design notes, and the original Fusion STEP bottom mount.
  v7 and v8 import `../../eye_cam/clip_ref.stl`.
- `archive/scene_cam/`: `scene_cam_top_mount_v1.scad` and the original Fusion
  STEP top mounts (`top_mount_step/`, v1–v3.3).

## Design notes

- 60° seems to be the right angle for the internal eye cam.
- The backs of the mounts should be perforated for airflow. Consider a way to
  add thermal paste to help cool the PCBs.
