# TODO

Running backlog of open work. Put the branch/PR next to an item while it's in
flight; check it off when the work is done on its branch, and delete it once
that merges (git history keeps it). Move any finding worth keeping (a
measurement, a gotcha) into the relevant doc first. Detailed per-feature plans
get their own `TODO_<topic>.md` (e.g. `TODO_multipose_coverage.md`).

Rig: Jetson Orin (JetPack 6, Ubuntu 22.04) + Philips 221V8LB @ 1920x1080 100 Hz.
Eye cam: Arducam OV9281 (`0x0c45:0x6366`). Scene cam: `0x0bda:0xd565`.
What we've learned so far: `docs/findings.md`.

## Next up

In order; details in the items below. Update this list at every milestone.

1. Collect 30 s moving-target runs on many different days: 2-4 per session, re-seating the
   headset before each one, `o` first
2. Score the live CNN on each new session before retraining (CNN gaze model)
3. Redo the flash test (now 120 fps eye, 10 ms scene exposure)
4. Print and paste the jig boards; run eye intrinsics + extrinsics (Accuracy)
5. Record the rig calibration in session `metadata.json`, then polish data collection

## Linux port

- [ ] Check the scene exposure hotkeys and `metadata.json` from a real session

## CNN gaze model

Goal: eye image in, gaze point out, replacing the polynomial. Data so far:
13,672 samples from 14 sittings (4,470 calibration, 9,202 moving-target), one person.

- [ ] Collect 30 s moving-target recordings (`f`), re-seating the headset often. Variety
      (gaze positions, headset placement, lighting) matters more than frame count:
      neighboring frames at 120 fps are nearly identical.
- [ ] Try a higher scene cam gain: markers seen at a steep angle are nearly black at 10 ms
      exposure, with the monitor and markers already at full brightness. Compare markers
      found and corner fit at a few gains, straight on (glare) and at steep angles. Gain may
      only scale the image, as on the eye cam (findings); then try 15-20 ms, minding blur.
- [ ] In-app hint when fewer than three markers are in view during `f`: one run on
      2026-12-27 was 2% usable, and nothing said so
- [ ] Retrain as recordings are added (`docs/training.md`). To beat, at 160x120 on sittings
      0-12: 59-62 px median, 36-37 after a simulated recenter (findings). Pack again first:
      the 2026-12-27 session gained ~2,700 usable frames since the last pack.
- [ ] On another day, record level and steep runs mixed, first without touching the headset,
      then re-seated, and score them before retraining: separates head angle from headset
      shift, which changed together on 2026-12-27 (findings)
- [ ] Some sittings are 100+ px off without a recenter (0, 5 and 12). Find out why, or whether
      more days of data fix it.
- [ ] Predictions are squeezed toward the middle, mostly vertically; not from the training
      shifts (findings). Still ~88 down per 100 px after the last retrain: try a 3-5 point
      recenter that corrects stretch as well as offset, or less dropout

## Mouse clicks

Timing and sync options: `docs/click_timing.md`.

- [ ] Get a wired 1000 Hz mouse for research runs (the MX Master 3S is 125 Hz)
- [ ] Validate the click path before collecting data. The flash sync test only covers the
      cameras; click times were only checked with simulated clicks, not a physical mouse
- [ ] Record with `w` while moving the mouse fast: check `cursor.csv` and that no eye
      frames go missing
- [ ] Later: hybrid mode (Jetson records, Mac front end over USB-C Ethernet):
      clock sync via chrony/LSL or a GPIO pulse, `NSEvent.timestamp` for
      clicks, measured clock offset in `metadata.json`

## Capture architecture

- [ ] App loop still blocks on the 30 fps scene read, so the eye is processed
      at ~30 Hz, not ~100. Decouple so every eye frame is processed.
- [ ] Save the cameras' original JPEGs for calibration samples instead of PNGs:
      ~15x smaller with nothing lost (the PNGs are decoded camera JPEGs), and it
      should remove most of the ~95-115 ms per sample the PNG writes block the loop.
      Needs `read()` to expose the frame's JPEG bytes, and `.jpg` in `image_path`.
- [ ] ArUco on full 1080p is ~21 ms/frame (timed offline on saved session
      frames, 2026-12-25; earlier estimate was ~45 ms). Lower priority than
      replacing the PNGs. Try detecting on a downscaled frame and rescaling corners.
- [ ] Jetson power mode: currently 15W; try `sudo nvpmodel -m 2` (MAXN_SUPER)
- [ ] Main loop consumes the latest eye frame; scene frames matched by timestamp
- [ ] Use the measured eye focal length (fx in `eye_intrinsics.json`) for
      pye3d and `metadata.json` instead of `EYE_CAM_FOV_DEG` (80°, the old Sonix
      lens)

## Timestamping + sync

- [ ] Flash test at 120 fps and 10 ms scene exposure, at ~1, 3-4 and 8 ms eye exposure. The eye - scene offset
      was measured at 100 fps and at 1 and 8 ms only; the App settles anywhere from
      0.9 to 3.7 ms, and the new mode may shift the offset (`docs/timestamping.md`).
- [ ] LED flash test seen by BOTH cams (GPIO, host-timestamped): checks whether
      averaging on and off edges is right (they disagree by 10-14 ms at 1 ms
      exposure) and pins down the scene readout time (21-27 ms)
- [ ] Absolute eye timestamp-to-light offset (display-independent): an IR LED
      driven from a Jetson GPIO pin in view of the eye cam, toggled with host
      timestamps. Matters for click-label timing / latency studies
- [ ] The Activities overview hides the corner markers, so the message says it "can't find
      the screen" while the screen is in full view. Skip the message then.
- [ ] Place the screen from 2 or 3 corner markers when the others are out of view (each
      gives 4 corners): all 4 were seen in 58% of a real session, 2+ in 86%.
- [ ] Log calibration-dot onset times on the host clock (flip-accurate at 100 Hz)
- [ ] Reject corrupt MJPEG frames in the App. `nodrop=1` lets uvcvideo deliver
      frames it flags as corrupt: 3 in one handheld flash run (cables moving),
      0 in 2 min stationary (15,662 frames). A raw-bytes EOI check
      (`CAP_PROP_CONVERT_RGB=0` + `cv2.imdecode`) only catches truncation;
      catching mid-frame loss needs a strict decoder (libturbojpeg +
      PyTurboJPEG, `TJFLAG_STOPONWARNING`).
- [ ] Gaze labels drop too much when the eyelids are half closed or lashes cover the
      pupil (58% usable in one run): the detector fails or fits a lash, though the
      dot's position is still right, so a CNN could train on those frames. Reject
      tiny false pupils, and tell "looking away" from "pupil misdetected".
- [ ] Storage: ~27 GB/h, kept as original JPEGs. Pick an external drive for finished
      recordings (plus a second copy); `data/recordings` can be a symlink.
- [ ] Offline tool: align eye + scene + stimulus streams from logged timestamps
- [ ] Multi-machine / other devices (EEG etc.): LSL on top of these timestamps.
      Not needed on one host.

## Accuracy: depth / parallax + headset slip

Remaining error is physical (depth parallax + headset slip), not the
calibration code: see the 2026-09-23 entry in `docs/findings.md`.

- [ ] Check the scene lens correction against a ChArUco board that fills the
      scene image; the ArUco markers alone were inconclusive. Also make the
      intrinsics loader check the file's image size against the capture size.
- [ ] Per-sample ArUco data in the session dataset (store raw, derive later):
      - `aruco.csv` per session, keyed by `image_path`: one row per detected
        marker, `marker_id` + 4 corners x (x, y) in scene px. Separate file so
        `labels.csv` stays narrow and partial detections (2-3 markers) fit.
        Screen-side marker positions are static and already in `metadata.json`.
      - `labels.csv`: add `homography_reproj_px` (per-sample quality flag) and
        `screen_distance_mm` (null until scene intrinsics exist)
      - Depth = solvePnP on the stored corners (marker ~29.8 mm, from
        `SCREEN_PHYSICAL_MM` / pixel pitch) -> screen distance + pose. Raw
        corners let it be backfilled for every session once intrinsics exist.
      - Per sample, not per fixation, so head motion during capture shows up
      - Update `docs/dataset_format.md` + a test
- [ ] Eye↔scene extrinsics on the rig (eye intrinsics only hold for the pinned
      native mode + crop). Laser-print the
      `tiny` board for the eye side (sized for eye distance, no refocus) and
      pick a scene-side size, paste them on the jig, then run
      `calibrate_eye_intrinsics.py` and `calibrate_extrinsics.py`
- [ ] Sessions reference the rig calibration in `metadata.json`
      (`rig_calibration_id`, `extrinsics`, eye intrinsics; all null today)
- [ ] Move `_eye_cam_settings` /
      `_scene_cam_settings` out of `__main__.py` into a shared module (the
      calibration scripts import them from `__main__` for now), and drop
      "(planned)" from the `rig_calibrations` heading in `docs/dataset_format.md`
- [ ] Multi-pose coverage at steep head angles: live marker count as pose
      guidance, then more border markers so any 4 well-spread ones work
      (`TODO_multipose_coverage.md`)
- [ ] Parallax model: calibrate at 2+ depths, use the eye-to-scene offset to
      correct gaze for a given depth (needs a runtime depth source: assumed,
      scene depth, or vergence from a second eye cam)
- [ ] Slip robustness: reintroduce the glint as a pupil-CR reference

## Housekeeping

- [ ] Idea, low priority: dim each marker automatically when it glares in the scene image.
      They are already at full brightness, so it can't help faint ones. The moving dot runs
      in its own process and would need the levels sent to it.
- [ ] Eye cam resets / drops off USB often (~25x on 2026-09-23, incl.
      `can't read configurations, error -71`), worse through passive USB
      extension cables. Try a powered hub near the headset / short or active
      cables. Capture code should also survive a reset (reopen by USB id).
