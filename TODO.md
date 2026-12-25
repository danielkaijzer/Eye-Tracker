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

1. Test and merge `timestamping` (`git pull` on the Jetson first)
2. Pin the eye cam mode (Capture architecture)
3. On the rig: undistorted-homography check, then merge `use-intrinsics-for-homography`
4. Print and paste the jig boards; run eye intrinsics + extrinsics (Accuracy)
5. Record the rig calibration in session `metadata.json`, then polish data collection

Steps 3 and 4 can share one session at the rig.

## Linux port

- [ ] Check the scene exposure hotkeys and `metadata.json` from a real session

## Click-intent data (after `timestamping` merges)

Plan and sync options: `docs/click_intent_timing.md`.

- [ ] Get a wired 1000 Hz mouse for research runs (the MX Master 3S is 125 Hz)
- [ ] Validate the click path with the flash sync test before collecting data
- [ ] Later: hybrid mode (Jetson records, Mac front end over USB-C Ethernet):
      clock sync via chrony/LSL or a GPIO pulse, `NSEvent.timestamp` for
      clicks, measured clock offset in `metadata.json`

## Capture architecture

- [ ] Stamp each frame on arrival in the grabber thread (feeds timestamping below).
      Done on `timestamping`.
- [ ] App loop still blocks on the 30 fps scene read, so the eye is processed
      at ~30 Hz, not ~100. Decouple so every eye frame is processed.
- [x] Calibration lag: the overlay reloaded its fonts every frame (~175 ms,
      now ~2 ms). Median time per captured sample 388 -> 141 ms.
- [ ] Save calibration PNGs on a background thread. Writing the scene + eye
      images blocks the loop for ~95-115 ms per sample, most of what's left.
      Aborted/rejected points delete their images, so pending writes must
      finish or be cancelled first. Lower PNG compression didn't help.
- [ ] ArUco on full 1080p is ~21 ms/frame (timed offline on saved session
      frames, 2026-12-25; earlier estimate was ~45 ms). Lower priority than the
      PNG saving. Try detecting on a downscaled frame and rescaling corners.
- [ ] Jetson power mode: currently 15W; try `sudo nvpmodel -m 2` (MAXN_SUPER)
- [ ] Main loop consumes the latest eye frame; scene frames matched by timestamp
- [ ] Pin the eye cam mode: request it in `_eye_cam_settings()` (today it's the
      driver default, so the cropped 640x480 frame's geometry can change). On the
      rig, compare the field of view at 640x480 vs 1280x800 (full sensor or a
      crop?), and consider 120 fps (640x480 MJPG measured 121 fps alongside the
      1080p scene on the shared USB 2 hub; `HIGH_FPS_MODE`).
- [ ] Then use the measured eye focal length (fx in `eye_intrinsics.json`) for
      pye3d and `metadata.json` instead of `EYE_CAM_FOV_DEG` (80°, the old Sonix
      lens)

## Timestamping + sync

- [x] Camera-clock frame timestamps for both cams: each frame's UVC PTS is
      converted to host CLOCK_MONOTONIC in userspace through its SCR samples
      (`cameras/uvc_clock.py`): ~0.001 ms period jitter, drift vs host within
      +/-5 ppm. Logged per calibration sample (`eye_frame_ts` /
      `scene_frame_ts`); source + clock fit in `metadata.json`. Check:
      `probe_uvc_timestamps`. Needs `options uvcvideo nodrop=1 hwtimestamps=0`
      in `/etc/modprobe.d/uvcvideo.conf` (set on the Jetson 2026-09-23).
      Why not the kernel's conversion (hwtimestamps=1): the eye cam's bridge
      reports a free-running SOF counter in SCR (~1003/s), which the 5.15
      driver trusts, so its stamps drifted ~2600 ppm and jumped >100 ms.
      Kernel 6.8+ has a quirk for this class of camera.
- [x] Eye - scene timestamp offset (flash test, 10 runs, corrected for the
      scene cam's rolling shutter): ~0 ms at 1 ms eye exposure (what the App
      settles at), 4.4 ms at 8 ms; runs agree within 0.6 ms. Scene rows span
      ~25 ms top to bottom, so correct for row too. Details:
      `docs/timestamping.md`. Rerun if exposure settings or cameras change.
- [x] Eye exposure locked per session: manual mode + one-shot software AE at
      startup (`EYE_EXPOSURE`, `exposure_settle.py`), recorded in metadata. The
      OV9281's own AE never reports its exposure, so it can't be logged.
- [x] Exposure dependence of the eye offset: moves ~4.3 ms from 1 to 8 ms
      exposure; the E/2 model predicts 3.5 ms. Measure in between if the App
      ever settles there.
- [ ] LED flash test seen by BOTH cams (GPIO, host-timestamped): checks whether
      averaging on and off edges is right (they disagree by 10-14 ms at 1 ms
      exposure) and pins down the scene readout time (21-27 ms)
- [ ] Absolute eye timestamp-to-light offset (display-independent): an IR LED
      driven from a Jetson GPIO pin in view of the eye cam, toggled with host
      timestamps. Matters for click-label timing / latency studies
- [ ] Click-event labels for passive recording: host input timestamps (evdev
      events can be switched to CLOCK_MONOTONIC via EVIOCSCLOCKID) + click
      x,y; pick eye frames in a window before each click
- [ ] Log calibration-dot onset times on the host clock (flip-accurate at 100 Hz)
- [ ] Reject corrupt MJPEG frames in the App. `nodrop=1` lets uvcvideo deliver
      frames it flags as corrupt: 3 in one handheld flash run (cables moving),
      0 in 2 min stationary (15,662 frames). A raw-bytes EOI check
      (`CAP_PROP_CONVERT_RGB=0` + `cv2.imdecode`) only catches truncation;
      catching mid-frame loss needs a strict decoder (libturbojpeg +
      PyTurboJPEG, `TJFLAG_STOPONWARNING`).
- [ ] Record the full eye + scene streams with timestamps (not just
      calibration samples): a recorder on the `cameras/` grabber threads that
      logs per-frame ts (the old eye-only MP4 `record.py` was removed)
- [ ] Offline tool: align eye + scene + stimulus streams from logged timestamps
- [ ] Multi-machine / other devices (EEG etc.): LSL on top of these timestamps.
      Not needed on one host.

## Accuracy: depth / parallax + headset slip

Remaining error is physical (depth parallax + headset slip), not the
calibration code: see the 2026-09-23 entry in `docs/findings.md`.

- [ ] Undistorted homography (`use-intrinsics-for-homography`): on the rig, run
      one calibration with and one without `scene_intrinsics.json` and compare
      the `ArUco check` err near the frame edges, then merge. The loader doesn't
      check the file's image size against the capture resolution yet.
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
- [ ] Eye↔scene extrinsics on the rig. Pin the eye mode first (Capture architecture):
      eye intrinsics only hold for one native mode + crop. Laser-print the
      `tiny` board for the eye side (sized for eye distance, no refocus) and
      pick a scene-side size, paste them on the jig, then run
      `calibrate_eye_intrinsics.py` and `calibrate_extrinsics.py`
- [ ] Sessions reference the rig calibration in `metadata.json`
      (`rig_calibration_id`, `extrinsics`, eye intrinsics; all null today). Do it
      after `timestamping` merges, since both change `persistence.py`
- [ ] After `timestamping` merges: move `_eye_cam_settings` /
      `_scene_cam_settings` out of `__main__.py` into a shared module (the
      calibration scripts import them from `__main__` for now), and drop
      "(planned)" from the `rig_calibrations` heading in `docs/dataset_format.md`
      (left alone here to avoid a merge conflict)
- [ ] Multi-pose coverage at steep head angles: live marker count as pose
      guidance, then more border markers so any 4 well-spread ones work
      (`TODO_multipose_coverage.md`)
- [ ] Parallax model: calibrate at 2+ depths, use the eye-to-scene offset to
      correct gaze for a given depth (needs a runtime depth source: assumed,
      scene depth, or vergence from a second eye cam)
- [ ] Slip robustness: reintroduce the glint as a pupil-CR reference, or a
      quick 1-point drift correction before each use

## Housekeeping

- [ ] Eye cam resets / drops off USB often (~25x on 2026-09-23, incl.
      `can't read configurations, error -71`), worse through passive USB
      extension cables. Try a powered hub near the headset / short or active
      cables. Capture code should also survive a reset (reopen by USB id).
