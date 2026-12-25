# TODO

Running backlog. Check items off as they land. Put the branch/PR next to an
item while it's in flight. Detailed per-feature plans get their own
`TODO_<topic>.md` (e.g. `TODO_calibration_ux.md`).

Rig: Jetson Orin (JetPack 6, Ubuntu 22.04) + Philips 221V8LB @ 1920x1080 100 Hz.
Eye cam: Arducam OV9281 (`0x0c45:0x6366`). Scene cam: `0x0bda:0xd565`.

## Linux port (`linux-jetson-support`)

- [x] V4L2 + MJPG capture (YUYV caps 1080p at 5 fps)
- [x] Scene-cam exposure via `v4l2-ctl`; pin frame rate (`exposure_dynamic_framerate=0`)
- [x] Pick scene cam / default eye cam by USB id (two `/dev/video` nodes per camera)
- [x] Monitor model + physical mm in session `metadata.json`
- [x] Monitor at 100 Hz, persisted in `~/.config/monitors.xml`
- [x] Headset-on quick calibration on the Jetson
- [ ] Check the scene exposure hotkeys and `metadata.json` from a real session
- [ ] Open PR

## Capture architecture

- [x] One grabber thread per camera keeping only the newest frame (eye frame
      age 275 ms -> 13 ms on the Jetson). ArUco only runs during calibration.
- [ ] Stamp each frame on arrival in the grabber thread (feeds timestamping below)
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
- [ ] Eye cam at 120 fps (640x480 MJPG). Measured 121 fps alongside 1080p scene
      on the shared USB 2 hub, so bandwidth is fine. Update `HIGH_FPS_MODE` /
      `EYE_CAM_RESOLUTION` accordingly.
      Note: the OV9281 has no 30 fps mode (MJPG is 100/120 only; YUYV 10 fps),
      so it already runs at 100 by default, on the Mac too.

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

Finding (2026-09-23): calibration labels, fit and live predict path all check
out (quick 9-pt LOO ~14-28 px). Remaining error is physical. Gaze is only exact
at the calibration depth (scene cam sits a few cm from the eye), and the
pupil-only mapping is very slip-sensitive: a ~40 px pupil shift between two
runs moved gaze by ~900 px.

- [ ] Scene-cam intrinsics (`scripts/extras/calibrate_scene_intrinsics.py`);
      also unlocks degree-based accuracy in `measure_gaze_accuracy.py`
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
