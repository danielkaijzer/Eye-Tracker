# Findings

What we've measured, decided, or learned the hard way, so it carries across
sessions and machines. One or two lines each, newest first within a section,
with a pointer (→) to the doc or code that holds the detail.

When a finding stops being true, don't delete it: mark it **Superseded** with the
date and what replaced it. "We tried X and it didn't work" is often the most
useful part. Entries marked *unverified* haven't been confirmed on the rig.

## Gaze model and calibration

- 2026-12-28 · **The click recenter holds across the screen on a new day.** Two `w` recordings
  with clicks all over (149 scored), a day the model hadn't trained on; same rule as the App's,
  computed offline from the recordings. Median px at the next click:

  | | No recenter | `f` 25-32 min earlier | Clicks | Each recording's own best offset |
  |---|---|---|---|---|
  | All clicks | 80 | 65 | 25 | 24 |
  | Over 300 px from the center (47) | 90 | 73 | 25 | 25 |

  - 90th percentile 103 → 55. A better offset can't gain more: what's left isn't an offset.
  - Scored at clicks only, where the eyes have just settled on something.
- 2026-12-28 · **Clicks keep the CNN recentered during a `w` recording**: median error over the
  last 5 clicks, from the third on, comparing each click with the gaze 0.4-0.1 s before it.
  Replayed through the App's code; median px at the next click, so using past clicks only:

  | | No recenter | Real `o` or `f` before it | Clicks |
  |---|---|---|---|
  | 12-28 (new day), 3 recordings, 83 clicks | 61 | 35 | 17 |
  | 12-25, 3 recordings, 93 clicks | 37 | - | 37 |

  - On 12-28 every click was on a target at the screen's center, so this shows drift being
    followed at one point (elsewhere: entry above). The last recenter was seconds to 8 min old.
  - On 12-25 the clicks were all over the screen but it gained nothing: the model had trained on
    other runs of that evening, so there was little offset to remove. 90th percentile 69 → 74.
  - A single click is a bad recenter: the first ones of two 12-25 recordings were 260 and 440 px
    off, the eyes being elsewhere. Hence three clicks and a median.
  - Also ran live on the rig the same day. → `gaze/click_recenter.py`
- 2026-12-28 · **`f` recenters by itself**, on the dot's first second, while it rests at the
  center. Replayed on the 23 new-day runs of 12-27 and 12-28 through the App's code, scored
  after that second with a model that predates them: mean of run medians 120 → 59 px, where
  removing each run's own median error gives 47. Also ran
  live on the rig the same day.
  - Against the last real `o`, on the 21 runs that had one: 12-28 32 vs 59 px, 12-27 67 vs 69.
  - Using the countdown too (the dot is already at the center) was slightly worse: 60-62 px,
    and 63-65 with the countdown alone.
  → `app.py` (`_recenter_on_target`)
- 2026-12-28 · **A 3-5 point recenter wouldn't help much on a new day; a fresh one matters more.**
  Simulated on recorded sessions the model hadn't trained on. Mean of session medians, px;
  "carried" = applied to later sessions within 5 min. Stretch = offset plus a damped stretch
  per axis:

  | | None | 1 point | 3 points | 5 points | 5 + stretch |
  |---|---|---|---|---|---|
  | 12-28 (new day), same session | 57 | 32 | 28 | 28 | 29 |
  | 12-28 (new day), carried | 64 | 47 | 45 | 46 | 49 |
  | 12-27 (new day), same session | 148 | 62 | 61 | 60 | 56 |
  | 12-27 (new day), carried | 152 | 87 | 93 | 89 | 87 |
  | Held-out sittings 0-15, same session | 68 | 43 | 41 | 38 | 32 |
  | Held-out sittings 0-15, carried | 64 | 51 | 48 | 46 | 41 |

  - Stretch only pays off clearly on the held-out sittings. Undamped, it made about 4 in 10
    carried cases on 12-28 worse than no recenter.
  - Real `o` presses, 21 new-day runs: up to 1 min old, as good as recentering on the run's own
    first 1.5 s (48 vs 45 px, 8 runs); older, much worse (76 vs 52, 13 runs). Three of those
    13 share the bad `o` of 12:36:23.
  - Applying half of `o`'s offset is safer when the model is already close (12-28: 59 → 51) and
    worse when it's far off (12-27: 69 → 99).
- 2026-12-28 · **The live CNN on a new day**, before any of it was in training (model trained on
  14,894 samples; 7 moving-target runs and one `c`, 2,255 samples, one seed). Median error 1.6°
  without a recenter (90th percentile 2.8°), against 3.9° for the earlier model on its new day;
  the days differ too, so not all of that is the model.

  | Median px | No `o` | Last real `o` | Simulated, same session |
  |---|---|---|---|
  | 12:36, 12:38 | 33, 33 | 56, 55 | 26, 24 |
  | 12:39, 12:40 | 73, 62 | 103, 92 | 45, 33 |
  | 12:41, 12:42 | 95, 56 | 38, 46 | 43, 27 |
  | 12:49 | 51 | 23 | 23 |
  | `c`, 13:29 | 32 | 49 (37 min old) | 30 |
  | All, degrees | 1.6 | 1.6 | 0.9 |

  - One bad `o` can cost more than it gains. The four runs it hurt share the `o` of 12:36:23;
    with the one 30 s earlier they score 30, 24, 71 and 59.
  - That `o`'s label and pupil were right. The CNN's own error swung ~35 px vertically within
    the 2 s capture (also in the `o` before it), and was -25 px where the run 12 s later had
    about +25. Cause unknown; the eye was open wider than in the one run frame compared.
  - Predictions move 82-98 down per 100 px in the runs (median 94), 98-104 across.
- 2026-12-28 · **Decision:** removed the detailed (`d`), multi-pose (`m`) and validation
  (`v`) calibrations. The CNN with the `o` recenter works well enough that the polynomial
  is rarely used; `c` stays for now. Their old sessions still load and still train the CNN.
  The `l` key (load the last saved calibration) went too, for the same
  reason. It also undid a recenter; now press `o` again, or restart.
  `calibration.json` went with it: nothing else read it, and a session's `labels.csv` can be refit.
- 2026-12-27 · Retrained with the varied-angle runs (13,672 samples, 14 sittings, 160x120, 3
  seeds): better again. Median px on the 13 earlier sittings, each unseen in its turn: 65-70 →
  59-62, 39-40 → 36-37 after a simulated recenter (90th percentile 96-104 → 77-82). After
  a recenter 12 of 13 sittings improved, sitting 5 most (74 → 34). The folds also changed.
  - A sitting from an unseen day is still ~130 px off without a recenter, 50-55 with one (the
    new one, held out). Pressing `o` stays necessary.
  - A new headset position can be learned: on a 2026-12-27 run (20:20, eye ~36 px lower than
    in the first runs) with only 9 images in training, 208-250 → 33-36 px without a recenter.
    Other runs in that position were in training, so this isn't a test on a new day.
- 2026-12-28 · **Headline accuracy, retrained with that day's gaze data** (the README's numbers):
  160x120 CNN, 17,568 samples, all 19 sittings scored, each unseen in its turn. Mean of 3 seeds,
  degrees at the scene camera; "offset" = simulated one-point recenter.

  | | Median | Mean | 90th percentile |
  |---|---|---|---|
  | No offset | 1.4° | 1.7° | 3.2° |
  | Simulated offset | 1.1° | 1.3° | 2.3° |

  - What the new data added, on sittings 0-15 with the same folds and seeds, trained without →
    with sittings 16-18: median 1.53° → 1.45° (52 → 47-51 px), no change with the offset (1.10°).
    Mostly sitting 0 (35 px better); 10 of 16 improved. The rest of the drop from 1.6° is the
    folds: the same sittings are now grouped differently.
  - 320x240 on the same data and folds (one seed) isn't clearly better: 1.7° and 1.0°. So 160x120
    stays, and it's faster.
  - 18 of the 19 sittings share a day with training data, so this isn't new-day accuracy.
    → `extras/simulate_recenter.py` on `train_gaze_cnn`'s held-out CSV
- **Superseded in part 2026-12-28** (held-out rows: entry above) · 2026-12-28 · **Headline
  accuracy in degrees** (the README's numbers until then), 160x120 CNN, angle at
  the scene camera through its lens calibration. "Offset" = one-point recenter.

  | | Median | Mean | 90th percentile |
  |---|---|---|---|
  | Held-out sittings, no offset | 1.6° | 1.9° | 3.6° |
  | Held-out sittings, simulated offset | 1.1° | 1.3° | 2.5° |
  | New day, no offset | 3.9° | 4.5° | 8.1° |
  | New day, last real `o` before each run | 1.8° | 2.4° | 5.0° |

  - Held out: 14,894 samples, 16 sittings, mean of 3 seeds, 13,939 scored. 15 of the 16
    sittings share a day with training data, so this isn't new-day accuracy.
    → `extras/simulate_recenter.py` on `train_gaze_cnn`'s held-out CSV
  - New day: the 16 usable runs of 2026-12-27, scored with the model that was live that
    evening before any of it was in training (10,684 samples, one seed). Level runs 0.8-1.7°
    with the offset, steep or shifted ones 2-4.5°.
  - To do better than this split: hold out whole days (TODO).
- 2026-12-28 · **Decision:** don't rotate training images at random. With ±4° (160x120, 3 seeds
  each, same 14,894 samples and folds, 16 sittings) a 2° turn of the eye image moves the gaze
  15-17 px instead of 61-76, but sittings not trained on get worse; median px, before → after
  a simulated recenter:

  | | No rotation | ±4° |
  |---|---|---|
  | All 16 sittings | 53-55 → 37-38 | 56-60 → 43 |
  | Sittings 0-12 | 55-58 → 34-36 | 58-64 → 40-42 |

  - Counting sittings equally, rotation costs 5 px after a recenter (95% interval 2 to 9);
    worse in 12 of 16. The turn of the picture seems to carry something useful.
  - A turned camera is mostly a constant offset, which `o` removes, so nothing is lost.
  - Sittings 13-15 are the same evening in different folds, so their scores flatter.
  - The code is in git history (`train-rotation`, `--rotate`).
- 2026-12-27 · The eye camera's mount is slightly loose, and the eye image moves within a
  session: 0-49 px and up to ~3° of rotation between that day's runs, at the same gaze
  point. Two level runs 3 hours apart matched within 2 px; a standing run a minute after
  the second was 40 px and ~2° off. Loose mount and slipping headset look the same here.
  - The rotation is estimated by aligning eye images, so it includes the headset rolling on
    the face and skin moving. The mount's own share is unmeasured, and probably under 2°.
  - Nudging real eye images by hand: a 10 px shift moves the CNN's gaze 14-20 px, 20 px
    20-29, 40 px 34-43. A 2° rotation moves it 67-72 px and 5° ~160, almost all of it a
    constant offset, which a recenter removes. Training varies the shift, not the rotation.
  - Recordings made with the mount moved stay valid: the labels come from the scene camera.
- 2026-12-27 · `f` with the automatic exposure: both runs settled at the 20 ms cap. Sitting,
  77% usable; standing at 32° with the screen dimmed a little, 93% (earlier that evening
  steep runs gave 0-15%). Markers placed in 79 of 80 checked frames, none washed out. The
  live model: 47 and 59 px, 44 and 39 with the `o` recenter.
- 2026-12-27 · The retrained CNN live, 3 runs later the same evening: 35-42 px median without
  a recenter, against 88-262 for the previous model on the same frames. Training included
  that evening's earlier runs, so this isn't a test on a new day.
- 2026-12-27 · In the 3 runs that evening with 0-21% usable frames, the top markers were often
  cut off by the edge of the scene image; at steep angles the bottom ones were also faint.
  Waiting for all four markers held one start back 102 s; the labeling's own check would
  have started it after 41 s. → `app.py` (`_send_target_status`)
- 2026-12-27 · Live 160x120 CNN on a new day, 10 moving-target runs at varied head angles:
  104 px median without a recenter, 56 with the last `o` recenter.
  - Weakest where the screen was tilted 22-27° vertically relative to the scene cam (4 runs):
    186-205 px, ~180 too high; 74-105 in the other 6 (-2 to 6°). Training sessions so far
    reached 17°. The eye camera had also moved by then, which explains it better (next).
  - From the 20:18 run on, the eye sat 20-40 px lower in the eye image than in the first 6
    runs, at the same gaze point: pupil and surrounding skin moved together. A head tilt
    alone moves both cameras with the head and wouldn't do that. The error stayed at
    187-220 px while the angle dropped from 28° to 19°. Shift and angle began together, so
    this doesn't rule out some effect of the angle.
  - Vertical angle doesn't explain the 2026-12-26 evening offset: those runs were at -1 to 7°.
- 2026-12-27 · Markers seen at a steep angle are often in view but nearly black (monitor and
  markers at full brightness, 10 ms exposure). A lower detection threshold, contour corner
  refinement and, if needed, contrast enhancement find most of them: one run went from 71 to
  1,956 usable frames. On frames dimmed to 7-25%, it placed the screen in 92-100%, within
  0.4-1.2 px (median; max 8) of the full-brightness answer. ~130 ms per hard frame, so
  live it only runs a few times a second, before `f` starts. → `scene/marker_search.py`
- 2026-12-27 · For markers seen at a steep angle, a longer scene exposure beats more gain.
  Standing, head still, 16 frames per setting; share of frames where the screen could be
  placed, and markers (of 4) the normal detector found:

  | Screen tilt | 10 ms, gain 64 (default) | 10 ms, gain 128 (max) | 20 ms, gain 64 |
  |---|---|---|---|
  | 29° | 100%, 2.0 | 100%, 3.1 | 100%, 4.0 |
  | 32° | 88%, 2.0 | 100%, 2.7 | 100%, 3.0 |
  | 40° | 0%, 1.0 | 63%, 1.3 | 100%, 2.0 |

  Seen straight on, 20 ms doesn't glare (brightest marker ~225 of 255); gain 128 nearly
  clips. Not tested with the head moving: 33 ms lost markers to blur (2026-12-25).
- 2026-12-27 · Three screen markers are enough to label a moving-target run. With one of four
  hidden, the corners of the others place the screen within 1 px (99th percentile 5, max 6)
  of the four-marker answer. Skip frames where a corner misses the fit by over 3 px: the
  detector sometimes puts one ~15 px off, which costs 20-40 px. Two varied-angle runs went
  from 0-4% usable to 84-91%. Two markers aren't enough (34 px at the 90th percentile).
  → `scene/marker_search.py` (`marker_centers`)
- 2026-12-27 · **Decision:** train on 160x120 eye images again. Retrained with 11 new
  moving-target runs (10,684 samples, 13 sittings), 3 seeds each, median px on unseen
  sittings, before → after a simulated recenter:

  | | Original 12 sittings, old data | Same 12, with the new runs | The new sitting |
  |---|---|---|---|
  | 160x120 | 58-64 → 44-49 | 45-52 → 36-39 | 103-120 → 43-46 |
  | 320x240 | 54-59 → 41-42 | 51-54 → 35-36 | 120-151 → 46-48 |

  - The new runs helped both sizes: counting the 12 sittings equally, 4-5 px after a
    recenter. (The folds also changed, so other training sittings differ a little.)
  - After a recenter the sizes tie. Without one 160 did better on the new sitting, and it's
    ~3x faster (5 vs 14 ms on the Jetson).
- 2026-12-27 · A new sitting can be far off without a recenter. The live 320x240 model was
  143 px off (~130 px too high) on the 2026-12-26 evening runs, 49 px with the `o` recenter
  done before them: press `o` every session.
  - The offset stayed at 105-149 px through all 11 re-seats, so re-seating within one session
    adds less variety than recording on another day.
  - Not viewing distance (59-92 cm, no relation). Cause unknown. The cameras are bolted
    down; a different fit is enough, since 130 px is only ~7 px in the eye image.
  - Runs with the head tilted 17° and 14°: 47 and 71 px after the recenter; the closest run
    (59 cm): 86. One run each.
  - 0 missing frames in 11 runs with the 320x240 model live.
- 2026-12-26 · Smaller random shifts in training don't fix the CNN's squeeze toward the
  middle, so the shift stays at 0.06 of the image width. 320x240, 3 seeds each, 12 sittings;
  px are medians on unseen sittings:

  | Shift across, down | Error | After simulated recenter | Gaze moves 100 px: CNN across, down |
  |---|---|---|---|
  | 0.06, 0.06 (now) | 54-59 | 41-42 | 95, 84 |
  | 0.04, 0.04 | 50-55 | 39-41 | 95, 84 |
  | 0.04, 0.02 | 50-55 | 40-45 | 95, 82 |
  | 0.02, 0.02 | 50-57 | 39-43 | 94, 82 |

  - 0.04, 0.04 may be slightly better, but not clearly: counting sittings equally, -1 px
    after a recenter (95% range -3 to +1). Compare again once there are new sittings.
  - 0.02 down hurts a weak sitting: sitting 5 went from 68 to 96-97 px after a recenter.
  - About half of the vertical squeeze is there on images the model trained on (91 down, vs
    84 on unseen ones), so it's partly how it's trained, not only new headset placements.
    It's stronger on calibrations (~82) than on moving-target runs (~90).
  → `train_gaze_cnn --shift`, `extras/simulate_recenter.py`
- 2026-12-26 · More sittings help the CNN; more images per sitting don't. Trained on 1, 2,
  4, 8 sittings: 134, 116, 81, 64 px on unseen ones (each sitting counted equally, 3
  random picks). From 4 to 8 all 12 test sittings improved. But 900 images spread over
  all the other sittings (~80 each) do as well as 5,600 (63 vs 62 px). With session
  offsets removed the gain is small (45, 43, 44, 38): new sittings mostly teach it
  headset placement. So re-seat often rather than record longer.
  → `extras/learning_curve.py`
- **Superseded 2026-12-27** (more data, new sitting: 160x120 again) · 2026-12-26 ·
  **Decision:** train on 320x240 eye images, not 160x120. A small gain, median
  px on unseen sittings (3 seeds each): 54-59 vs 58-64, and 41-42 vs 44-49 after a
  simulated one-point recenter. It comes mostly from moving-target runs (42 vs 47);
  counting each sitting equally they're about level (60-64 vs 60-66).
  - It needs a 5th layer. With 4 layers 320x240 lost (63-70 px) and was worse even on
    images it trained on (35-47 px, vs 25-26 with 5 layers): each of the last features saw
    62 px of the 640 px image, less than a whole pupil (~90 px).
  - Detail isn't the main limit: within a calibration fixation, predictions scatter only
    ~8 px at either size.
  - Predictions are squeezed toward the middle at both sizes: moving gaze 100 px moves them
    ~94 px across and ~83 px down. Correcting offset and stretch per session leaves ~30 px.
    Not caused by the random shifts in training (next entry up).
  - One fixed stretch for all sessions doesn't fix the squeeze: with factors from the other
    folds, error after a simulated recenter stayed at 41-42 px. It differs per session.
- 2026-12-26 · First live run of the CNN (one new sitting, not in its training data): it
  beat a polynomial calibrated under a minute earlier. On a 30 s moving-dot run, median
  px: CNN 55, CNN after a one-point recenter 35, polynomial 96. The recentered CNN was
  closer on 95% of frames (86% without the recenter).
  - The polynomial lost to headset slip: pupil and surrounding skin both moved ~5 px in
    the eye image after the calibration, shifting its gaze ~95 px up. With that constant
    offset removed it gets 12 px, vs 30 for the CNN: the CNN wins on robustness, not
    precision.
  - The recenter point was ~27 px off, a gain too small to notice by eye.
  - 0 missing frames with the CNN running (4,640 eye, 1,155 scene).
- 2026-12-25 · One pupil px is ~18 scene px of gaze, so rounding the pupil center to
  whole pixels (which the app did until now) cost real accuracy. Re-detecting 16
  saved quick calibrations: LOO 21.8 px rounded, 18.3 px sub-pixel (better in 12).
  Older `labels.csv` files hold rounded values. → `pupil/base.py`
- 2026-12-25 · **Decision:** calibrate with a bullseye, not the plain 40 px dot
  (~23-27 scene px wide, so gaze near its edge mislabels a point by up to ~12 px).
  LOO was 18.8 px avg (5 runs) vs 21.0 px (3 dot runs, all last, user tired):
  inconclusive (p = 0.5), kept as the more exact aim point. → `config.py`
- 2026-12-25 · A one-point recenter nearly replaces a full recalibration offline.
  Using one quick calibration on the next run (11 pairs, headset re-seated and head
  moved in between), error went from 126 px to 22 px; a fresh 9-point fit scores
  19.5 px LOO. Shift the pupil input, not the gaze output (33 px). Over larger
  changes (September vs December) it only gets to ~41 px. Live, once: 102 px → 29 px
  after two recenters. Live again: 96 → 24 → 17 px, as good as a fresh fit, so
  recenter twice. Untested after taking the headset off and on, where the old fit
  can be >1000 px off: do a full calibration then.
  → `gaze/polynomial.py` (`recenter`)
- 2026-12-25 · Quick-calibration LOO swings a lot on the same rig and day
  (13.9-26.7 px over 12 runs), so one run per setting can't show an improvement.
- 2026-12-25 · Lens-corrected homography on 4 saved sessions: labels move 1.3-1.6
  px on average (2.8 max) and LOO by -0.6 to +1.0 px. Fit to the marker corners is
  mixed, so real frames don't yet confirm it's more accurate. → `TODO.md` (Accuracy)
- 2026-12-25 · Calibration lag was Tk reloading its fonts on every redraw (~175
  ms), not ArUco (~21 ms/frame). Keep a widget holding each font.
  → `display/tk_overlay.py`
- 2026-09-24 · Scene cam horizontal FOV is ~54° (fx 1894.7 px at 1920 wide), so
  multi-pose calibration is capped by when a corner marker leaves the frame, not
  by the lens. Labeling and `f` have needed only 3 of the 4 since 2026-12-27; the
  calibrations still need all 4. → `scene/marker_search.py`
- 2026-09-23 · Calibration labels, fit and live prediction check out (quick
  9-point LOO ~14–28 px). Remaining error is physical: gaze is only exact at the
  calibration depth (eye↔scene parallax), and the pupil-only mapping is very
  slip-sensitive (a ~40 px pupil shift between runs moved gaze ~900 px).
  → `TODO.md` (Accuracy)
- 2026-09-24 · Scene-cam lens distortion reaches ~12 px at the frame edges (0 at
  center). In a synthetic screen seen through the real lens model, the old
  raw-pixel homography misses calibration targets by 1.7 px mean / 2.8 px max; the
  distortion-aware solve is exact. (Rig comparison: see 2026-12-25.)
  → `tests/test_aruco_homography_undistort.py`
- 2026-06-29 · A half-finished hat-matrix LOO refactor once returned all-zero LOO
  errors, silently breaking recapture targeting and accuracy reports.
  → `tests/test_polynomial_loo.py`
- 2026-06-06 · **Decision:** the roadmap is polynomial → CNN (eye image in, gaze
  point out), with no 3D-model step. First, data collection whose sessions stay
  usable across rig changes.
- Before 2026-06 · Polynomial ceiling: a narrow central grid gave 0.39° avg /
  0.94° max LOO; a wider grid made the fit worse everywhere (~1.56° avg). Don't
  tune the polynomial (degree, grid size, point count). The error
  grows away from the calibrated area. → `extras/measure_gaze_accuracy.py`
- 2026-12-27 · Benchmark: Pupil Labs Neon, 1.8° uncalibrated and 1.3° with an offset
  correction (medians across subjects, 60°×35° field, published by Pupil Labs). The offset
  correction is comparable to our one-point recenter, but our numbers are one person on a
  21.5" monitor, so they aren't like for like.
  → https://pupil-labs.com/blog/eye-tracker-accuracy, https://zenodo.org/records/18504792
- **Superseded 2026-12-27** (published figures, above) · Benchmark: Pupil Labs Neon,
  ~0.5–1° (model-based, multi-glint, slip correction).

## Cameras

- 2026-12-29 · Recordings also log when a key is pressed, never which key, so typing can be
  told from reading. Injected keys on a nested X server: 40 of 40 logged, within 1 ms. A held
  key gives one row, not repeats. → `keys.csv`, `clicks.py`
- 2026-12-29 · The click and cursor logs work with a real 1000 Hz mouse (wired Logitech G502
  HERO) while both cameras record: a cursor row every 4 ms (median) in fast circles, and no
  missing frames in three recordings (49 s to 8.9 min). Filmed with the eye cam at 8 ms
  exposure, the fingertip is 90% of the way down at the logged press (median 0.1 ms before it,
  SD ~1 ms, 34 clicks), so the delay is steady. Its constant part isn't known: frame stamps
  come after exposure and readout. → `clicks.py`
- 2026-12-25 · Mouse clicks are logged through X11 (XInput2 raw events), not evdev: no
  permissions needed, and it can't see the keyboard (**Superseded** 2026-12-29: it now gets
  key events too, and keeps only their times). X event times are on the frame
  timestamps' monotonic clock: injected events were stamped within 1 ms (typical;
  worst 4.6 of 120). That excludes the mouse's own polling (~8 ms at 125 Hz).
  → `clicks.py`
- 2026-12-27 · The cursor's path is logged too, capped at 250 Hz so a 1000 Hz mouse can't
  slow the frame threads. With 1000 simulated moves/s for 3 s: 244 rows/s, times typically
  0.5 ms off (worst 16). Tried with the cameras on 2026-12-29 (above). → `cursor.csv`, `clicks.py`
- 2026-12-25 · Baseline for the CNN: a quadratic from pupil position, tested on sittings
  it never saw, is off by 181 px median (~5.5°); always guessing the average gaze gives
  354 px. 7,167 samples, 11 sittings, 5 folds. With its own calibration the same
  polynomial gets ~13-23 px. → `gaze_dataset.py`
- 2026-12-25 · Full CNN run (160x120 images, 40 epochs, RTX 2070 Super, ~2 min): 62 px
  median (~1.9°) on sittings it never saw, vs 181 for the polynomial, and better in all
  5 folds. Repeats with 3 seeds: 55-63; 90th percentile 159-190. By source:
  moving-target 44-48 px, calibrations 71-78. Weakest are sittings 0 and 5 (110-159 px),
  where predictions sit 44-121 px to one side on average; a one-point recenter removes
  part of that (next entry). One person. → `extras/train_gaze_cnn.py`
- 2026-12-25 · A one-point recenter helps the CNN on unseen sittings: worth adding to the
  `o` key. Simulated on held-out predictions: the median error at one point near the
  middle is subtracted from the rest of the session (32 sessions, ranges over 3 training
  seeds). Median 55-63 → 44-48 px, 90th percentile 157-193 → 120-137; 24-29 of the 32
  sessions improve. Sitting 0: 128-164 → 95-110; sitting 5: 113-129 → 66-72, so a large
  part of their error isn't a constant offset.
  - Close to the limit: removing each session's own median error gives 40-41 px.
  - The point must be near the middle: points in the outer half give no gain on average
    (75-88 → 82-90).
  - It can hurt slightly where the CNN was already good: one session of sitting 2 got
    ~10 px worse with every seed, one of sitting 8 ~6 px. Sitting 1's 90th percentile
    rose (61-75 → 83-128).
  - Recenter every session. An earlier session's offset helped within 5 min (57-69 →
    47 px, mostly sitting 4); after that it depended on the training seed.
  - The polynomial gains more (176 → 104 px) but stays about twice as far off.
  → `extras/simulate_recenter.py`
- 2026-12-25 · A first small CNN already beats that without calibrating. Three quick
  tries (80x60 images, 6-7 epochs), median px on unseen sittings, CNN vs polynomial:
  52 vs 109 and 93 vs 153 (moving-target only), 55 vs 271 (calibrations). Not all from
  the dots' fixed places: on the moving-target sittings, predicted and true gaze
  correlate 0.95-0.99. One person, two days. → `extras/train_gaze_cnn.py`
- 2026-12-25 · Gaze labels from a moving-target run match the dot seen in the scene
  video: median 1.1 px off at rest, 5.7 px gliding (the seen dot trails by ~32 ms:
  display lag plus scene exposure and readout, so not all of it is label error).
  78% of the frames were usable; 12% lost around blinks. Markers were lost only in
  the last ~10 s, with one at the top edge of the scene image: aim the scene cam so
  the screen sits mid-frame. → `extras/label_recording.py`
- 2026-12-25 · **Decision:** moving-target runs last 30 s; repeat them, re-seating the
  headset in between. Following the dot takes real focus. In a 2 min run, a quadratic
  pupil → scene fit from 30 s did about as well on later data as one from 60 s (27 vs
  26 px), but a fit from one run was 97-194 px off on runs with the headset seated
  differently: that variety is what the CNN needs.
- 2026-12-25 · The 2D pupil detector's default size limit (100 px) silently rejected
  pupils opened wide in a dim room (97-110 px): sampled detection 1% and 50% in two
  runs, 84% and 99% with the limit at 150; smaller pupils unchanged. Clear pupil but
  no detection → check this first. → `PUPIL_MAX_DIAMETER_PX`
- 2026-12-25 · **Decision:** the moving target only glides, no jumps. One 2 min run,
  pupil → scene fit tested on held-out segments: error during glides 18 px, at rest
  15-17 px (33 px = 1°). After a jump the eye took ~320 ms to land within 1.5° and
  ~500 ms to settle. Glide lag was only ~0-20 ms (the eye predicts smooth motion;
  includes any eye/scene offset), but average speeds over 480 px/s gave 24 px.
- 2026-12-25 · A moving dot drawn from the App loop would step at ~30 Hz, so it runs
  in its own process: 100 Hz (p99 14.7 ms between draws) alongside a recording, with
  0 missing camera frames. → `moving_target.py`
- 2026-12-25 · Recording the cameras' original JPEG bytes costs almost no CPU and
  loses nothing: 20 s through the App at full rate, 0 missing frames (120.7 / 30.0
  fps), App loop still 30 Hz. 83 s of real use, headset on: 1 of 9,974 eye frames
  missing (never arrived; cause unknown), 0 of 2,481 scene frames. ~27 GB/h there
  (eye 17 kB, scene 179 kB per frame; scene size varies a lot with the view). PNGs
  of saved calibration frames are ~15x bigger than JPEG. → `recording.py`
- 2026-12-25 · **Decision:** keep the original camera JPEGs, no lossy compression
  (~10 TB of drives available). Lossless `xz` saves only ~14% on eye and ~5% on
  scene frames, not worth the extra step.
- 2026-12-25 · Eye cam pinned to 640x480 MJPG at 120 fps (sampling rate over
  resolution, for the CNN). Measured 120.6 fps with no gaps next to the 1080p scene
  cam. Framing matches the old 100 fps default within 0.5 px, so older sessions stay
  comparable. 1280x800 only adds width: its center 4:3 crop is the 640x480 view.
  → `config.py` (`EYE_CAM_FPS`)
- 2026-12-25 · The scene cam's rolling shutter takes ~25 ms top to bottom, and the
  eye - scene timestamp offset depends on eye exposure (~0 ms at 1 ms, 4.4 ms at
  8 ms). Correct for both when pairing by light. → `docs/timestamping.md`
- 2026-12-25 · The one-shot eye exposure isn't constant: 0.9-1.0 ms in three
  sessions, 3.7 ms in a fourth at the same image brightness. Cause unknown
  (headset fit, LED aim or ambient IR). It's recorded per session.
- 2026-09-24 · The app center-crops eye frames to 4:3 and resizes them to 640x480
  before pupil detection, so pupil coordinates and saved eye images are 640x480 in
  any mode. (The native mode is pinned since 2026-12-25.)
  `EYE_CAM_FOV_DEG` (80°) is the old Sonix lens; it feeds pye3d's focal length and
  `metadata.json`. → `config.py`, `TODO.md`
- 2026-09-24 · Eye cam illumination: one hand-soldered IR LED above the lens
  (off-axis): dark pupil, single glint, no retroreflection. → `3d-files/MEASUREMENTS.md`
- 2026-09-23 · OV9281 manual exposure works over UVC on Linux (0.5–9.9 ms
  verified). In auto mode it doesn't report the exposure it picked.
  → `docs/timestamping.md`
- 2026-07-15 · OV9281 caps at 120 fps in every mode (MJPG 320x240 to 1280x800 at
  100/120 fps; YUYV only 10 fps; no 30 fps mode). Faster needs other hardware.
- 2026-07-15 · Trap (macOS): `ffmpeg -f avfoundation` "negotiates" 120 fps but
  delivers ~83. Always measure delivered fps.
- 2026-07-15 · The OV9281 reuses the Sonix bridge's USB id `0x0c45:0x6366`; tell
  them apart by serial (UC762). Camera indexes shift between enumerations, so
  select cameras by USB id, not index.
- 2026-06-28 · The scene cam (Realtek OV5640) is manual-exposure only;
  `exposure-time-abs` is the real brightness lever and `gain` only scales output.
  → `docs/uvc_exposure_cheatsheet.md`
- **Superseded 2026-06-28** · "Scene exposure-time is cosmetic." It was tested in
  auto mode, where UVC ignores exposure writes.
- **Superseded 2026-09** · "The eye cam's exposure can't be controlled." True only
  of the retired Sonix GC0308, whose auto-exposure ran internally.
- 2026-06-08 · uvc-util reports success even when a camera ignores or clamps a
  write, so every set is read back. On macOS, OpenCV can't set exposure at all.
  → `cameras/uvc_util.py`
- 2026-12-25 · Eye frames were lost when pupil detection held Python's GIL: it stalled
  the capture thread for up to 109 ms, and the default 4 driver buffers cover only
  33 ms at 120 fps. Detection now runs in its own process and the queue is 10 buffers
  (~83 ms): longest stall ~20 ms, 0 gaps in 6 short App recordings (12 gaps in
  6 before). → `pupil/process.py`
  A live 85 s recording still lost 6 of 10,266 in one 0.7 s burst, cause unproven
  (likely a busy CPU). The grabber now skips decoding when it's behind: under heavy
  artificial load the longest stall fell from 65-71 ms to 33-39 ms. Next live recording
  (133 s, 16,083 eye frames): 0 lost, longest stall 68 ms.
- 2026-12-25 · Motion blur (33 ms scene exposure) loses corner markers that are in view,
  and small ones sooner. Chance a marker is still found in the next frame, 72 vs 48 px:
  99% vs 91% at 2-5 scene px/frame of motion, 77% vs 38% at 5-10 (one session each).
  Shrinking saved frames shrinks the blur too, so it can't be used to pick a size.
  So: markers back to 72 px, scene exposure 33 → 10 ms (`config.SCENE_EXPOSURE`). Live,
  one 113 s session: found in the next frame 100% at 5-10 px/frame and 98% at 10-20
  (72 px at 33 ms: 77%, and 1 of 7). A calibration at 10 ms fits as well as before
  (14 px; 13-23 px at 33 ms).
- 2026-12-25 · GNOME's Activities overview hides the corner markers (it hides all
  override-redirect windows), so clicks made in it can't be placed in the scene.
- 2026-12-25 · **Superseded 2026-12-25** (blur, above): Corner markers are 48 px: frames from a real 72 px browsing session, shrunk
  to match, kept 98.6% of the markers found (60 px 99.4%, 36 px 97.5%), so size barely
  matters next to the screen leaving the scene view. → `config.CORNER_MARKER_PX`
- 2026-12-25 · Corner markers can be small: scene frames shrunk to mimic a 72 px marker
  still had all four in 99.3% (120 px: 100%, 48 px: 98%). Offline estimate, with a
  dark screen behind them. In real use all four were found in 58% of frames and two or
  more in 86%, partly because the top of the screen left the scene view. Tk wraps
  a toplevel in a second window once shown; clear the input region of both or it still
  catches clicks. → `corner_markers.py`

## Timing and sync

- 2027-01-01 · **Decision:** the screen is recorded by checking it 10 times a second and saving a
  JPEG only when it changed, not as video: every picture keeps its own host-clock time, a still
  screen costs almost nothing, and it needs no video encoder. Not tried on the Jetson yet. On a
  virtual 1920x1080 X server on a cloud PC: 4-7% of a core, 1.6 ms to read the screen, ~0.6 MB for a page full
  of text, 8 GB/h with nearly half the time spent scrolling (so up to ~20 GB/h). Flips of a test square came out
  within -1 to 10 ms of when they were drawn. → `screen_recorder.py`, `extras/check_screen_sync.py`
- **Superseded 2026-12-25** (offset depends on eye exposure and scene row; see
  Cameras) · Eye−scene timestamp offset (flash test): 4.8 ms, ±0.3 ms run to run,
  ~±2 ms systematic.
  → `docs/timestamping.md`
- 2026-09-23 · The 5.15 kernel's UVC hardware timestamps are broken for the eye cam
  (its bridge reports a free-running counter; stamps drifted ~2600 ppm and jumped
  >100 ms), so PTS/SCR are converted in userspace. → `docs/timestamping.md`
- 2026-09 · Without a grabber thread, V4L2 hands back the oldest queued frame: eye
  frames were 130–275 ms stale on the Jetson. → `cameras/opencv_source.py`
- 2026-09-24 · **Decision:** no streaming the rig's video to another machine for
  calibration or display for now. Calibration-dot onsets would then happen on a
  different machine's clock, bringing back the cross-machine sync problem.
  (`linux_cam_stream.py` removed; it's in git history.)
- 2026-09 · **Decision:** research capture runs on Linux. On macOS, raw UVC
  timestamps need root and exclusive device access, which rules out OpenCV
  capture. macOS stays a live-demo mode. → `README.md` (Platforms)

## Calibration jig and rig geometry

- 2026-09-24 · Synthetic check of the hand-eye extrinsics solve: exact recovery on
  clean data; 0.29° / 2.3 mm error with 0.2° / 0.5 mm per-pose noise over 20 pairs.
  → `tests/test_extrinsics_solve.py`
- 2026-09-24 · Eye-side board: at eye distance (~45–50 mm) 5 mm squares give
  45–113 ChArUco corners per frame in a synthetic render, vs ~6 for 15 mm squares.
  Refocusing the M12 lens changes the intrinsics by a few percent, so calibrate at
  eye focus. The print dictionary has only 1000 marker IDs, so board sizes are
  capped. → `scripts/extras/charuco_boards.py`, `tests/test_charuco_boards.py`
- 2026-09-24 · *Unverified:* many inkjet inks are nearly invisible in IR, so
  laser-print boards the eye cam must see.
- 2026-09-24 · **Decision:** the 3D-printed jig was abandoned for three stainless
  steel sheets at ~90° with pasted ChArUco boards. The hand-eye solve only needs
  the jig rigid, not measured. → `3d-files/README.md`, `calibrate_extrinsics.py`
- 2026-05 · Tape-measured camera offsets: ~50 mm lateral, 13 mm depth, 50 mm
  vertical (~72 mm baseline), on the old mounts. Re-measure before relying on them.

## Data


- 2026-09-24 · The pre-migration calibration history (27 Sonix-era sessions, 352
  pupil/target pairs, no images) is kept only on the Mac at `data/legacy/`, not in
  git.
- 2026-06-06 · Persistence moved off `.npz` to JSON + CSV (`calibration.json`,
  per-session `metadata.json` + `labels.csv`). → `docs/dataset_format.md`
  Superseded in part 2026-12-28: `calibration.json` is gone.

## Scope

- 2026-09-24 · **Decision:** no frontend until the tracking fundamentals work. The
  paused Next.js dashboard and its tools were removed (they're in git history).
