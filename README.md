# Eye Tracker

A low-cost, high-precision, low-latency eye tracker prototype. A head-mounted rig pairs an IR eye camera with a forward-facing scene camera. A small neural network (CNN) looks at the eye image and predicts where you're looking in the scene image, with no calibration beyond an optional one-point correction.

## Results so far

Angular error of the CNN on unseen sessions:

| | Median | Mean |
| --- | --- | --- |
| With a one-point correction | **1.1°** | 1.3° |
| No correction at all | **1.4°** | 1.7° |

One person, at varied head angles and distances. [Details](docs/findings.md)

## Platforms

- **Linux (Jetson Orin) is the research rig.** Data collection, time-synced capture and anything that depends on precise timing runs here, and it's the platform the code is developed and tested against.
- **macOS is a live-demo mode.** Plug the headset into a Mac for a quick calibration and live gaze, with no Jetson or external monitor needed. Research features may be missing or degraded there, and CI doesn't cover it, so run a quick calibration before any demo.

## Install

**Linux** (research rig; tested on Jetson Orin, JetPack 6 / Ubuntu 22.04, Python 3.10):

```
sudo apt install libeigen3-dev libopencv-dev cmake python3-dev python3-venv v4l-utils
git clone https://github.com/pupil-labs/pupil-detectors.git ../pupil-detectors
conda create -n et python=3.10 && conda activate et   # or a plain venv
pip install -r requirements.txt                 # builds pupil-detectors + pye3d from source
pip uninstall -y opencv-python                  # pupil-detectors pulls it in; it shadows opencv-contrib-python
pip install --force-reinstall --no-deps opencv-contrib-python==4.13.0.92
```

Your user must be in the `video` group to open `/dev/video*`. Cameras are opened through V4L2 with MJPG. Both cameras are found by their USB ids (`EYE_UVC_ID` and `SCENE_UVC_ID` in `config.py`) because each UVC camera shows up as two `/dev/video` nodes. Exposure hotkeys go through `v4l2-ctl`. When launching over SSH, target the attached monitor with `DISPLAY=:0`. The calibration monitor runs at 100 Hz; on the Jetson that mode is persisted in `~/.config/monitors.xml`.

**macOS** (demo mode):

```
brew install eigen opencv                       # system deps for pupil-detectors
git clone https://github.com/pupil-labs/pupil-detectors.git ../pupil-detectors
pip install -r requirements.txt                 # installs the local pupil-detectors clone
```

Optional: scene-cam exposure hotkeys need the `uvc-util` binary (build steps in `requirements.txt`; terminal usage in `docs/uvc_exposure_cheatsheet.md`). Without it the app runs with the camera's default exposure.

**Gaze CNN:** it needs PyTorch and a trained model at `data/gaze_cnn.pt`; neither comes with the steps above. On the Jetson: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. To train a model, see [`docs/training.md`](docs/training.md). Without them the app still runs, with only the 9-point calibration.

**Both:** if the pupil-detectors build fails with `FindCython ... cython;--version failed`, CMake cached a temp build-env path from an earlier failed attempt. Delete `../pupil-detectors/_skbuild` and retry. If it still fails, install the build deps (`pip install setuptools_scm scikit-build cmake ninja cython`) and use `pip install --no-build-isolation ../pupil-detectors`.

`requirements.txt` references `../pupil-detectors` as a local path relative to the repo root; adjust the clone location or edit the path if your layout differs. `pye3d` ships from PyPI (built from source on aarch64).

**Hardware** — head-mounted rig with an IR eye camera and a forward-facing scene camera (USB UVC). Calibration draws four ArUco markers (`DICT_4X4_50`, IDs 0/1/2/3) directly onto the calibration screen.

## Running

```
DISPLAY=:0 python -m scripts.eyetracker         # Linux, in the `et` env (DISPLAY only needed over SSH)
python -m scripts.eyetracker                    # macOS demo
```

On Linux the app finds both cameras itself and starts right away. If one is missing or several match, it says why and asks which one is the eye camera. Add `--pick-camera` to choose the eye camera yourself, or to replay a recorded eye video. macOS always asks.

### In-app controls (eye tracker window)

| Key | Action |
| --- | --- |
| `c` | Optional 9-point calibration. During calibration: capture the current point |
| `o` | One-point recenter: after the headset shifts, look at one dot (`c` to capture) to correct the CNN and the current calibration, if there is one. Redo it every session. Not saved |
| `w` | Start / stop a full-rate recording: every frame from both cameras, every mouse click, and when keys are pressed (never which key), with timestamps, to `data/recordings/`. On Linux it also records the whole screen: anything visible is saved, including text you type, so close what you don't want in it (`SCREEN_FPS = 0` in `config.py` turns it off). Shows small click-through markers in the screen corners, and from the third click on, your clicks keep the CNN recentered (Linux). The terminal shows the click count for this recording and for today, every 30 s and at the end |
| `f` | Follow a moving dot for ~30 s while recording (press space to start, once the pupil and any 3 markers are seen; look at the dot from the start, since its first second at the center recenters like `o`; `p` shows the cameras while it waits, `Esc` stops) |
| `r` | Reset the pye3d 3D pupil model (give it ~30 s to reconverge) |
| `s` / `Esc` | During calibration: skip the current point / abort its capture and retry |
| `p`, `-` / `=` | During calibration: camera preview, marker brightness |
| `[` / `]`, `{` / `}` | Scene exposure darker / brighter, fine / coarse |
| `e`, `,` / `.` | Eye exposure: settle again, darker / brighter (not during calibration) |
| `space` | Pause |
| `q` | Quit |

## Repo layout

```
scripts/eyetracker/         # Main Python package — `python -m scripts.eyetracker`
    __main__.py             # Composition root: wires concrete classes into App
    app.py                  # Main loop, frame routing, key dispatch
    config.py               # All tunables (camera, calibration grid, smoother, ArUco)
    cameras/                # Camera sources, discovery, exposure, camera-clock timestamps
    pupil/                  # Pupil Labs detector + confidence/jump gates
    scene/                  # ArUco detection, screen→scene homography, marker exposure
    gaze/                   # Gaze CNN, polynomial mapper, recentering (one point, clicks), 1€ smoother
    calibration/            # State machine, sample collector, persistence
    recording.py            # Full-rate recorder (both cameras' original JPEGs + timestamps)
    gaze_dataset.py         # Training data for the gaze CNN
    corner_markers.py       # Click-through screen markers during recordings (X11)
    clicks.py               # Mouse-click and key-time log for recordings (X11)
    screen_recorder.py      # Screen pictures during recordings, when something changes (own process, X11)
    moving_target.py        # Dot to follow during a recording (own process, ~100 Hz)
    dataset.py              # Read calibration sessions and full-rate recordings
    display/                # Tk calibration overlay, cv2 windows, camera picker
    scene_intrinsics.json   # Scene camera lens calibration

scripts/extras/             # Standalone utilities
    calibrate_scene_intrinsics.py   # ChArUco intrinsics for the scene camera
    calibrate_eye_intrinsics.py     # ChArUco intrinsics for the eye camera (app frame geometry)
    calibrate_extrinsics.py         # Eye↔scene transform from the calibration jig (hand-eye solve)
    generate_charuco_board.py       # Screen board PNG for the above; printable jig boards (PDF)
    charuco_boards.py               # Board specs shared by the generator and calibration scripts
    label_recording.py              # Gaze labels + unusable-frame flags for moving-target recordings
    train_gaze_cnn.py               # Train the gaze CNN and test it on unseen sittings
    learning_curve.py               # Would more sittings still improve the CNN?
    simulate_recenter.py            # What a one-point recenter gains on unseen sittings
    measure_gaze_accuracy.py        # Polynomial accuracy binned by eccentricity
    probe_uvc_timestamps.py         # Check the quality of the cameras' frame timestamps (Linux)
    check_screen_sync.py            # Is the screen recording in sync, and do the cameras keep up?
    flash_sync_test.py              # Each camera's timestamp offset against real light

docs/                       # Implementation notes, findings, citations
    findings.md                     # What we've measured, decided, or learned (dated)
    polynomial_gaze_mapping.md      # How the pupil→scene fit works end-to-end
    training.md                     # Packing the data and training the gaze CNN
    uvc_exposure_cheatsheet.md      # macOS uvc-util camera controls from the terminal
    data_collection.md              # Wish list of fields to capture
    dataset_format.md               # On-disk format for sessions + calibration artifacts
    timestamping.md                 # Camera-clock frame timestamps (Linux) + eye/scene offset
    citations/                      # references.bib + references.tex

tests/                      # `python -m pytest tests` (no cameras needed)
data/                       # Calibration sessions, recordings, trained CNN (gitignored)
3d-files/                   # OpenSCAD camera mounts (see its README)
requirements.txt            # Python deps
TODO.md                     # Open work
```

## Code style

- **Python** — [PEP 8](https://peps.python.org/pep-0008/). Enforced by `flake8` in CI (`.github/workflows/linter.yml`): blocking on `E9`/`F63`/`F7`/`F82` (syntax errors, undefined names), with line length 127 and McCabe complexity 10 as non-blocking warnings. Public-facing modules, classes, and functions carry docstrings.

## Design & architecture

- **External references** — catalogued in [`docs/citations/references.bib`](docs/citations/references.bib)

## Maintainer 

Daniel Kaijzer

## Prior contributors

Cody Lam, Ethan Shim, Harwin He, Roselio Ortega
