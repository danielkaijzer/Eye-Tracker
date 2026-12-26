"""OpenCV-backed CameraSource.

Capture goes through OpenCV. Exposure does NOT: OpenCV's macOS/AVFoundation
backend can't drive UVC exposure (set() no-ops, get() returns 0), so when a
`uvc_id` is given we route exposure through uvc-util instead — it works
alongside the live capture stream (UvcExposureController in cameras/uvc_util.py,
macOS demo mode). On Linux, capture uses the V4L2 backend with
MJPG (uncompressed YUYV can't carry 1080p at usable fps over USB 2), and
exposure goes through v4l2-ctl (cameras/v4l2.py).

Frames are pulled by a background thread that keeps only the newest one.
Without it, a camera faster than the App loop (eye cam ~100 fps vs a ~30 Hz
loop) fills the V4L2 buffer queue and read() hands back the OLDEST queued
frame — measured ~130-275 ms stale on the Jetson. AVFoundation drops stale
frames itself, which is why this never showed on macOS.

Each frame carries a capture timestamp (CameraSource.last_timestamp), on the
host monotonic clock. On Linux it's the camera's own PTS converted through its
SCR clock samples (cameras/uvc_clock.py) when the metadata node is usable,
else the V4L2 buffer timestamp (host arrival of the first packet). Elsewhere
it's time.monotonic() when the grabber received the frame.
last_timestamp_source says which ("uvc_pts", "v4l2_buffer", "grab_time").
"""
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional, Tuple

import cv2
import numpy as np

from scripts.eyetracker.cameras.base import CameraSource
from scripts.eyetracker.cameras.uvc_util import (
    UvcExposureController,
    find_uvc_util,
)
from scripts.eyetracker.cameras.uvc_clock import UvcTimestamper
from scripts.eyetracker.cameras.v4l2 import (
    V4l2ExposureController,
    find_v4l2_ctl,
    metadata_node_for,
    uvc_timestamp_setup_problem,
)

IS_LINUX = sys.platform.startswith("linux")
V4L2_BUFFERS = 10       # OpenCV's maximum


@dataclass
class CameraSettings:
    """Per-camera capture settings, applied at open() time."""
    request_width: Optional[int] = None
    request_height: Optional[int] = None
    request_fps: Optional[int] = None
    flip_vertical: bool = False
    # Manual exposure control (uvc-util on macOS, v4l2-ctl on Linux). uvc_id is the USB
    # "vendor:product" (e.g. "0x0bda:0xd565") used to select the camera;
    # exposure_control names the UVC control to drive as the lever; exposure is
    # its initial value (None leaves the device default). Leave uvc_id None for
    # cameras the app doesn't drive exposure on. On Linux the device is
    # addressed by its /dev/video index instead, so only exposure is used.
    uvc_id: Optional[str] = None
    exposure_control: str = "exposure-time-abs"
    exposure: Optional[int] = None


class OpenCVCamera(CameraSource):
    def __init__(self, index: int, settings: Optional[CameraSettings] = None):
        self.index = index
        self.settings = settings or CameraSettings()
        self._cap: Optional[cv2.VideoCapture] = None
        # Latest-frame handoff from the grabber thread. _seq bumps per grab
        # (successful or not) so read() never returns the same frame twice.
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: Optional[float] = None
        self._frame_ts_source: Optional[str] = None
        self._seq = 0
        self.last_timestamp_source: Optional[str] = None
        self._timestamper: Optional[UvcTimestamper] = None
        self._read_seq = 0
        # Recent frame timestamps, for the delivered frame rate.
        self._recent_ts: Deque[float] = deque(maxlen=241)
        self._pixel_format: Optional[str] = None
        # True when the grabber gets the camera's original JPEG bytes (and
        # decodes them itself), so a recorder can save them untouched.
        self.delivers_jpeg = False
        self._frame_sink: Optional[Callable[[bytes, float, str, float], None]] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        # Exposure controller (uvc-util / v4l2-ctl), set in open() when a
        # uvc_id is given and the binary + device are available.
        self._uvc = None

    def open(self) -> bool:
        if IS_LINUX:
            cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            return False
        self._cap = cap
        s = self.settings
        if IS_LINUX:
            # Frames the driver can queue while the grabber is held up. Pupil
            # detection blocks it (Python's GIL) for up to ~65 ms, and the
            # default 4 buffers only cover 33 ms at 120 fps: frames were lost.
            # Adds no delay, since the grabber always keeps the newest frame.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, V4L2_BUFFERS)
            # Must precede the size request: V4L2 negotiates size per format.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if s.request_width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.request_width)
        if s.request_height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.request_height)
        if s.request_fps is not None:
            cap.set(cv2.CAP_PROP_FPS, s.request_fps)
        if s.uvc_id is not None:
            self._init_uvc_exposure(s)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if IS_LINUX:
            self._check_mode()
            self.delivers_jpeg = (self._pixel_format == "MJPG"
                                  and bool(cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)))
            self._timestamper = self._start_timestamper()
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True,
                                        name=f"cam{self.index}-grab")
        self._thread.start()
        return True

    def _check_mode(self) -> None:
        """Warn if the driver settled on another mode than the one requested
        (V4L2 silently picks the nearest)."""
        s = self.settings
        code = int(self._cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF
        self._pixel_format = code.to_bytes(4, "little").decode("ascii", "replace")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        wrong = [f"{name} {got:g} (wanted {want})" for name, got, want in (
                     ("width", self.width, s.request_width),
                     ("height", self.height, s.request_height),
                     ("fps", fps, s.request_fps))
                 if want is not None and abs(got - want) > 0.5]
        if self._pixel_format != "MJPG":
            wrong.append(f"format {self._pixel_format} (wanted MJPG)")
        if wrong:
            print(f"[camera] WARNING: cam {self.index} is not in the requested "
                  f"mode: {', '.join(wrong)}. Sessions may not be comparable.")

    def capture_mode(self) -> dict:
        with self._cond:
            ts = list(self._recent_ts)
        span = ts[-1] - ts[0] if len(ts) > 1 else 0.0
        return {"native_width": self.width, "native_height": self.height,
                "pixel_format": self._pixel_format,
                "fps": round((len(ts) - 1) / span, 1) if span > 0 else None}

    def set_frame_sink(self, sink: Optional[Callable[[bytes, float, str, float],
                                                     None]]) -> None:
        """Pass every frame's original JPEG to sink(jpeg, ts, ts_source,
        buffer_ts), or None to stop. Called on the grabber thread: be quick.
        Only works when `delivers_jpeg`; flip_vertical is not applied."""
        self._frame_sink = sink

    def _grab_loop(self) -> None:
        # Behind by more than this, frames are queuing in the driver: hand them
        # to the recorder but don't spend time decoding them for the App.
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        late_s = 3.0 / fps if fps and fps > 0 else float("inf")
        skipped = 0
        while self._running:
            ret, frame = self._cap.read()
            ts, source, buffer_ts = None, None, None
            if not ret:
                pass
            elif IS_LINUX:
                # V4L2 buffer timestamp (ms, CLOCK_MONOTONIC) of this frame.
                # Read on this thread, right after the grab it belongs to; it's
                # also the key to this frame's metadata (camera PTS).
                buffer_ts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                ts, source = buffer_ts, "v4l2_buffer"
                if self._timestamper is not None:
                    pts = self._timestamper.lookup(ts)
                    if pts is not None:
                        ts, source = pts, "uvc_pts"
            else:
                ts, source = time.monotonic(), "grab_time"
            if ret and self.delivers_jpeg:
                sink = self._frame_sink
                if sink is not None:
                    data = frame.tobytes()
                    end = data.rfind(b"\xff\xd9")    # the driver pads after EOI
                    sink(data[:end + 2] if end >= 0 else data, ts, source, buffer_ts)
                if (skipped < V4L2_BUFFERS
                        and time.monotonic() - buffer_ts > late_s):
                    skipped += 1
                    with self._cond:
                        self._recent_ts.append(ts)
                    continue
                skipped = 0
                frame = cv2.imdecode(frame, cv2.IMREAD_COLOR)
                ret = frame is not None
            with self._cond:
                self._frame = frame if ret else None
                self._frame_ts = ts
                if ts is not None:
                    self._recent_ts.append(ts)
                self._frame_ts_source = source
                self._seq += 1
                self._cond.notify_all()
            if not ret:
                time.sleep(0.01)  # unplugged/dead cam: don't spin a core

    def read(self, timeout_s: float = 1.0) -> Optional[np.ndarray]:
        """Newest frame not yet returned; blocks until one arrives. None on
        a failed grab or if nothing arrives within timeout_s."""
        if self._cap is None:
            return None
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._read_seq,
                                       timeout=timeout_s):
                return None
            self._read_seq = self._seq
            frame = self._frame
            self.last_timestamp = self._frame_ts
            self.last_timestamp_source = self._frame_ts_source
        if frame is None:
            return None
        if self.settings.flip_vertical:
            frame = cv2.flip(frame, 0)
        return frame

    def _start_timestamper(self) -> Optional[UvcTimestamper]:
        """Camera-clock timestamps via the UVC metadata node, or None (frames
        then keep V4L2 buffer timestamps: host arrival, ~2 ms jitter)."""
        problem = uvc_timestamp_setup_problem()
        meta = metadata_node_for(self.index)
        if problem is None and meta is None:
            problem = "no UVC metadata node"
        if problem is None:
            ts = UvcTimestamper(meta)
            try:
                ts.start()
            except OSError as e:
                problem = f"{meta}: {e}"
            else:
                print(f"[timestamps] cam {self.index}: camera clock (UVC PTS/SCR via {meta})")
                return ts
        print(f"[timestamps] cam {self.index}: host arrival times only — {problem}. "
              "See cameras/v4l2.py:uvc_timestamp_setup_problem.")
        return None

    def timestamp_clock_info(self) -> Optional[str]:
        """Short description of the camera-clock fit, for diagnostics."""
        t = self._timestamper
        if t is None or not t.clock.ready:
            return None
        ppm = (t.clock.rate_hz / t.clock.nominal_hz - 1) * 1e6
        return (f"device clock {t.clock.rate_hz / 1e6:.6f} MHz ({ppm:+.0f} ppm), "
                f"envelope residual {t.clock.envelope_residual_ms:.3f} ms")

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._timestamper is not None:
            self._timestamper.stop()
            self._timestamper = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ---- exposure control (uvc-util / v4l2-ctl) -----------------------------

    def _init_uvc_exposure(self, s: CameraSettings) -> None:
        if IS_LINUX:
            controller = V4l2ExposureController(self.index, find_v4l2_ctl())
            hint = ("v4l2-ctl missing or no exposure control on "
                    f"/dev/video{self.index}. Install v4l-utils.")
        else:
            controller = UvcExposureController(s.uvc_id, find_uvc_util(),
                                               control=s.exposure_control)
            hint = (f"uvc-util missing or device {s.uvc_id} not found. Build "
                    "uvc-util and put it on PATH or set UVC_UTIL_PATH.")
        if controller.probe():
            controller.apply_initial(s.exposure)
            self._uvc = controller
        else:
            print(f"[exposure] cam {self.index}: no exposure control ({hint})")

    def nudge_exposure(self, direction: int, step_fraction: float) -> bool:
        if self._uvc is None:
            return False
        return self._uvc.nudge_exposure(direction, step_fraction)

    def exposure_status(self) -> Optional[str]:
        return self._uvc.status_str() if self._uvc is not None else None

    def exposure_value(self) -> Optional[int]:
        return self._uvc.value if self._uvc is not None else None

    def exposure_limits(self) -> Optional[Tuple[int, int]]:
        if self._uvc is None:
            return None
        lo, hi = self._uvc.value_range
        fps = self._cap.get(cv2.CAP_PROP_FPS) if self._cap is not None else 0
        if fps and fps > 0:
            hi = min(hi, int(10000 / fps) - 1)    # 100 us units per frame period
        return lo, hi

    def set_exposure(self, value: int) -> bool:
        limits = self.exposure_limits()
        if limits is None:
            return False
        return self._uvc.set_exposure(int(max(limits[0], min(limits[1], value))))
