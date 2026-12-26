"""CameraSource interface — frame providers for the App loop."""
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np


class CameraSource(ABC):
    """Frame provider. After open() succeeds, .width/.height reflect the
    camera's actual frame size (which may differ from any requested size)."""

    width: int = 0
    height: int = 0
    # Capture time of the frame most recently returned by read(), in seconds
    # on the host monotonic clock (== time.monotonic() on Linux), or None.
    # last_timestamp_source says what it is: "uvc_pts" = the camera's own
    # frame timestamp converted to host time (cameras/uvc_clock.py),
    # "v4l2_buffer" = host arrival of the frame's first USB packet,
    # "grab_time" = when the app received the frame.
    last_timestamp: Optional[float] = None
    last_timestamp_source: Optional[str] = None

    @abstractmethod
    def open(self) -> bool:
        """Probe the source and apply any per-source settings.
        Return True on success."""

    @abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """Return the next BGR frame, or None if the source is exhausted/failed."""

    @abstractmethod
    def release(self) -> None:
        """Release any underlying resources. Safe to call when not open."""

    # ---- runtime exposure control (optional) --------------------------------
    # Live-controllable cameras override these; sources that can't (e.g. a
    # recorded-video source) keep the no-op defaults so the App can call them
    # unconditionally without knowing the concrete type.

    def nudge_exposure(self, direction: int, step_fraction: float) -> bool:
        """Step the manual exposure by a fraction of its range (direction +1/-1).
        Fractional so it feels consistent regardless of the underlying control's
        scale. Return True if applied."""
        return False

    def timestamp_clock_info(self) -> Optional[str]:
        """Short description of the camera-clock fit behind last_timestamp
        (rate, residual), or None if the source has none."""
        return None

    def capture_mode(self) -> dict:
        """Native capture mode for session metadata: native_width/height,
        pixel_format, and fps (measured from recent frames, or None)."""
        return {}

    # Full-rate recording (recording.py): sources that can hand over original
    # JPEG frames set delivers_jpeg and implement set_frame_sink.
    delivers_jpeg: bool = False

    def set_frame_sink(self, sink) -> None:
        pass

    # Direct exposure access, in UVC exposure_time_absolute units (100 us).
    def exposure_value(self) -> Optional[int]:
        """Current manual exposure, or None if not controllable/unknown."""
        return None

    def exposure_limits(self) -> Optional[Tuple[int, int]]:
        """(min, max) usable exposure; max is capped at the frame period,
        since longer exposures can't fit (the frame rate is pinned)."""
        return None

    def set_exposure(self, value: int) -> bool:
        """Set manual exposure (clamped to exposure_limits). True if applied."""
        return False

    def exposure_status(self) -> Optional[str]:
        """Short human label for the on-screen readout (e.g. "exp 400"), or None
        if the source has no exposure control."""
        return None
