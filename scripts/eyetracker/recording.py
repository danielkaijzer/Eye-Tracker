"""Full-rate recorder: every frame both cameras deliver, with its timestamp.

The cameras already send JPEGs, so their original bytes are appended to one
file per camera, with no re-encoding (no quality loss, almost no CPU). The
cameras' grabber threads hand frames over (OpenCVCamera.set_frame_sink); a
writer thread per camera does the disk work, so a slow App loop or disk doesn't
cost frames. Code that holds Python's GIL for long still would: keep it out of
this process (pupil/process.py). Read back with dataset.Recording. On-disk format:
docs/dataset_format.md.
"""
import csv
import datetime
import json
import os
import queue
import shutil
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from scripts.eyetracker.calibration.paths import recordings_root
from scripts.eyetracker.calibration.persistence import scene_intrinsics_snapshot
from scripts.eyetracker.clicks import ClickLogger, count_presses, start_click_log

FRAMES_CSV_HEADER = ["frame", "offset", "size", "ts", "ts_source", "buffer_ts", "read_ts"]

_QUEUE_FRAMES = 1200            # ~10 s of eye frames to ride out a disk stall
_FLUSH_S = 1.0                  # a crash loses at most about this much
_CLICK_REPORT_S = 30.0          # click count in the terminal, at most this often
_MIN_FREE_BYTES = 2 * 1024**3   # stop before the disk is full


class StreamWriter:
    """Appends one camera's JPEGs to <name>.mjpeg and <name>_frames.csv."""

    def __init__(self, session_dir: str, name: str, fps: Optional[float]):
        self.dir = session_dir
        self._period = 1.0 / fps if fps else None
        self._queue: queue.Queue = queue.Queue(maxsize=_QUEUE_FRAMES)
        self.frames = 0
        self.bytes = 0
        self.overflowed = 0     # frames lost here: the disk couldn't keep up
        self.missing = 0        # frames that never arrived, from timestamp gaps
        self.first_ts: Optional[float] = None
        self.last_ts: Optional[float] = None
        self.error: Optional[str] = None
        self._data = open(os.path.join(session_dir, f"{name}.mjpeg"), "wb")
        self._index = open(os.path.join(session_dir, f"{name}_frames.csv"),
                           "w", newline="")
        self._csv = csv.writer(self._index)
        self._csv.writerow(FRAMES_CSV_HEADER)
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"rec-{name}")
        self._thread.start()

    def put(self, jpeg: bytes, ts: float, source: str, buffer_ts: float) -> None:
        """Called on the camera's grabber thread; never blocks it."""
        read_ts = time.monotonic()
        if self.last_ts is None:
            self.first_ts = ts
        elif self._period and ts - self.last_ts > 1.5 * self._period:
            self.missing += round((ts - self.last_ts) / self._period) - 1
        self.last_ts = ts
        try:
            self._queue.put_nowait((jpeg, ts, source, buffer_ts, read_ts))
        except queue.Full:
            self.overflowed += 1

    def close(self) -> None:
        """Write out what's queued, then close. Detach the camera first."""
        self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            item = self._queue.get()
            if item is None:
                break
            if self.error is not None:
                continue        # keep draining so close() can't block
            try:
                self._write(*item)
                if time.monotonic() - last_flush > _FLUSH_S:
                    self._flush()
                    last_flush = time.monotonic()
            except OSError as e:
                self.error = str(e)
        for f in (self._data, self._index):
            try:
                f.close()
            except OSError as e:
                self.error = self.error or str(e)

    def _write(self, jpeg: bytes, ts: float, source: str, buffer_ts: float,
               read_ts: float) -> None:
        self._data.write(jpeg)
        self._csv.writerow([self.frames, self.bytes, len(jpeg), f"{ts:.6f}",
                            source, f"{buffer_ts:.6f}", f"{read_ts:.6f}"])
        self.frames += 1
        self.bytes += len(jpeg)

    def _flush(self) -> None:
        # Data before index, so indexed frames are (nearly) always on disk.
        self._data.flush()
        self._index.flush()
        if shutil.disk_usage(self.dir).free < _MIN_FREE_BYTES:
            raise OSError("disk almost full")

    def summary(self) -> dict:
        span = (self.last_ts - self.first_ts) if self.frames > 1 else 0.0
        return {"frames": self.frames, "bytes": self.bytes,
                "duration_s": round(span, 3), "missing_frames": self.missing,
                "overflowed_frames": self.overflowed, "error": self.error}


class StreamRecorder:
    """Records the given cameras ({"eye": cam, "scene": cam}) to a session dir.
    `camera_info` returns their capture settings; it's saved at start and stop,
    since the scene exposure can change in between. `extras`: plugins that record
    something else alongside (extra_recorders.py)."""

    def __init__(self, cameras: Dict[str, object], camera_info: Callable[[], dict],
                 root: Optional[str] = None, extras: Sequence = ()):
        self._cameras = cameras
        self._camera_info = camera_info
        self._root = root
        self._writers: Dict[str, StreamWriter] = {}
        self._meta: dict = {}
        self._clicks: Optional[ClickLogger] = None
        self._plugins = extras
        self._extras: Dict[str, object] = {}        # running, by name
        self.click_count: Optional[int] = None  # set by stop(); None = not logged
        self.earlier_clicks = 0     # in the day's earlier 'w' recordings
        self._reported = 0
        self._report_due = 0.0
        self.session_dir: Optional[str] = None
        self.phase: Optional[str] = None

    def new_clicks(self) -> List[Tuple[float, int, int]]:
        """Left presses since the last call: (ts, x, y), screen px."""
        out = []
        while self._clicks is not None and self._clicks.recent:
            out.append(self._clicks.recent.popleft())
        return out

    @property
    def is_recording(self) -> bool:
        return bool(self._writers)

    @property
    def error(self) -> Optional[str]:
        return next((w.error for w in self._writers.values() if w.error), None)

    def start(self, phase: str = "recording") -> str:
        """Start recording and return the session dir. Raises OSError if it
        can't (disk problem, or a camera that doesn't deliver JPEGs)."""
        for name, cam in self._cameras.items():
            if not cam.delivers_jpeg:
                raise OSError(f"{name} cam doesn't deliver raw JPEG frames")
        root = self._root or recordings_root()
        os.makedirs(root, exist_ok=True)
        if shutil.disk_usage(root).free < _MIN_FREE_BYTES:
            raise OSError("disk almost full")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if phase == "recording":
            self.earlier_clicks = count_presses(root, stamp[:8])
        name = f"session_{stamp}"
        self.session_dir = os.path.join(root, name)
        os.makedirs(self.session_dir)
        self.phase = phase
        info = self._camera_info()
        self._meta = {
            "session_id": name,
            "created_at": datetime.datetime.now().astimezone().isoformat(),
            "phase": phase,
            # The same instant on both clocks: frame ts are monotonic.
            "clock_anchor": {"monotonic_s": time.monotonic(), "unix_s": time.time()},
            "cameras_at_start": info,
            "cameras_at_stop": None,
            "flip_vertical": {n: c.settings.flip_vertical
                              for n, c in self._cameras.items()},
            "intrinsics": {"eye": None, "scene": scene_intrinsics_snapshot()},
            "streams": None,
            "clicks": None,
            "keys": None,
            "extras": {},
        }
        self._save_meta()
        self._writers = {n: StreamWriter(self.session_dir, n,
                                         info.get(n, {}).get("fps"))
                         for n in self._cameras}
        for n, cam in self._cameras.items():
            cam.set_frame_sink(self._writers[n].put)
        self._clicks = start_click_log(self.session_dir)
        self._start_extras()
        self._reported = 0
        self._report_due = time.monotonic() + _CLICK_REPORT_S
        return self.session_dir

    def stop(self) -> dict:
        """Stop, finish writing, and return the per-stream summary."""
        for cam in self._cameras.values():
            cam.set_frame_sink(None)
        for w in self._writers.values():
            w.close()
        streams = {n: w.summary() for n, w in self._writers.items()}
        self._writers = {}
        if self._clicks is not None:
            self.click_count = self._clicks.close()
            self._meta["clicks"] = {"presses": self.click_count,
                                    "screen_size": self._clicks.screen_size}
            self._meta["keys"] = {"presses": self._clicks.key_presses}
            self._clicks = None
        self._stop_extras()
        self._meta.update(cameras_at_stop=self._camera_info(), streams=streams)
        try:
            self._save_meta()
        except OSError as e:
            print(f"[record] could not save metadata.json: {e}")
        return streams

    def status(self) -> str:
        """Short on-screen label: elapsed time, size, and lost frames."""
        w = self._writers.values()
        t = max((x.last_ts - x.first_ts for x in w if x.last_ts), default=0.0)
        lost = sum(x.missing + x.overflowed for x in w)
        return (f"REC {int(t) // 60}:{int(t) % 60:02d}  "
                f"{sum(x.bytes for x in w) / 1e9:.2f} GB"
                + (f"  LOST {lost}" if lost else "")
                + "".join(f"  {s}" for s in (x.status() for x in self._extras.values()) if s))

    # An extra recorder that fails must not cost the cameras' recording.
    def _start_extras(self) -> None:
        for plugin in self._plugins:
            try:
                extra = plugin.start(self.session_dir, self.phase)
            except Exception as e:
                print(f"[record] {plugin.NAME} NOT recorded: {e}")
                continue
            if extra is not None:
                self._extras[plugin.NAME] = extra

    def _stop_extras(self) -> None:
        for name, extra in self._extras.items():
            try:
                summary = extra.stop()
            except Exception as e:
                summary = {"message": f"could not stop cleanly: {e}"}
            self._meta["extras"][name] = summary
            if summary.get("message"):
                print(f"[record] {name}: {summary['message']}")
        self._extras = {}

    def click_report(self) -> Optional[str]:
        """Clicks in this 'w' recording and today, when it's time to print them:
        on a timer and not per click, so nothing on screen reacts to a click."""
        now = time.monotonic()
        if self._clicks is None or self.phase != "recording" or now < self._report_due:
            return None
        self._report_due = now + _CLICK_REPORT_S
        if self._clicks.presses == self._reported:
            return None
        self._reported = n = self._clicks.presses
        return f"{n} mouse clicks, {self.earlier_clicks + n} today"

    def _save_meta(self) -> None:
        with open(os.path.join(self.session_dir, "metadata.json"), "w") as f:
            json.dump(self._meta, f, indent=2)
