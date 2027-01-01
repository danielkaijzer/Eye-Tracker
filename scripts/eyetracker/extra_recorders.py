"""Extra recorders that run alongside the cameras during a recording.

Any folder in the repo root can add one with a `recorder_plugin.py`, without changing
the App. It defines:

    NAME = "my_sensor"                  # its key in metadata.json's "extras"
    def start(session_dir, phase):      # returns a running recorder, or None for no
                                        # recording of this phase ("recording", "moving_target")

The recorder has `status()`, a short on-screen warning or "", and `stop()`, which returns
a summary for metadata.json. If the summary has a "message", the App prints it. Timestamps
should come from time.monotonic(), the cameras' clock. start() and status() run in the App's
loop, so keep them fast, and put heavy work in another process.
"""
import glob
import importlib
import os
from typing import List

from scripts.eyetracker.calibration.paths import _REPO_ROOT


def load_extra_recorders(root: str = _REPO_ROOT) -> List:
    """The plugin modules found. One that can't be loaded is skipped with a message."""
    plugins = []
    for path in sorted(glob.glob(os.path.join(root, "*", "recorder_plugin.py"))):
        folder = os.path.basename(os.path.dirname(path))
        try:
            plugins.append(importlib.import_module(f"{folder}.recorder_plugin"))
        except Exception as e:      # it must not keep the App from starting
            print(f"[record] {folder}'s recorder not used: {type(e).__name__}: {e}")
    return plugins
