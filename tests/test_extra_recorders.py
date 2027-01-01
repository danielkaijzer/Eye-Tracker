"""Extra recorders: found in their folder, run with the recording, and can't break it."""
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

from scripts.eyetracker import recording
from scripts.eyetracker.extra_recorders import load_extra_recorders
from scripts.eyetracker.recording import StreamRecorder
from tests.test_recording import FakeCam


def _record(root, *plugins):
    with mock.patch.object(recording, "start_click_log", return_value=None):
        rec = StreamRecorder({"eye": FakeCam()}, dict, str(root), extras=plugins)
        d = rec.start()
        status = rec.status()
        rec.stop()
    with open(os.path.join(d, "metadata.json")) as f:
        return status, json.load(f)


def _fail(*_):
    raise RuntimeError("broken")


def test_found_and_loaded(tmp_path, monkeypatch, capsys):
    for folder, code in (("plug_ok", "NAME = 'ok'"), ("plug_bad", "1 / 0"), ("other", None)):
        (tmp_path / folder).mkdir()
        if code:
            (tmp_path / folder / "recorder_plugin.py").write_text(code)
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    assert [p.NAME for p in load_extra_recorders(str(tmp_path))] == ["ok"]
    assert "plug_bad's recorder not used: ZeroDivisionError" in capsys.readouterr().out


def test_runs_with_the_recording(tmp_path, capsys):
    started = []
    extra = SimpleNamespace(status=lambda: "LOW BATTERY",
                            stop=lambda: {"rows": 3, "message": "3 rows"})
    plugin = SimpleNamespace(NAME="sensor", start=lambda *a: started.append(a) or extra)
    status, meta = _record(tmp_path, plugin)
    assert started[0][1] == "recording" and os.path.isdir(started[0][0])
    assert status.endswith("  LOW BATTERY")
    assert meta["extras"]["sensor"]["rows"] == 3
    assert "[record] sensor: 3 rows" in capsys.readouterr().out


def test_failures_dont_cost_the_recording(tmp_path):
    bad_start = SimpleNamespace(NAME="a", start=_fail)
    bad_stop = SimpleNamespace(NAME="b", start=lambda *_: SimpleNamespace(
        status=lambda: "", stop=_fail))
    declined = SimpleNamespace(NAME="c", start=lambda *_: None)
    _, meta = _record(tmp_path, bad_start, bad_stop, declined)
    assert meta["streams"]["eye"]["error"] is None
    assert list(meta["extras"]) == ["b"]
