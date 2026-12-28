"""Finding the eye and scene cameras by USB id, against a fake sysfs tree."""
import pytest

from scripts.eyetracker.cameras import v4l2
from scripts.eyetracker.cameras.discovery import identify_camera
from scripts.eyetracker.config import EYE_USB_SERIAL, EYE_UVC_ID, SCENE_UVC_ID


@pytest.fixture
def plug_in(tmp_path, monkeypatch):
    """plug_in(port, usb_id, name, nodes, serial) adds a camera whose first
    node is the capture node and the rest are metadata nodes."""
    sysfs = tmp_path / "video4linux"
    sysfs.mkdir()
    monkeypatch.setattr(v4l2, "_SYSFS", str(sysfs))

    def add(port, usb_id, name, nodes, serial=None):
        interface = tmp_path / "usb" / port / f"{port}:1.0"
        interface.mkdir(parents=True)
        vid, pid = usb_id.replace("0x", "").split(":")
        (interface.parent / "idVendor").write_text(vid + "\n")
        (interface.parent / "idProduct").write_text(pid + "\n")
        if serial is not None:
            (interface.parent / "serial").write_text(serial + "\n")
        for i, n in enumerate(nodes):
            node = sysfs / f"video{n}"
            node.mkdir()
            (node / "index").write_text(f"{i}\n")
            (node / "name").write_text(name + "\n")
            (node / "device").symlink_to(interface)
    return add


def _eye():
    return identify_camera("eye", EYE_UVC_ID, EYE_USB_SERIAL)


def _scene():
    return identify_camera("scene", SCENE_UVC_ID)


def test_both_found_on_their_capture_nodes(plug_in):
    plug_in("1-1", SCENE_UVC_ID, "Scene", [1, 0])     # metadata node is video0
    plug_in("1-2", EYE_UVC_ID, "Eye", [10, 11], EYE_USB_SERIAL)
    plug_in("1-3", "0x1234:0x5678", "Webcam", [4, 5])
    assert _eye() == (10, "Eye")
    assert _scene() == (1, "Scene")


def test_lone_eye_cam_is_used_without_a_matching_serial(plug_in):
    plug_in("1-2", EYE_UVC_ID, "Eye", [0, 1])
    assert _eye() == (0, "Eye")


def test_missing_camera_is_reported(plug_in):
    plug_in("1-2", EYE_UVC_ID, "Eye", [0, 1], EYE_USB_SERIAL)
    assert _eye() == (0, "Eye")
    index, why = _scene()
    assert index is None
    assert "scene camera" in why and "not found" in why


def test_serial_decides_between_two_eye_cams(plug_in):
    plug_in("1-1", EYE_UVC_ID, "Old", [0, 1], "OTHER")
    plug_in("1-2", EYE_UVC_ID, "Eye", [2, 3], EYE_USB_SERIAL)
    assert _eye() == (2, "Eye")


@pytest.mark.parametrize("serial", [None, EYE_USB_SERIAL])
def test_two_eye_cams_the_serial_cannot_separate(plug_in, serial):
    plug_in("1-1", EYE_UVC_ID, "A", [0, 1], serial)
    plug_in("1-2", EYE_UVC_ID, "B", [2, 3], serial)
    index, why = _eye()
    assert index is None
    assert "/dev/video0, /dev/video2" in why
