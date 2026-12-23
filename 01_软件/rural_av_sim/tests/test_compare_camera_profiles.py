"""Offline checks never open a camera or a vehicle connection."""
from copy import deepcopy

import pytest

from ruralav.config import load_config
from tools.compare_camera_profiles import profiles, read_clip


def test_local_replay_profiles_keep_their_source_and_use_one_camera():
    reference = load_config()
    before = deepcopy(reference)
    modes = dict(profiles(reference, "cuda", 12.))
    assert reference == before
    assert len(modes) == 9
    assert sum(bool(cfg["live"].get("active")) for cfg in modes.values()) == 5
    assert modes["camera_vehicle"]["vehicle"]["live_camera"]
    assert modes["route"]["vehicle"]["carla_navigation"]
    for cfg in modes.values():
        assert not cfg["vehicle"]["enabled"] and cfg["vehicle"]["transport"]["dry_run"]
        assert cfg["device"] == "cuda"
        assert cfg["calibration"] == reference["calibration"]
        assert cfg["road"] == reference["road"]
        assert cfg["camera"]["detect_side_opening"]
        assert cfg["camera"]["auto_horizon"] is False
        assert cfg["speed"]["constant_kmh"] == 12.
        assert not cfg["frontend_process"]


def test_local_replay_requires_an_existing_file(tmp_path):
    with pytest.raises(ValueError, match="local video"):
        read_clip(tmp_path/"missing.mp4", 0, 1, 1)
