"""Changing the offline playback budget must not change the next live drive."""
from copy import deepcopy

import pytest

from ruralav import config, live


@pytest.mark.parametrize("name", ["fast", "accurate"])
@pytest.mark.parametrize("device", ["cpu", "cuda", "npu:1"])
def test_live_camera_does_not_inherit_recording_inference_shortcuts(name, device):
    selected = config.load_config(f"configs/{name}.yaml", overrides={"device": device})
    snapshot = deepcopy(selected)
    assert not selected["segmentation"]["refinement"]["enabled"]
    options = {"pipelined": False, "speed_kmh": 7.2}
    expected = live.live_config(config.load_config(overrides={"device": device}), options)
    actual = live.live_config(selected, options)
    assert actual["segmentation"] == expected["segmentation"]
    assert actual["obstacles"] == expected["obstacles"]
    assert actual["device"] == device
    assert selected == snapshot
    assert live.live_config(actual, options) == actual
    for cfg in (actual, expected):
        lens, _ = config.apply_camera_profile(cfg, "live_camera0")
        assert lens["camera"]["horizon_ratio"] == .40
        assert lens["segmentation"] == expected["segmentation"]


def test_capture_preserves_explicit_device_and_detector_choice():
    cfg = config.load_config("configs/fast.yaml", overrides={"device": "npu:0", "obstacles": {"imgsz": 1280}})
    active = live.live_config(cfg, {"speed_kmh": 9.})
    assert active["obstacles"]["imgsz"] == 1280
    depth = active["obstacles"]["distance"]["metric_depth"]
    assert depth["enabled"] and not depth["half"] and depth["attention"] == "eager"
    assert active["segmentation"]["refinement"]["enabled"]
    assert not active["frontend_process"]


@pytest.mark.parametrize("section", ["vehicle", "live", "advisory", "device", "camera", "other"])
def test_recording_inference_options_cannot_change_capture_or_decisions(tmp_path, section):
    path = tmp_path / "experiment.yaml"
    path.write_text("recording_inference: {" + section + ": {}}", encoding="utf8")
    with pytest.raises(config.ConfigError, match="recording_inference"):
        config.load_config(path)


def test_late_detector_size_and_camera_overrides_survive_the_switch():
    cfg = config.with_detector_size(config.load_config("configs/fast.yaml"), 1280)
    cfg["camera"]["horizon_ratio"] = .35
    active = live.live_config(cfg, {})
    assert active["obstacles"]["imgsz"] == 1280
    assert active["camera"]["horizon_ratio"] == .35
    assert active["obstacles"]["distance"]["metric_depth"]["enabled"]


def test_active_capture_override_never_uses_the_recording_preset():
    cfg = config.load_config("configs/fast.yaml", overrides={"live": {"active": True}})
    assert cfg["segmentation"]["refinement"]["enabled"]
    assert cfg["obstacles"]["distance"]["metric_depth"]["enabled"]
