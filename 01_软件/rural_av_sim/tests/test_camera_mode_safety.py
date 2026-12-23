"""A file viewer can switch to a live camera without changing its vehicle profile."""
from pathlib import Path

import pytest

from ruralav import config


CARLA = Path(__file__).resolve().parents[3] / "CARLA"
PROFILES = (None, config.LIVE_VEHICLE_CONFIG, CARLA / "client_vision.yaml",
            CARLA / "client_lane.yaml", CARLA / "client_carla.yaml")


@pytest.mark.parametrize("profile", PROFILES, ids=("gui", "live", "vision", "lane", "route"))
@pytest.mark.parametrize("state, mode", [("WAIT", "cruise"), ("PASS", "slow"), ("LOST", "coast"),
                                         ("STOP", "slow"), ("STOP", "hold")])
def test_no_camera_entry_can_weaken_a_stop_or_wait(profile, state, mode):
    with pytest.raises(config.ConfigError):
        config.load_config(profile, overrides={"vehicle": {"advisory_map": {state: mode}}})


def test_rejected_setting_does_not_replace_the_last_safe_gui_configuration():
    safe = {"WAIT": "estop", "PASS": "hold", "LOST": "estop", "STOP": "estop",
            "CRUISE": "slow", "SLOW": "coast"}
    config.save_vehicle_settings({"advisory_map": safe})
    with pytest.raises(config.ConfigError):
        config.save_vehicle_settings({"advisory_map": {"PASS": "slow"}})
    assert config.load_config()["vehicle"]["advisory_map"] == safe
