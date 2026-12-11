"""Vehicle output is off by default and its configuration cannot undercut the protocol limits."""
import copy
import json

import pytest
import yaml

from ruralav import config
from ruralav.config import ConfigError, load_config, validate_vehicle


def test_defaults_keep_the_software_offline():
    vehicle = load_config()["vehicle"]
    assert vehicle["enabled"] is False and vehicle["transport"]["dry_run"] is True
    assert (vehicle["transport"]["host"], vehicle["transport"]["port"]) == ("192.168.1.9", 8002)
    assert vehicle["transport"]["line_ending"] == "cr"
    assert vehicle["timing"]["gear_interval_s"] >= .5 and vehicle["throttle"]["floor"] > 140
    assert vehicle["steering"]["max_units"] <= 15 and vehicle["steering"]["accept"] == ["suggested"]
    assert vehicle["advisory_map"]["STOP"] == "estop" and vehicle["advisory_map"]["WAIT"] == "hold"
    # "可绕行" asks the driver to check behind and steer round: automatic output waits instead.
    assert vehicle["advisory_map"]["PASS"] == "hold"
    timing = vehicle["timing"]
    assert timing["steer_timeout_s"] == 1. and timing["park_on_link_restore"] is True and timing["estop_repeat"] == 3
    # A recorded car that stands still is not followed with the throttle on.
    assert vehicle["hold_at_zero_speed"] is True


@pytest.mark.parametrize("path, value", [
    ("timing.gear_interval_s", .4), ("timing.start_delay_s", .2), ("timing.watchdog_s", 0),
    ("timing.steer_timeout_s", -1), ("timing.steer_timeout_s", 61), ("timing.park_on_link_restore", 1),
    ("timing.estop_repeat", 0), ("timing.estop_repeat", 6), ("timing.estop_repeat", 2.),
    ("throttle.floor", 140), ("throttle.floor", 201), ("throttle.cruise", 140), ("throttle.cruise", 149),
    ("throttle.slow", 180), ("throttle.step", 0), ("throttle.cruise", 185.5), ("throttle.released", 255),
    ("brake.hold", 0), ("brake.hold", 255), ("steering.max_units", 31), ("steering.max_units", 0),
    ("steering.step_units", 0), ("steering.units_per_front_wheel_deg", 0), ("steering.hysteresis_units", .5),
    ("steering.accept", []), ("steering.accept", ["guessed"]), ("steering.invert", "no"),
    ("steering.hysteresis_reversal_only", "yes"), ("steering.set_before_start", 1),
    ("steering.angle", "raw"), ("steering.angle", None), ("steering.center_band_units", .45),
    ("steering.center_band_units", [.45]), ("steering.center_band_units", [.25, .45]),
    ("steering.center_band_units", [.45, 0.]), ("steering.center_band_units", [1.2, .25]),
    ("steering.center_band_units", [True, .25]), ("steering.center_band_units", [".45", .25]),
    ("steering.center_band_units", [float("nan"), .25]),
    ("transport.kind", "serial"), ("transport.port", 0), ("transport.port", "8002"), ("transport.host", ""),
    ("transport.host", "192.168.1.9 8002"), ("transport.line_ending", "lf"), ("transport.dry_run", 1),
    ("transport.auto_id", "25/5"), ("transport.timeout_s", 0), ("advisory_map.CRUISE", "fast"),
    ("advisory_map.UNKNOWN", "hold"), ("enabled", "yes"), ("log.dir", ""), ("timing", None),
    ("hold_at_zero_speed", 1), ("hold_at_zero_speed", "true"), ("hold_at_zero_speed", None)])
def test_values_outside_the_protocol_or_meaning_are_rejected(path, value):
    cfg = {"vehicle": copy.deepcopy(load_config()["vehicle"])}
    section = cfg["vehicle"]
    *parents, key = path.split(".")
    for name in parents:
        section = section[name]
    section[key] = value
    with pytest.raises(ConfigError):
        validate_vehicle(cfg)


def test_the_steering_follows_the_filtered_target_with_a_centre_band_by_default():
    """v0.32.6. angle: shown and center_band_units: null give back the steering of v0.32.5."""
    steering = load_config()["vehicle"]["steering"]
    assert steering["angle"] == "filtered" and steering["center_band_units"] == [.45, .25]
    cfg = {"vehicle": copy.deepcopy(load_config()["vehicle"])}
    cfg["vehicle"]["steering"].update(angle="shown", center_band_units=None)
    validate_vehicle(cfg)
    cfg["vehicle"]["steering"]["center_band_units"] = [1, .5]
    validate_vehicle(cfg)


def test_a_missing_number_is_an_error_not_a_silent_default():
    cfg = {"vehicle": copy.deepcopy(load_config()["vehicle"])}
    del cfg["vehicle"]["timing"]["watchdog_s"]
    with pytest.raises(ConfigError):
        validate_vehicle(cfg)


def test_saved_settings_live_next_to_the_other_adjustments(monkeypatch):
    monkeypatch.undo()                                   # look at the real location, not the isolated one
    assert config.vehicle_settings_path() == config.PROJECT_ROOT / "configs" / "vehicle_adjustment.json"


def test_saved_link_settings_merge_keep_other_keys_and_yield_to_an_explicit_file(tmp_path):
    config.save_vehicle_settings({"transport": {"kind": "http_relay", "host": "127.0.0.1", "port": 8080,
                                                "dry_run": False}})
    config.save_vehicle_settings({"enabled": True, "steering": {"max_units": 10}})
    saved = json.loads(config.vehicle_settings_path().read_text("utf-8"))
    assert saved == {"transport": {"kind": "http_relay", "host": "127.0.0.1", "port": 8080, "dry_run": False},
                     "enabled": True, "steering": {"max_units": 10}}
    vehicle = load_config()["vehicle"]
    assert vehicle["enabled"] and vehicle["transport"]["kind"] == "http_relay" and not vehicle["transport"]["dry_run"]
    assert vehicle["transport"]["auto_id"] == 255 and vehicle["steering"]["max_units"] == 10
    explicit = tmp_path / "bench.yaml"
    explicit.write_text(yaml.safe_dump({"vehicle": {"transport": {"dry_run": True, "port": 9000}}}), "utf-8")
    vehicle = load_config(explicit)["vehicle"]
    assert vehicle["transport"]["dry_run"] and vehicle["transport"]["port"] == 9000
    assert vehicle["transport"]["host"] == "127.0.0.1"


def test_invalid_settings_are_not_saved():
    with pytest.raises(ConfigError):
        config.save_vehicle_settings({"throttle": {"cruise": 120}})
    assert not config.vehicle_settings_path().exists()
    config.vehicle_settings_path().write_text("[1, 2]", "utf-8")
    with pytest.raises(ConfigError):
        load_config()
