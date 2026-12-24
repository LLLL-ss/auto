"""Vehicle output is off by default and its configuration cannot undercut the protocol limits."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from ruralav import config
from ruralav.config import ConfigError, load_config, validate_vehicle


def test_default_yaml_reload_and_nested_profile_isolation(tmp_path, monkeypatch):
    path = tmp_path / 'defaults.yaml'
    monkeypatch.setattr(config, 'DEFAULT_CONFIG', path)
    path.write_text('road: {samples: [1, 2]}', encoding='utf8')
    config._load_yaml(path)['road']['samples'].append(3)
    assert config._load_yaml(path)['road']['samples'] == [1, 2]
    path.write_text('road: {samples: [4, 5]}', encoding='utf8')
    assert config._load_yaml(path)['road']['samples'] == [4, 5]
    path.write_text('road: [', encoding='utf8')
    with pytest.raises(ConfigError):
        config._load_yaml(path)


def test_defaults_keep_the_software_offline():
    vehicle = load_config()["vehicle"]
    raw_vehicle = yaml.safe_load(Path(config.DEFAULT_CONFIG).read_text(encoding="utf-8"))["vehicle"]
    assert vehicle["enabled"] is False and vehicle["transport"]["dry_run"] is True
    assert (vehicle["transport"]["host"], vehicle["transport"]["port"]) == ("192.168.1.9", 8002)
    assert vehicle["transport"]["line_ending"] == "cr"
    assert vehicle["timing"]["gear_interval_s"] >= .5 and vehicle["throttle"]["floor"] >= 170
    assert vehicle["throttle"]["active_min"] == 170
    assert vehicle["steering"]["max_units"] <= 15 and vehicle["steering"]["accept"] == ["suggested"]
    assert vehicle["advisory_map"]["STOP"] == "estop" and vehicle["advisory_map"]["WAIT"] == "hold"
    # "可绕行" asks the driver to check behind and steer round: automatic output waits instead.
    assert vehicle["advisory_map"]["PASS"] == "hold"
    timing = vehicle["timing"]
    assert vehicle["throttle"]["floor"] == 170
    assert (raw_vehicle["throttle"]["cruise"], raw_vehicle["throttle"]["slow"]) == (170, 180)
    assert vehicle["throttle"]["floor"] <= vehicle["throttle"]["cruise"] <= vehicle["throttle"]["slow"] <= 253
    assert timing["steer_timeout_s"] == 1. and timing["park_on_link_restore"] is True and timing["estop_repeat"] == 3
    # A recorded car that stands still is not followed with the throttle on.
    assert vehicle["hold_at_zero_speed"] is True


@pytest.mark.parametrize("path, value", [
    ("timing.gear_interval_s", .4), ("timing.start_delay_s", .2), ("timing.watchdog_s", 0),
    ("timing.steer_timeout_s", -1), ("timing.steer_timeout_s", 61), ("timing.park_on_link_restore", 1),
    ("timing.estop_repeat", 0), ("timing.estop_repeat", 6), ("timing.estop_repeat", 2.),
    ("throttle.active_min", 140), ("throttle.active_min", 171),
    ("throttle.floor", 140), ("throttle.floor", 201), ("throttle.cruise", 140), ("throttle.cruise", 149),
    ("throttle.slow", 169), ("throttle.cruise", 186), ("throttle.step", 0),
    ("throttle.cruise", 185.5), ("throttle.released", 255),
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


def test_carla_profile_uses_the_shared_camera_activity_floor():
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    vehicle = load_config(profile)["vehicle"]

    assert load_config()["vehicle"]["throttle"]["active_min"] == 170
    assert vehicle["throttle"]["active_min"] == 170
    assert vehicle["throttle"]["floor"] == 170
    assert vehicle["throttle"]["cruise"] == 170
    assert vehicle["throttle"]["slow"] == 180
    assert vehicle["carla_navigation"] is True
    assert vehicle["advisory_map"]["LOST"] == "hold"
    vehicle["advisory_map"]["LOST"] = "cruise"
    with pytest.raises(ConfigError):
        validate_vehicle({"vehicle": vehicle})


def test_carla_floor_cannot_drop_below_the_protocol_start_value():
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    vehicle = copy.deepcopy(load_config(profile)["vehicle"])
    vehicle["throttle"].update(floor=195, cruise=200, slow=216)
    validate_vehicle({"vehicle": vehicle})
    vehicle["throttle"]["active_min"] = 140
    with pytest.raises(ConfigError, match="active_min"):
        validate_vehicle({"vehicle": vehicle})
    vehicle["throttle"].update(active_min=170, floor=160, cruise=200)
    with pytest.raises(ConfigError, match="floor"):
        validate_vehicle({"vehicle": vehicle})


@pytest.mark.parametrize("field,value", [("kind", "udp"), ("host", "192.168.1.9"), ("port", 28003)])
def test_carla_throttle_floor_requires_the_local_tcp_adapter(field, value):
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    vehicle = copy.deepcopy(load_config(profile)["vehicle"])
    vehicle["transport"][field] = value

    with pytest.raises(ConfigError, match="127.0.0.1:28002"):
        validate_vehicle({"vehicle": vehicle})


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


def test_explicit_throttle_override_cannot_silently_undo_a_live_edit(tmp_path):
    profile = tmp_path / 'explicit.yaml'
    profile.write_text('vehicle: {throttle: {floor: 170, cruise: 180, slow: 190}}', encoding='utf8')
    config.save_vehicle_settings({'transport': {'port': 8302}})
    before = config.vehicle_settings_path().read_bytes()
    with pytest.raises(ConfigError, match='油门'):
        config.save_vehicle_settings({'throttle': {'floor': 192, 'cruise': 192, 'slow': 202}}, profile)
    assert config.vehicle_settings_path().read_bytes() == before


def test_carla_settings_are_stored_separately_from_real_vehicle_settings():
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    config.save_vehicle_settings({"throttle": {"floor": 195, "cruise": 200, "slow": 216}}, profile)
    carla_path = config.carla_vehicle_settings_path()
    assert carla_path.exists() and not config.vehicle_settings_path().exists()
    assert json.loads(carla_path.read_text("utf-8")) == {
        "throttle": {"floor": 195, "cruise": 200, "slow": 216}}

    config.save_vehicle_settings({"transport": {"host": "192.168.1.25", "port": 8002}})
    carla_vehicle = load_config(profile)["vehicle"]
    assert carla_vehicle["transport"]["host"] == "127.0.0.1"
    assert carla_vehicle["transport"]["port"] == 28002
    assert carla_vehicle["throttle"]["floor"] == 195


def test_carla_navigation_cannot_be_enabled_from_vehicle_adjustment_storage():
    with pytest.raises(ConfigError, match="只能由 CARLA 配置文件启用"):
        config.save_vehicle_settings({"carla_navigation": True})


def test_real_time_profile_does_not_replace_offline_limits_or_other_vehicle_settings(tmp_path):
    profile = tmp_path / 'live.yaml'
    profile.write_text('vehicle: {live_camera: true, throttle: {active_min: 120}}', encoding='utf8')
    config.save_vehicle_settings({'transport': {'port': 8042}, 'throttle': {'floor': 175, 'cruise': 175, 'slow': 185}})
    original = config.vehicle_settings_path().read_bytes()
    assert config.vehicle_settings_path_for_config(profile) != config.vehicle_settings_path()
    live = load_config(profile)['vehicle']
    assert live['transport']['port'] == 8042 and live['throttle']['floor'] == 175
    config.save_vehicle_settings({'throttle': {'floor': 120, 'cruise': 120, 'slow': 130}}, profile)
    assert config.vehicle_settings_path().read_bytes() == original
    assert load_config()['vehicle']['throttle']['floor'] == 175
    assert load_config(config.DEFAULT_CONFIG)['vehicle']['throttle']['floor'] == 175
    assert load_config(profile)['vehicle']['transport']['port'] == 8042
    assert load_config(profile)['vehicle']['throttle']['floor'] == 120
    with pytest.raises(ConfigError, match='floor'):
        config.save_vehicle_settings({'throttle': {'floor': 119}}, profile)
    assert load_config(profile)['vehicle']['throttle']['floor'] == 120


def test_live_camera_cannot_be_activated_by_saved_settings_or_combined_with_simulation(tmp_path):
    with pytest.raises(ConfigError, match='live_camera'):
        config.save_vehicle_settings({'live_camera': True})
    with pytest.raises(ConfigError, match='live_camera'):
        load_config(overrides={'vehicle': {'live_camera': True}})
    profile = tmp_path / 'mixed.yaml'
    profile.write_text('vehicle: {live_camera: true, carla_navigation: true}', encoding='utf8')
    with pytest.raises(ConfigError, match='live_camera'):
        load_config(profile)


def test_live_camera_rejects_invalid_profile_flags_and_keeps_offline_settings_intact(tmp_path):
    profile = tmp_path / 'bad-live.yaml'
    profile.write_text('vehicle: {live_camera: "true"}', encoding='utf8')
    with pytest.raises(ConfigError, match='live_camera'):
        load_config(profile)
    with pytest.raises(ConfigError, match='live_camera'):
        config.save_vehicle_settings({'throttle': {'floor': 170}}, profile)
    assert not config.vehicle_settings_path().exists()


def test_vehicle_endpoint_history_is_recent_deduplicated_and_deletable(tmp_path, monkeypatch):
    history_path = tmp_path / "vehicle_history.json"
    monkeypatch.setattr(config, "vehicle_history_path", lambda: history_path)
    first = {"kind": "tcp", "host": "127.0.0.1", "port": 28002, "auto_id": 255}
    second = {"kind": "udp", "host": "192.168.1.9", "port": 8002, "auto_id": 255}
    assert config.record_vehicle_endpoint({"transport": first}) == [first]
    assert config.record_vehicle_endpoint({"transport": second}) == [second, first]
    assert config.record_vehicle_endpoint({"transport": first}) == [first, second]
    config.save_vehicle_history([second])
    assert config.load_vehicle_history() == [second]


def test_invalid_settings_are_not_saved():
    with pytest.raises(ConfigError):
        config.save_vehicle_settings({"throttle": {"cruise": 120}})
    assert not config.vehicle_settings_path().exists()
    config.vehicle_settings_path().write_text("[1, 2]", "utf-8")
    with pytest.raises(ConfigError):
        load_config()
