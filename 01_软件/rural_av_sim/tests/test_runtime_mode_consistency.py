"""Camera profile selection must preserve the active input and vehicle boundaries."""
import math
from pathlib import Path

import pytest
import yaml

from ruralav import config, live
from ruralav.planning.steering_wheel import SteeringWheelEstimator
from ruralav.speed import SpeedSource


SIM = Path(__file__).resolve().parents[3] / "09_模拟软件" / "CARLA"
CLIENTS = ("client_vision.yaml", "client_lane.yaml", "client_carla.yaml")


@pytest.mark.parametrize("name", CLIENTS)
def test_operator_entry_cannot_supply_or_replace_a_measured_speed(name):
    speed = SpeedSource(live.live_config(config.load_config(SIM / name), {"speed_kmh": 12.}))
    speed.set_live_kmh(18.)
    assert speed.observed_at(0.)[1] == "unavailable"
    speed.set_carla_speed(0., 21)
    speed.set_live_kmh(18.)
    assert speed.observed_at(.1) == (0., "carla_telemetry")
    assert speed.observation_key_at(.1) == 21


@pytest.mark.parametrize("path", [None, config.LIVE_VEHICLE_CONFIG])
def test_camera_operator_entry_cannot_be_replaced_by_an_unrelated_adapter(path):
    speed = SpeedSource(live.live_config(config.load_config(path), {"speed_kmh": 7.2}))
    speed.set_carla_speed(0., 21)
    assert speed.observed_at(.1) == (2., "live_operator")
    speed.set_live_kmh(18.)
    assert speed.observed_at(.2) == (5., "live_operator")


@pytest.mark.parametrize("path", [None, config.LIVE_VEHICLE_CONFIG, *(SIM / name for name in CLIENTS)])
def test_missing_speed_does_not_supply_a_made_up_pure_pursuit_input(path):
    speed = SpeedSource(live.live_config(config.load_config(path), {"speed_kmh": None}))
    assert speed.observed_at(0.)[1] == "unavailable"
    assert math.isnan(speed.at(0.))


@pytest.mark.parametrize("value,frame", [(None, 13), (-1., 13), (math.inf, 13), (False, 13),
                                          (7.2, None), (7.2, -1), (7.2, True)])
def test_invalid_measurement_invalidates_both_speed_and_sample_key(value, frame):
    speed = SpeedSource(live.live_config(config.load_config(SIM / CLIENTS[0]), {}))
    speed.set_carla_speed(7.2, 12)
    assert speed.observed_at(0.) == (2., "carla_telemetry")
    speed.set_carla_speed(value, frame)
    assert speed.observed_at(.1)[1] == "unavailable"
    assert speed.observation_key_at(.1) is None


@pytest.mark.parametrize("name", CLIENTS)
def test_old_launcher_resolves_the_moved_profile_before_selecting_settings(tmp_path, monkeypatch, name):
    app = tmp_path / "01_软件" / "rural_av_sim"
    monkeypatch.setattr(config, "PROJECT_ROOT", app)
    old = tmp_path / "CARLA" / name
    current = tmp_path / "09_模拟软件" / "CARLA" / name
    current.parent.mkdir(parents=True)
    current.write_bytes((SIM / name).read_bytes())
    loaded = config.load_config(old)
    assert Path(loaded["_config_path"]) == current
    assert config.carla_live_vehicle(loaded["vehicle"])
    assert config.vehicle_settings_path_for_config(old) == config.vehicle_settings_path_for_config(current)
    assert config.vehicle_settings_path_for_config(old) != config.vehicle_settings_path()


def test_legacy_lookup_does_not_redirect_existing_or_unrelated_configs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path / "01_软件" / "rural_av_sim")
    old = tmp_path / "CARLA" / "client_lane.yaml"
    current = tmp_path / "09_模拟软件" / "CARLA" / old.name
    for path in (old, current):
        path.parent.mkdir(parents=True)
        path.write_text("device: cpu", encoding="utf8")
    assert Path(config.load_config(old)["_config_path"]) == old
    with pytest.raises(config.ConfigError):
        config.load_config(tmp_path / "different" / "CARLA" / old.name)


def test_comparison_reads_the_installed_camera_profiles_without_legacy_paths(tmp_path, monkeypatch):
    from tools import compare_camera_profiles

    monkeypatch.setattr(compare_camera_profiles, "ROOT", tmp_path / "01_软件" / "rural_av_sim")
    current = tmp_path / "09_模拟软件" / "CARLA"
    current.mkdir(parents=True)
    for name in CLIENTS:
        (current / name).write_bytes((SIM / name).read_bytes())
    modes = dict(compare_camera_profiles.profiles(config.load_config(), "npu:1", 7.2))
    for mode, name in zip(("vision", "lane", "route"), CLIENTS):
        assert Path(modes[mode]["_config_path"]) == current / name
    for cfg in modes.values():
        assert cfg["device"] == "npu:1" and not cfg["frontend_process"]
        assert not cfg["vehicle"]["enabled"] and cfg["vehicle"]["transport"]["dry_run"]


@pytest.mark.parametrize("path", [None, config.LIVE_VEHICLE_CONFIG, *(SIM / name for name in CLIENTS)])
def test_lens_profile_cannot_reactivate_a_recorded_sensor_on_live_input(path, tmp_path):
    csv = tmp_path / "recorded.csv"
    csv.write_text("t_s,steering_wheel_deg,speed_kmh\n0,23,32\n1,24,33\n", encoding="utf8")
    profile = dict(match=["live_*"], camera=dict(horizon_ratio=.39, auto_horizon=True),
                   steering_wheel=dict(sensor_csv=str(csv)), frontend_process=True,
                   speed=dict(source="osd_csv", osd_csv=str(csv)), prediction=dict(osd_csv=str(csv)))
    cfg = config.load_config(path, overrides=dict(camera_profiles=[profile], device="cpu"))
    active = live.live_config(cfg, dict(pipelined=False, speed_kmh=7.2))
    selected, _ = config.apply_camera_profile(active, "live_sample")
    turn = SteeringWheelEstimator(selected, "live_sample").update(None, 0.)
    assert not turn.valid and turn.source != "steering_wheel_sensor"
    assert selected["camera"]["horizon_ratio"] == .39 and not selected["camera"]["auto_horizon"]
    assert not selected["frontend_process"]
    assert selected["speed"]["source"] == "constant" and selected["prediction"]["osd_csv"] is None
    # A recording matching the very same profile still gets its synchronized observations.
    replay, _ = config.apply_camera_profile(cfg, "live_sample.mp4")
    assert SteeringWheelEstimator(replay, "live_sample.mp4").update(None, 0.).measurement_kind == "measured"
    assert SpeedSource(replay).observed_at(0.) == (32. / 3.6, "osd_csv_causal")


def test_matching_profile_cannot_switch_vehicle_or_capture_mode():
    profile = dict(match=["*"], live=dict(active=True, speed_kmh=42.),
                   vehicle=dict(carla_navigation=True, transport=dict(dry_run=False)))
    cfg = config.load_config("configs/vehicle_ascend.yaml", overrides=dict(camera_profiles=[profile]))
    recording, _ = config.apply_camera_profile(cfg, "recording.mp4")
    assert not SpeedSource(recording).live
    assert not config.carla_live_vehicle(recording["vehicle"])
    assert recording["vehicle"]["transport"]["dry_run"]
    active = live.live_config(cfg, dict(speed_kmh=7.2))
    current, _ = config.apply_camera_profile(active, "live_camera0")
    assert SpeedSource(current).observed_at(0.) == (2., "live_operator")


@pytest.mark.parametrize("flag", ["carla_navigation", "carla_local_lane"])
def test_invalid_mode_cannot_fall_through_to_the_physical_settings_file(tmp_path, flag):
    path = tmp_path / "bad.yaml"
    path.write_text(f'vehicle: {{{flag}: "true"}}', encoding="utf8")
    with pytest.raises(config.ConfigError, match=flag):
        config.load_config(path)
    with pytest.raises(config.ConfigError, match=flag):
        config.save_vehicle_settings({"enabled": True}, path)
    assert not config.vehicle_settings_path().exists()


def test_an_override_cannot_change_the_profile_after_settings_selection():
    with pytest.raises(config.ConfigError, match="carla_navigation"):
        config.load_config(SIM / "client_carla.yaml", overrides={"vehicle": {"carla_navigation": False}})


@pytest.mark.parametrize("saved", [True, False])
def test_recording_cannot_inherit_a_live_session_from_disk(tmp_path, monkeypatch, saved):
    settings = tmp_path / "live.json"
    profile = tmp_path / "camera.yaml"
    monkeypatch.setattr(config, "live_settings_path", lambda: settings)
    if saved:
        settings.write_text('{"active":true,"speed_kmh":36}', encoding="utf8")
    else:
        profile.write_text("live: {active: true, speed_kmh: 36}", encoding="utf8")
    cfg = config.load_config(None if saved else profile)
    assert not SpeedSource(cfg).live
    assert SpeedSource(live.live_config(cfg, {})).observed_at(0.) == (10., "live_operator")


@pytest.mark.parametrize("source", ["deployment", "camera"])
def test_quoted_false_cannot_silently_enable_parallel_npu_depth(source):
    switch = {"parallel_npu_depth": "false"}
    options = switch if source == "deployment" else {"camera_profiles": [dict(match=["*"], **switch)]}
    with pytest.raises(config.ConfigError, match="parallel_npu_depth"):
        cfg = config.load_config("configs/vehicle_ascend.yaml", overrides=options)
        config.apply_camera_profile(cfg, "live_camera0")


def test_comparison_uses_the_requested_speed_even_when_a_recording_has_csv_overrides(tmp_path, monkeypatch):
    from tools import compare_camera_profiles

    csv = tmp_path / "saved.csv"
    csv.write_text("t_s,steering_wheel_deg,speed_kmh\n0,23,32\n1,24,33\n", encoding="utf8")
    default = tmp_path / "default.yaml"
    base = yaml.safe_load(config.DEFAULT_CONFIG.read_text(encoding="utf8"))
    base["camera_profiles"] = [dict(match=["clip.*"], camera=dict(horizon_ratio=.39, auto_horizon=True),
                                    steering_wheel=dict(sensor_csv=str(csv)),
                                    speed=dict(source="osd_csv", osd_csv=str(csv)),
                                    prediction=dict(speed_source="osd_csv", osd_csv=str(csv)))]
    default.write_text(yaml.safe_dump(base), encoding="utf8")
    monkeypatch.setattr(config, "DEFAULT_CONFIG", default)
    for mode, cfg in compare_camera_profiles.profiles(config.load_config(), "cpu", 7.2):
        selected, _ = config.apply_camera_profile(cfg, "clip.mp4")
        if not selected["live"]["active"]:
            assert SpeedSource(selected).observed_at(0.) == (2., "constant_assumption"), mode
        assert not SteeringWheelEstimator(selected, "clip.mp4").update(None, 0.).valid, mode
        assert selected["camera"]["horizon_ratio"] == .39 and not selected["camera"]["auto_horizon"]
