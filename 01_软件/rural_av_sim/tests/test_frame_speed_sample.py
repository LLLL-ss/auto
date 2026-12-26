"""One causal speed sample per camera exposure, shared by the whole decision path."""
from pathlib import Path
import math

import pytest

from ruralav import config, live
from ruralav.speed import SpeedSource


SIM = Path(__file__).resolve().parents[3] / "09_模拟软件" / "CARLA"


@pytest.mark.parametrize("path", [None, "configs/carla_cuda.yaml", "configs/cloud_ascend.yaml",
                                  "configs/vehicle_ascend.yaml", "configs/cpu.yaml", "configs/fast.yaml"])
def test_recorded_frame_never_borrows_the_next_speed_or_the_default(tmp_path, path):
    csv = tmp_path / "drive.csv"
    csv.write_text("t_s,speed_kmh\n1,0\n2,36\n3,18\n", encoding="utf8")
    cfg = config.load_config(path, overrides={
        "speed": {"source": "osd_csv", "osd_csv": str(csv)},
        "prediction": {"speed_source": "osd_csv", "speed_max_age_s": .6}})
    source = SpeedSource(cfg)
    assert source.sample_at(1.5) == (0., "osd_csv_causal", 1.)
    assert source.sample_at(2.2) == (10., "osd_csv_causal", 2.)
    for t in (.5, 1.9, 4., math.nan):
        sample = source.sample_at(t)
        assert math.isnan(sample.mps) and sample.source == "unavailable" and sample.key is None


@pytest.mark.parametrize("path", [None, config.LIVE_VEHICLE_CONFIG, SIM / "client_vision.yaml",
                                  SIM / "client_lane.yaml", SIM / "client_carla.yaml"])
def test_live_sample_keeps_its_own_identity_across_updates(path):
    cfg = live.live_config(config.load_config(path), {"speed_kmh": 7.2})
    source = SpeedSource(cfg)
    source.set_carla_speed(7.2, 100)
    first = source.sample_at(0.)
    source.set_carla_speed(0., 101)
    source.set_live_kmh(0.)
    second = source.sample_at(.1)
    assert (first.mps, second.mps) == (2., 0.)
    if config.carla_live_vehicle(cfg["vehicle"]):
        assert (first.source, first.key, second.key) == ("carla_telemetry", 100, 101)
    else:
        assert (first.source, first.key, second.key) == ("live_operator", None, None)


def test_pursuit_uses_the_same_causal_sample_as_prediction(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from ruralav import pipeline
    from test_local_cruise import road_image

    csv = tmp_path / "drive.csv"
    csv.write_text("t_s,speed_kmh\n1,7.2\n2,36\n", encoding="utf8")
    cfg = config.load_config(SIM / "client_vision.yaml", overrides={
        "device": "cpu", "camera": {"auto_horizon": False},
        "speed": {"source": "osd_csv", "osd_csv": str(csv)},
        "prediction": {"speed_source": "osd_csv", "speed_max_age_s": .6},
        "obstacles": {"hazards": {"enabled": False}}, "parallel_motion": False})
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *args: SimpleNamespace(detect=lambda *a, **kw: []))
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_turn_specialist", lambda *args: None)
    mask = np.zeros((240, 320), np.float32)
    mask[130:] = 1.
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *args: SimpleNamespace(
        work_size=(320, 240), predict=lambda image: mask.copy()))
    pipe = pipeline.Pipeline(cfg, "drive.mp4", 640, 480)
    try:
        speeds = []
        update = pipe.steer.update

        def observe(road, speed, t):
            speeds.append(speed)
            return update(road, speed, t)

        monkeypatch.setattr(pipe.steer, "update", observe)
        first = pipe.process(0, 1.5, road_image())
        assert speeds[0] == first.prediction.raw_speed_mps == 2.
        stale = pipe.process(1, 1.8, road_image())
        assert math.isnan(speeds[1]) and stale.prediction.speed_source == "unavailable"
    finally:
        pipe.close()
