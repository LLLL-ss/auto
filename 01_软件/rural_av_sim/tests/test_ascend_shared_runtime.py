"""Replaying one observation must not turn random route choice into a device difference."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import pytest

from ruralav import config, pipeline
from ruralav.perception import hazards
from test_local_cruise import road_image
from test_roaming_modes import _fork
from tools import benchmark_pipeline, compare_camera_cadence
from tools.build_ascend_kit import PIPELINE_WEIGHTS
from tools.compare_camera_profiles import process, profiles


@pytest.fixture
def fork_image(monkeypatch):
    # The two starting states would select opposite free exits in production.
    planner = pipeline.VisualRoaming
    starts = iter((0, 1))

    def new_planner(*args):
        roaming = planner(*args)
        roaming.rng.seed(next(starts))
        return roaming

    pavement = _fork()
    monkeypatch.setattr(pipeline, "VisualRoaming", new_planner)
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *args: SimpleNamespace(
        work_size=(320, 240), predict=lambda image: pavement.copy(),
        submit=lambda image: (pavement.copy(), None), collect=lambda handle: handle))
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *args: SimpleNamespace(
        last_error="", predict=lambda *a: None))

    def detector(*args):
        return SimpleNamespace(detect=lambda *a, **kw: [], reset=lambda: None)

    monkeypatch.setattr(pipeline, "ObstacleDetector", detector)
    monkeypatch.setattr(hazards, "build_hazard_detector", detector)
    return road_image(sides=())


def test_camera_replays_compare_the_same_fork_even_with_different_initial_random_states(fork_image):
    reference = config.load_config("configs/carla_cuda.yaml", overrides={"device": "cpu"})
    modes = dict(profiles(reference, "cpu", 7.2))
    frames = [(i, i * .228, fork_image) for i in range(7)]
    traces = [process(modes[name], Path("fork.mp4"), frames, 7.2)
              for name in ("camera_vehicle", "vehicle_replay")]
    for trace in traces:
        assert trace[-1]["steering_valid"] and abs(trace[-1]["angle_deg"]) > 1.
    assert traces[0] == traces[1]


def test_a_fork_in_an_earlier_scene_cannot_change_a_later_ascend_comparison(monkeypatch, tmp_path, fork_image):
    (tmp_path / "configs").mkdir()
    shutil.copy(benchmark_pipeline.ROOT / "configs/carla_cuda.yaml", tmp_path / "configs")
    for name in PIPELINE_WEIGHTS:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"fixture")
    replay = tmp_path / "replay"
    replay.mkdir()
    ok, jpeg = cv2.imencode(".jpg", fork_image)
    assert ok
    digest = hashlib.sha256(jpeg).hexdigest()
    manifest = []
    for scene in ("a", "b", "c"):
        for i in range(7):
            name = f"{scene}_{i}.jpg"
            (replay / name).write_bytes(jpeg.tobytes())
            manifest.append(dict(frame=name, scene=scene, t_s=i * .228, speed_kmh=7.2, sha256=digest))
    (replay / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    monkeypatch.setattr(benchmark_pipeline, "ROOT", tmp_path)
    trace = benchmark_pipeline.run("configs/vehicle_ascend.yaml", "cpu")["trace"]
    angles = [row["angle_deg"] for row in trace[6::7]]
    assert len(angles) == 3 and abs(angles[0]) > 1.
    assert angles[0] == angles[1] == angles[2]


def test_repeating_identical_timing_profiles_keeps_the_same_fork(monkeypatch, tmp_path, fork_image):
    session = tmp_path / "outputs/carla_check/guic21b_fork"
    rgb = tmp_path / "outputs/carla_check/rgb/live-c21b_fork"
    session.mkdir(parents=True)
    rgb.mkdir(parents=True)
    first = dict(wall=10., received_age_ms=0., gui_ms=0.)
    (session / "frames.jsonl").write_text(json.dumps(first), encoding="utf8")
    # The score needs a transition. It is outside the fork observations.
    lamps = [dict(wall=14., state="Red"), dict(wall=16., state="Green")]
    (session / "lamps.jsonl").write_text("\n".join(map(json.dumps, lamps)), encoding="utf8")
    (rgb / "telemetry.csv").write_text("wall_time,frame,speed_kmh\n10,1,7.2\n19,40,7.2\n", encoding="utf8")
    ok, jpeg = cv2.imencode(".jpg", fork_image)
    assert ok
    for i in range(1, 9):
        (rgb / f"{i:010d}.jpg").write_bytes(jpeg.tobytes())
    monkeypatch.setattr(compare_camera_cadence, "ROOT", tmp_path)
    reference = config.load_config("configs/carla_cuda.yaml", overrides={"device": "cpu"})
    cfg = dict(profiles(reference, "cpu", 7.2))["camera_vehicle"]
    pipe = pipeline.Pipeline(cfg, "fork-camera", 640, 480)
    try:
        report = compare_camera_cadence.replay(pipe, "fork", 0., {key: [10.] for key in "abc"})
    finally:
        pipe.close()
    last = [value["trace"][-1] for value in report.values()]
    assert last[0]["advice"] == "SLOW"
    assert last[0] == last[1] == last[2]
