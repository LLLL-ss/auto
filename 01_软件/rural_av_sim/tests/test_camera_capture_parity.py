"""Compare full camera decisions on the original exposures, including starts and stops."""
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np
import pytest

from ruralav import config, pipeline
from ruralav.speed import SpeedSource
from ruralav.types import (Advisory, FrameResult, Obstacle, PredictionOutput, RoadGeometry,
                           RoadGuidanceOutput, SteeringOutput, TrafficLamp, TrafficSignal, VehicleTurn)
from tools import benchmark_pipeline as bench
from tools import build_ascend_kit as kit
from tools import compare_camera_profiles as audit


@pytest.fixture
def capture(tmp_path):
    session = tmp_path / "原始帧"
    folder = session / "inputs"
    folder.mkdir(parents=True)
    rows = []
    for i, (t, speed) in enumerate(zip((20.1, 20.21, 20.57, 20.68), (0., .5, 1.5, 0.)), 7):
        image = np.full((480, 640, 3), i, np.uint8)
        ok, data = cv2.imencode(".png", image)
        assert ok
        (folder / f"{i}.png").write_bytes(data.tobytes())
        # Never replay these prior decisions or their annotations into another profile.
        rows.append(dict(frame=i, video_s=t, prediction_raw_speed_mps=speed,
                         prediction_speed_mps=100, state="STOP", signal={"state": "red"}, brake=200))
    (session / "frames.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    return session, rows


def test_capture_preserves_original_time_gaps_ego_speed_and_rgb(capture):
    session, _ = capture
    frames, speeds = audit.read_session(session, None, 2, 2)
    assert [(n, t, int(image[0, 0, 0])) for n, t, image in frames] == [(7, 20.1, 7), (9, 20.57, 9)]
    assert speeds == [0., 5.4]
    assert audit.read_session(session, 8, 3, 1)[1] == [1.8, 5.4, 0.]
    with pytest.raises(ValueError, match="Short recording"):
        audit.read_session(session, 8, 4, 1)


@pytest.mark.parametrize("defect", ["duplicate", "missing", "clock", "no_speed", "nan", "negative", "bool", "png"])
def test_unpaired_or_invalid_capture_does_not_fall_back_to_an_assumed_speed(capture, defect):
    session, rows = capture
    if defect == "duplicate":
        rows[1]["frame"] = rows[0]["frame"]
    elif defect == "missing":
        del rows[1]
    elif defect == "clock":
        rows[1]["video_s"] = rows[0]["video_s"]
    elif defect == "png":
        (session / "inputs/8.png").write_bytes(b"not an image")
    else:
        rows[1]["prediction_raw_speed_mps"] = {
            "no_speed": None, "nan": float("nan"), "negative": -1., "bool": False,
        }[defect]
    (session / "frames.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    with pytest.raises(ValueError):
        audit.read_session(session, 7, 4, 1)


def _result(i, t):
    return FrameResult(i, t, RoadGeometry(), SteeringOutput(), steering_wheel_turn=VehicleTurn(),
                       signal=TrafficSignal(), advisory=Advisory("WAIT"), road_guidance=RoadGuidanceOutput(),
                       timing_ms={"refinement_attempted": 0, "pipeline": 1.})


def test_all_profiles_consume_one_current_speed_per_exposure_without_sharing_state(capture, monkeypatch):
    session, rows = capture
    frames, speeds = audit.read_session(session, 7, 4, 1)
    observed = []

    def new_pipe(cfg, name, width, height):
        speed = SpeedSource(cfg, name)

        def process(i, t, image):
            sample = speed.sample_at(t)
            observed.append(sample)
            assert t == rows[i]["video_s"] and np.all(image == i + 7)
            image[:] = 255  # a consumer must never change the next profile's input
            return replace(_result(i, t), prediction=PredictionOutput(raw_speed_mps=sample.mps))

        return SimpleNamespace(roaming=None, speed=speed, metric_depth=None, process=process,
                               reset=lambda: None, close=lambda: None)

    monkeypatch.setattr(pipeline, "Pipeline", new_pipe)
    outputs = {}
    for name, cfg in audit.profiles(config.load_config(), "cpu", 12., include_presets=True):
        observed.clear()
        outputs[name] = audit.process(cfg, session, frames, 12., speeds=speeds)
        assert [s.mps for s in observed] == [0., .5, 1.5, 0.]
        if not cfg["live"]["active"]:
            assert all(s.source == "osd_csv_causal" for s in observed)
            assert [s.key for s in observed] == [row["video_s"] for row in rows]
        elif config.carla_live_vehicle(cfg["vehicle"]):
            assert all(s.source == "carla_telemetry" for s in observed)
            assert [s.key for s in observed] == [row["frame"] for row in rows]
        else:
            assert all(s.source == "live_operator" for s in observed)
    assert len(outputs) == 11 and all(t == outputs["recording"] for t in outputs.values())


def test_same_wait_cannot_mask_different_signal_latches_or_obstacle_review():
    cfg = config.load_config()
    out = _result(7, 0.)
    out.advisory.decision = SimpleNamespace(initial_state="WAIT", initial_reason="signal", constraints=("road",),
                                            signal_pending=True, waiting_for_green=True)
    out.signal.lamps = [TrafficLamp((4, 3, 10, 14), .9, "red", relevant=True)]
    out.obstacles = [Obstacle(423, "object", .8, (8., 20., 15., 24.), in_corridor=True, clear_kind="pending")]
    out.advisory.blocker_index = 0

    def report():
        row = bench.trace_frame(7, out, cfg)
        return dict(manifest="same", models={}, trace=[json.loads(json.dumps(row, allow_nan=False))])

    original = report()
    out.obstacles[0].track_id = 6
    assert audit.matches_reference(bench.compare(original, report()))
    out.advisory.decision.waiting_for_green = False
    out.obstacles[0].clear_kind = "low"
    out.signal.lamps[0].relevant = False
    differences = bench.compare(original, report())
    assert differences["advice_differences"] == differences["light_differences"] == []
    for key in ("decision", "lamps", "obstacle_evidence"):
        assert differences[key + "_differences"] == [7]
    assert not audit.matches_reference(differences)


def test_packaged_lossless_capture_is_byte_identical_and_omits_local_logs(capture, tmp_path, monkeypatch):
    session, rows = capture
    inputs = session / "inputs"
    manifest = []
    for row in rows:
        file = inputs / f"{row['frame']}.png"
        manifest.append(dict(frame=file.name, scene="start", t_s=row["video_s"] - rows[0]["video_s"],
                             speed_kmh=row["prediction_raw_speed_mps"] * 3.6,
                             sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    (inputs / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    (inputs / "private.json").write_text("private", encoding="utf8")
    monkeypatch.setattr(kit, "FILES", ("tools/benchmark_pipeline.py",))
    archive = tmp_path / "kit.zip"
    kit.build(archive, replay_dir=inputs)
    with zipfile.ZipFile(archive) as bundle:
        assert json.loads(bundle.read("replay/manifest.json")) == manifest
        assert b"frames/01.png frames/02.png frames/03.png" in bundle.read("README.md")
        assert bundle.read("frames/02.png") == (inputs / "9.png").read_bytes()
        assert not any(name.endswith((".jsonl", ".jpg", "private.json")) for name in bundle.namelist())


def test_both_replays_require_hazard_and_secondary_models():
    for component in ("hazards", "refiner", "metric_depth", "detector", "marked_lane"):
        pipe = SimpleNamespace(device="npu:0", hazards=True, refiner=True, metric_depth=True,
                               detector=True, marked_lane=True)
        setattr(pipe, component, None)
        with pytest.raises(RuntimeError, match="both detectors"):
            bench.require_camera_models(pipe, {}, 640, 480)
