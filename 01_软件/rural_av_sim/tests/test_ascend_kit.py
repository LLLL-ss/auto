import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import cv2
import numpy as np
import pytest
import yaml

from tools.benchmark_pipeline import compare
from tools.build_ascend_kit import FILES, default_config, EXAMPLES


def test_offline_kit_imports_camera_pipeline_without_the_source_tree(tmp_path):
    """A local checkout on sys.path must not hide a missing module in the ZIP."""
    source = Path(__file__).resolve().parents[1]
    for name in FILES:
        if name.endswith((".py", ".yaml")):
            target = tmp_path/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/name, target)
    (tmp_path/"configs/default.yaml").write_bytes(default_config())
    env = dict(os.environ, RURALAV_RESOURCE_DIR=str(tmp_path), YOLO_OFFLINE="true",
               YOLO_AUTOINSTALL="false", HF_HUB_OFFLINE="1")
    result = subprocess.run([sys.executable, "-B", "-c", """
import sys
from pathlib import Path
from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.perception.traffic_light import TrafficLightRecognizer
cfg = load_config('configs/vehicle_ascend.yaml')
assert Path(sys.modules[Pipeline.__module__].__file__).resolve().is_relative_to(Path.cwd())
assert TrafficLightRecognizer(cfg, 640, 480).autoware_color is not None
assert not cfg['vehicle']['enabled'] and cfg['vehicle']['transport']['dry_run']
"""], cwd=tmp_path, env={k: v for k, v in env.items() if k != "PYTHONPATH"},
                            capture_output=True, text=True, errors="replace", timeout=180)
    assert result.returncode == 0, result.stderr


def test_kit_uses_only_offline_inputs_and_no_saved_vehicle_settings():
    assert len(EXAMPLES) == 3
    assert all(str(src).startswith("outputs/carla_check/rgb/live-") for src in EXAMPLES)
    assert not any("adjustment" in f or "live_" in f or "telemetry" in f or f.startswith("outputs/")
                   for f in FILES)
    assert all(not Path(f).is_absolute() and ".." not in Path(f).parts for f in FILES)
    assert not any(f.endswith(("/link.py", "/transport.py", "/controller.py")) for f in FILES)
    cfg = yaml.safe_load(default_config())
    assert cfg["vehicle"]["enabled"] is False and cfg["vehicle"]["transport"]["dry_run"] is True
    assert cfg["vehicle"]["transport"]["host"] == "127.0.0.1"
    assert cfg["live"]["source"] == 0
    assert cfg["segmentation"]["backend"] == "segformer"


def _replay(directory):
    directory.mkdir()
    rows = []
    for i in range(3):
        frame = f"town01_{i}.jpg"
        ok, data = cv2.imencode(".jpg", np.full((480, 640, 3), 10*i, np.uint8))
        assert ok
        (directory/frame).write_bytes(data.tobytes())
        rows.append(dict(frame=frame, scene="town01", t_s=.2*i, speed_kmh=i*3.,
                         sha256=hashlib.sha256(data).hexdigest()))
    (directory/"manifest.json").write_text(json.dumps(rows), encoding="utf8")
    return rows


def test_pack_selected_replay_without_historical_recordings_or_cuda(monkeypatch, tmp_path):
    from tools import build_ascend_kit as kit

    replay = tmp_path/"replay"
    rows = _replay(replay)
    (replay/"operator.json").write_text("not for export", encoding="utf8")
    # Avoid duplicating hundreds of megabytes of local weights in a unit test.
    monkeypatch.setattr(kit, "FILES", ("tools/benchmark_pipeline.py",))
    archive = tmp_path/"offline.zip"
    kit.build(archive, replay_dir=replay)
    with zipfile.ZipFile(archive) as files:
        assert json.loads(files.read("replay/manifest.json")) == rows
        assert not any("operator.json" in name or name.startswith("reference/") for name in files.namelist())
        assert b"--reference" not in files.read("README.md")
        for i, row in enumerate(rows, 1):
            data = files.read("replay/"+row["frame"])
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
            assert files.read(f"frames/{i:02d}.jpg") == data
        for line in files.read("SHA256SUMS").decode().splitlines():
            sha, name = line.split("  ", 1)
            assert sha == hashlib.sha256(files.read(name)).hexdigest()


def test_kit_checksums_cover_packaged_source_during_a_concurrent_edit(monkeypatch, tmp_path):
    from tools import build_ascend_kit as kit

    replay = tmp_path/"replay"
    _replay(replay)
    script = tmp_path/"example.py"
    script.write_bytes(b"version = 1")
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    monkeypatch.setattr(kit, "FILES", (script.name,))

    def edit_during_build():
        script.write_bytes(b"version = 2")
        return b"{}"

    monkeypatch.setattr(kit, "default_config", edit_during_build)
    archive = tmp_path/"changing.zip"
    kit.build(archive, replay_dir=replay)
    with zipfile.ZipFile(archive) as files:
        expected = hashlib.sha256(files.read(script.name)).hexdigest()
        assert f"{expected}  {script.name}" in files.read("SHA256SUMS").decode().splitlines()


def test_original_kit_still_requires_and_checks_the_cuda_reference(monkeypatch, tmp_path):
    from tools import build_ascend_kit as kit

    replay = tmp_path/"replay"
    rows = _replay(replay)
    base = tmp_path/"outputs/carla_shadow"
    base.mkdir(parents=True)
    (base/"cuda.json").write_text("{}", encoding="utf8")
    (tmp_path/"weight.bin").write_bytes(b"example")
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    monkeypatch.setattr(kit, "FILES", ("weight.bin",))
    monkeypatch.setattr(kit, "WEIGHTS", ("weight.bin",))
    monkeypatch.setattr(kit, "EXAMPLES", [replay/row["frame"] for row in rows])
    monkeypatch.setattr(kit, "default_config", lambda: b"{}")

    def recorded_frames(files):
        files.update({"replay/"+row["frame"]: replay/row["frame"] for row in rows})
        return rows

    monkeypatch.setattr(kit, "replay_frames", recorded_frames)
    archive = tmp_path/"legacy.zip"
    for model in (b"mismatch", b"example"):
        np.savez(base/"cuda.npz", inputs=[row["sha256"] for row in rows],
                 models=[hashlib.sha256(model).hexdigest()])
        if model == b"mismatch":
            with pytest.raises(ValueError, match="CUDA reference"):
                kit.build(archive)
        else:
            kit.build(archive)
    with zipfile.ZipFile(archive) as files:
        assert files.read("reference/cuda.npz") == (base/"cuda.npz").read_bytes()
        assert b"--reference reference/cuda.npz" in files.read("README.md")


@pytest.mark.parametrize("defect", ["outside", "stale_hash", "repeat", "clock", "invalid_speed", "metadata"])
def test_custom_replay_rejects_unsafe_or_unpaired_inputs(tmp_path, defect):
    from tools import build_ascend_kit as kit

    replay = tmp_path/"replay"
    rows = _replay(replay)
    if defect == "outside":
        shutil.copyfile(replay/rows[1]["frame"], tmp_path/"private.jpg")
        rows[1]["frame"] = "../private.jpg"
    elif defect == "stale_hash":
        rows[1]["sha256"] = "0"*64
    elif defect == "repeat":
        rows[1].update(frame=rows[0]["frame"], sha256=rows[0]["sha256"])
    elif defect == "clock":
        rows[1]["t_s"] = rows[0]["t_s"]
    elif defect == "invalid_speed":
        rows[1]["speed_kmh"] = float("nan")
    elif defect == "metadata":
        rows[1]["operator"] = "not for export"
    (replay/"manifest.json").write_text(json.dumps(rows), encoding="utf8")
    archive = tmp_path/"bad.zip"
    with pytest.raises(ValueError):
        kit.build(archive, replay_dir=replay)
    assert not archive.exists()


def _trace():
    first = dict(frame="a.jpg", light="red", advice="WAIT", objects=["car"],
                 steering_valid=False, guidance=False, angle_deg=None)
    second = dict(first, frame="b.jpg", steering_valid=True, guidance=True, angle_deg=-4.)
    return dict(device="cuda", manifest="abc", models={"road": "1"}, frames=2, trace=[first, second])


@pytest.mark.parametrize("field", ["manifest", "models", "order", "empty"])
def test_pipeline_comparison_rejects_different_inputs(field):
    ref, candidate = _trace(), _trace()
    if field == "order":
        candidate["trace"].reverse()
    elif field == "empty":
        candidate["trace"] = ref["trace"] = []
    else:
        candidate[field] = "changed"
    with pytest.raises(ValueError):
        compare(ref, candidate)


def test_pipeline_comparison_reports_each_frame_and_only_common_angles():
    ref, candidate = _trace(), _trace()
    candidate["trace"][0].update(steering_valid=True, angle_deg=12., guidance=True, objects=[])
    candidate["trace"][1].update(light="green", advice="CRUISE", angle_deg=-4.125)
    assert compare(ref, candidate) == {
        "light_differences": ["b.jpg"], "advice_differences": ["b.jpg"],
        "guidance_differences": ["a.jpg"], "steering_valid_differences": ["a.jpg"],
        "objects_differences": ["a.jpg"], "common_angles": 1, "max_angle_delta_deg": .125,
    }


def test_kit_checks_pipeline_reference_against_the_packaged_manifest_and_five_weights():
    from tools.build_ascend_kit import PIPELINE_WEIGHTS, validate_pipeline_reference
    assert len(PIPELINE_WEIGHTS) == 5 and set(PIPELINE_WEIGHTS).issubset(FILES)
    report = _trace()
    manifest = json.dumps([dict(frame=row["frame"]) for row in report["trace"]]).encode()
    weights = {name: str(i) for i, name in enumerate(PIPELINE_WEIGHTS)}
    report.update(manifest=hashlib.sha256(manifest).hexdigest(), models=weights)
    validate_pipeline_reference(report, manifest, weights)
    for key, value in (("manifest", "different"), ("models", {"road": "bad"}),
                       ("trace", report["trace"][::-1]), ("frames", 1), ("device", "cpu")):
        with pytest.raises(ValueError):
            validate_pipeline_reference({**report, key: value}, manifest, weights)

