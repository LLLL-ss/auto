"""Package offline model and camera-pipeline comparisons without a vehicle link.

Pass --replay-dir to reuse an extracted simulation replay instead of the local
historical recordings. Its manifest.json is a list of objects with frame (local
640x480 JPEG or PNG name), scene, t_s (relative seconds), speed_kmh (or null),
and sha256 (hex digest of that file). Only include authorized synthetic captures.
"""
from __future__ import annotations

import argparse
import csv
from bisect import bisect_left
import json
import hashlib
import math
from pathlib import Path
import re
import zipfile

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SEG = "models/segformer-b0-finetuned-cityscapes-1024-1024"
WEIGHTS = ("models/yolo/yolo26m.pt", "models/yolo/hazard_yolo26s_terrabig3ft_20261117.pt",
           "models/metric3d/metric_depth_vit_small_800k.pth", f"{SEG}/config.json",
           f"{SEG}/preprocessor_config.json", f"{SEG}/pytorch_model.bin")
REFINER = "models/segformer-b2-finetuned-cityscapes-1024-1024"
PIPELINE_WEIGHTS = (*WEIGHTS[:3], WEIGHTS[-1], f"{REFINER}/pytorch_model.bin")
FILES = (
    "tools/benchmark_pipeline.py", "configs/carla_town10hd_opt_calibration.yaml",
    *(f"{REFINER}/{name}" for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin", "README.md")),
    *(f"ruralav/{name}.py" for name in (
        "pipeline", "speed", "osd", "frontend_process", "selfcalib/__init__", "selfcalib/store",
        "selfcalib/egomotion", "selfcalib/tracks",
        "geometry/__init__", "geometry/camera", "geometry/calibration", "geometry/horizon", "geometry/poly")),
    *(f"ruralav/planning/{name}.py" for name in (
        "advisory", "anchored_guidance", "braking", "camera_decision", "corridor_steering", "geometric_reasoning", "guidance_selection",
        "local_cruise", "marked_lane", "observation", "paired_support", "prediction", "reference_filter",
        "road_guidance", "road_preview", "roaming", "steering_wheel", "steering", "verge_confidence", "visual_stop")),
    *(f"ruralav/perception/{name}.py" for name in (
        "approach_path", "autoware_color", "centerline", "detection_trace", "display_centerline", "display_mask",
        "lamp_surface", "signal_reference", "local_lane", "cover_geometry", "pavement_patch",
        "motion", "passing", "person_review", "preview_verge", "quality", "range_tracking", "ranging",
        "reference_offset", "road_extract", "road_loss", "road_motion", "road_profile",
        "shadow", "side_opening", "surface", "surface_evidence",
        "traffic_light", "turn_geometry", "verge_fit", "visible_verge", "wiper", "zebra")),
    "tools/benchmark_perception.py", "ruralav/__init__.py", "ruralav/config.py", "ruralav/types.py",
    "ruralav/vehicle/__init__.py", "ruralav/vehicle/protocol.py", "configs/bytetrack_occlusion.yaml",
    "configs/cloud_ascend.yaml", "configs/vehicle_ascend.yaml", "configs/carla_cuda.yaml",
    "ruralav/planning/__init__.py", "ruralav/planning/corridor_display.py",
    "ruralav/planning/driving_tip.py", "ruralav/planning/turn_wording.py",
    *(f"ruralav/perception/{name}.py" for name in (
        "__init__", "inference", "segmentation", "metric_depth", "obstacles", "hazards",
        "occlusion", "occlusion_support", "track_width", "background_shift", "classification")),
    "third_party/Metric3D/mono/model/backbones/ViT_DINO_reg.py",
    "third_party/Metric3D/mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py",
    "third_party/Metric3D/LICENSE", "third_party/Metric3D/DINOv2-LICENSE", f"{SEG}/README.md",
    *WEIGHTS,
)
EXAMPLES = ("outputs/carla_check/rgb/live-c21b_light9/0000004395.jpg",
            "outputs/carla_check/rgb/live-c21b_light9/0000004453.jpg",
            "outputs/carla_check/rgb/live-c21b_light10/0000055953.jpg")

README = """# 昇腾 910B2 离线验证

仅限项目内部验证。含本地模型权重，请按各自授权使用。无底盘连接模块。
在解压目录执行以下命令。先用同一环境中的 npu-smi、torch、torch_npu 确认可见卡。
依赖由目标机提供，避免直接升级厂商 PyTorch。不要把本机 CUDA 环境复制到 ARM 设备。
以下路径适用于本次云机。其他机器请按实际 CANN 路径和 Python 环境调整。

    sha256sum -c SHA256SUMS
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export PYTHONPATH=/root/av_v2_deps:$PWD/deps:${{PYTHONPATH:-}}
    export PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR=$PWD/.yolo HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    npu-smi info
    python -c "import lap; print(lap.__version__)"
    python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch_npu.npu.device_count())"
    python tools/benchmark_perception.py --config configs/cloud_ascend.yaml --device npu:0 --out results/npu0{perception_reference} --repeats 4 {examples}
    python tools/benchmark_pipeline.py --config configs/cloud_ascend.yaml --device npu:0 --out results/pipeline0.json{pipeline_reference}

车端离线开发板可改用 configs/vehicle_ascend.yaml。先跑单卡，第二卡独立进程改用 npu:1 与不同输出文件。
如仅验证解压是否完整，可显式改用 --device cpu 和 --out results/cpu。
四模型基准用三张图。完整回放启用 B2 复核，使用 {scenes} 段模拟画面共 {frames} 帧、相对时刻和速度。
按每个场景重置状态，用统一的仿真标定，仅计 Pipeline.process 耗时。结果见 results/*.json。
comparison 中的差异列表按帧名定位，转角只统计双方均有角度的帧。相同输出不能证明识别正确或实车安全。

本次 Linux ARM64 使用 Python 3.9.2、torch 2.1.0、torchvision 0.16.0、torch-npu 2.1.0.post8。
还需 numpy 1.26、OpenCV 4、PyYAML、scipy、Pillow、einops、transformers 4.41.2、safetensors、ultralytics 8.4.199。
本次在已配置的云机 Python 环境外加 lap 0.5.12。新环境若缺少该模块，可执行 python -m pip install --target ./deps --no-deps lap==0.5.12。
权重仅从此包加载，YOLO 及相关依赖请遵守 Ultralytics 许可。只加载可信来源的权重。
"""


def default_config():
    # Never serialize the merged config, which may contain operator settings.
    config = yaml.safe_load((ROOT/"configs/default.yaml").read_text(encoding="utf8"))
    config["vehicle"]["enabled"] = False
    config["vehicle"]["transport"].update(dry_run=True, host="127.0.0.1", control_api_host="")
    config["live"].update(active=False, source=0)
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode("utf8")


def replay_frames(files):
    """Only export synthetic RGB, relative timestamps and observed camera-session speed."""
    frames = []
    base = ROOT/"outputs/carla_check"
    for scene, start, length in (("light9", 86, 42), ("light_pairG", 70, 12),
                                 ("light_pairH", 0, 36), ("walk3", 45, 14),
                                 ("lead3", 42, 14), ("right5", 144, 14)):
        rgb = base/"rgb"/f"live-c21b_{scene}"
        ids = sorted(int(p.stem) for p in rgb.glob("*.jpg") if p.stem.isdigit())
        with (rgb/"telemetry.csv").open(encoding="utf-8-sig", newline="") as stream:
            samples = list(csv.DictReader(stream))
        stamps = [float(r["wall_time"]) for r in samples]
        numbers = [int(r["frame"]) for r in samples]
        rows = (base/f"guic21b_{scene}"/"frames.jsonl").read_text(encoding="utf8").splitlines()
        previous = -1
        if len(rows) < start+length:
            raise ValueError(f"Short recording: {scene}")
        for i, row in enumerate(map(json.loads, rows[start:start+length])):
            if not i:
                t0 = row["video_s"]
            stamp = row["wall"] - (row["received_age_ms"] + row["gui_ms"])/1000.
            projected = float(np.interp(stamp, stamps, numbers))
            pos = bisect_left(ids, projected)
            idx = min(ids[max(0, pos-1):pos+1], key=lambda n: abs(n-projected))
            if idx <= previous or abs(idx-projected) > 6 or not stamps[0] <= stamp <= stamps[-1]:
                raise ValueError(f"Ambiguous {scene} frame {idx}")
            name = f"{scene}_{idx}.jpg"
            files["replay/"+name] = rgb/f"{idx:010d}.jpg"
            speed = row["prediction_raw_speed_mps"]
            frames.append(dict(frame=name, scene=scene, t_s=row["video_s"]-t0,
                               speed_kmh=None if speed is None else speed*3.6))
            previous = idx
    return frames


def validate_pipeline_reference(report, manifest, hashes):
    frames = [row["frame"] for row in json.loads(manifest)]
    if (not frames or report["device"] != "cuda" or report["frames"] != len(frames)
            or report["manifest"] != hashlib.sha256(manifest).hexdigest()
            or report["models"] != {name: hashes[name] for name in PIPELINE_WEIGHTS}
            or [row["frame"] for row in report["trace"]] != frames):
        raise ValueError("Rebuild the pipeline reference with the same replay and five weights")


def selected_replay(directory: Path, files: dict) -> list:
    """Reuse an extracted simulation replay. Never export a whole capture directory."""
    import cv2

    manifest = directory/"manifest.json"
    if manifest.resolve().parent != directory:
        raise ValueError("External replay manifest")
    rows = json.loads(manifest.read_bytes())
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("At least three simulated frames are required")
    previous_scene, previous_t = None, None
    names = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"frame", "scene", "t_s", "speed_kmh", "sha256"}:
            raise ValueError("Expected only frame, scene, t_s, speed_kmh and sha256")
        name, scene, t, speed = row["frame"], row["scene"], row["t_s"], row["speed_kmh"]
        if (not isinstance(name, str) or not re.fullmatch(r"[\w.-]+\.(jpg|png)", name)
                or name.casefold() in names or not isinstance(scene, str) or not re.fullmatch(r"[\w.-]+", scene)):
            raise ValueError("Expected unique local JPEG or PNG names and simple scene identifiers")
        if (type(t) not in (int, float) or not math.isfinite(t) or t < 0
                or (previous_scene == scene and t <= previous_t)
                or (speed is not None and (type(speed) not in (int, float) or not math.isfinite(speed) or speed < 0))):
            raise ValueError(f"Invalid replay timing or speed for {name}")
        path = (directory/name).resolve()
        if path.parent != directory or not path.is_file():
            raise ValueError(f"Missing or external image: {name}")
        data = path.read_bytes()
        header = b"\x89PNG\r\n\x1a\n" if name.endswith(".png") else b"\xff\xd8"
        if not data.startswith(header) or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected replay image or digest: {name}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (480, 640, 3):
            raise ValueError(f"Expected CARLA 640x480 BGR image: {name}")
        names.add(name.casefold())
        files["replay/"+name] = path
        previous_scene, previous_t = scene, t
    for i, row in enumerate((rows[0], rows[len(rows)//2], rows[-1]), 1):
        files[f"frames/{i:02d}{Path(row['frame']).suffix}"] = files["replay/"+row["frame"]]
    return rows


def build(out: Path, pipeline_reference: Path | None = None, *, replay_dir: Path | None = None):
    base = ROOT/"outputs/carla_shadow"
    files = {name: ROOT/name for name in FILES}
    if replay_dir is None:
        files.update({f"frames/{i:02d}.jpg": ROOT/name for i, name in enumerate(EXAMPLES, 1)})
        frames = replay_frames(files)
        for suffix in (".json", ".npz"):
            files["reference/cuda"+suffix] = base/("cuda"+suffix)
    else:
        replay_dir = replay_dir.resolve()
        frames = selected_replay(replay_dir, files)
    for name, path in files.items():
        allowed = replay_dir if replay_dir and name.startswith(("frames/", "replay/")) else ROOT
        if not path.resolve().is_relative_to(allowed) or not path.is_file():
            raise ValueError(f"Missing or external file: {path}")
    hashes = {}
    # Keep the exact source and config bytes we hash, even during live edits.
    # Stream the large, immutable model files without holding them all in RAM.
    snapshot = {}
    for name, path in files.items():
        if path.suffix in {".py", ".yaml", ".json", ".md"}:
            snapshot[name] = path.read_bytes()
            hashes[name] = hashlib.sha256(snapshot[name]).hexdigest()
            continue
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1024*1024), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    if replay_dir is None:
        with np.load(files["reference/cuda.npz"], allow_pickle=False) as ref:
            if (list(ref["inputs"]) != [hashes[f"frames/{i:02d}.jpg"] for i in range(1, 4)]
                    or list(ref["models"]) != [hashes[name] for name in WEIGHTS]):
                raise ValueError("Rebuild the CUDA reference with the same three images and weights first")
    for row in frames:
        row["sha256"] = hashes["replay/"+row["frame"]]
    manifest = json.dumps(frames, indent=2, allow_nan=False).encode()
    extra = {"configs/default.yaml": default_config(), "replay/manifest.json": manifest}
    option = ""
    if pipeline_reference:
        reference = pipeline_reference.read_bytes()
        validate_pipeline_reference(json.loads(reference), manifest, hashes)
        extra["reference/pipeline_cuda.json"] = reference
        option = " --reference reference/pipeline_cuda.json"
    extra["README.md"] = README.format(
        pipeline_reference=option, perception_reference="" if replay_dir else " --reference reference/cuda.npz",
        examples=" ".join(sorted(name for name in files if name.startswith("frames/"))),
        frames=len(frames), scenes=len({row["scene"] for row in frames})).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "x") as kit:
        for name, path in files.items():
            if name in snapshot:
                kit.writestr(name, snapshot[name])
            else:
                kit.write(path, name)
        for name, content in extra.items():
            hashes[name] = hashlib.sha256(content).hexdigest()
            kit.writestr(name, content)
        kit.writestr("SHA256SUMS", "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())))
    print(f"{out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New private ZIP archive, no overwrite")
    parser.add_argument("--pipeline-reference", type=Path, help="Include a verified CUDA pipeline report")
    parser.add_argument("--replay-dir", type=Path, help="Explicit synthetic replay directory with manifest.json "
                        "and at least three 640x480 JPGs or PNGs. Omits the historical CUDA perception reference.")
    args = parser.parse_args()
    build(args.output, args.pipeline_reference, replay_dir=args.replay_dir)
