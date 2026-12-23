"""Compare the road-segmentation backends on the same ordered CARLA RGB frames.

The report contains engineering coverage and timing metrics. It does not calculate
labeled segmentation accuracy because CARLA semantic ground-truth masks are not
part of the RGB capture set.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
DEFAULT_CONFIG = ROOT / "09_模拟软件" / "CARLA" / "client_carla.yaml"
DEFAULT_INPUT = PROJECT / "outputs" / "carla_check" / "rgb"
DEFAULT_OUTPUT = PROJECT / "outputs" / "carla_segmentation_compare"
BACKENDS = ("twinlitenet", "segformer")
NEAR_SUPPORT_THRESHOLD = 0.15

sys.path.insert(0, str(PROJECT))
import ruralav  # noqa: E402,F401
from ruralav.config import load_config  # noqa: E402
from ruralav.geometry.calibration import build_camera, load_calibration  # noqa: E402
from ruralav.perception.road_extract import RoadExtractor  # noqa: E402
from ruralav.perception.segmentation import build_segmenter, work_size_for  # noqa: E402


@dataclass(frozen=True)
class DecodedFrame:
    number: int
    path: Path
    image: np.ndarray | None
    error: str | None = None


def numbered_images(directory: str | Path) -> list[Path]:
    """Return numbered JPEGs in frame-number order."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"RGB 帧目录不存在：{directory}")
    paths = [path for path in directory.iterdir()
             if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"} and path.stem.isdigit()]
    return sorted(paths, key=lambda path: (int(path.stem), path.name.lower()))


def decode_image(path: str | Path) -> tuple[np.ndarray | None, str | None]:
    """Decode an image without relying on the Windows ANSI path encoding."""
    path = Path(path)
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None, "read_error"
    if encoded.size == 0:
        return None, "decode_error"
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        return None, "decode_error"
    return image, None


def iter_decoded_frames(paths: list[Path]):
    """Yield every source frame, retaining corrupt-frame positions in the sequence."""
    for path in paths:
        image, error = decode_image(path)
        yield DecodedFrame(int(path.stem), path, image, error)


def near_support_ratio(probability: np.ndarray, threshold: float) -> float:
    """Fraction of the central near-field image band supported by road probability."""
    height, width = probability.shape
    x0, x1 = int(0.20 * width), max(int(0.80 * width), 1)
    y0, y1 = int(0.82 * height), max(int(0.96 * height), 1)
    band = probability[y0:y1, x0:x1]
    if band.size == 0:
        return 0.0
    return float(np.mean(band >= threshold))


def analyze_probability(probability: np.ndarray, extractor: RoadExtractor, horizon_v: float,
                        threshold: float, frame_number: int, frame_path: str,
                        segmentation_ms: float, sample_index: int | None = None) -> dict:
    extraction_start = time.perf_counter()
    scan = extractor.extract(probability, horizon_v)
    extraction_ms = (time.perf_counter() - extraction_start) * 1000.0
    return {
        "frame_number": int(frame_number),
        "sample_index": int(frame_number if sample_index is None else sample_index),
        "frame_path": str(frame_path),
        "decode_status": "ok",
        "scan_ok": bool(scan.ok),
        "scan_reason": scan.reason,
        "n_rows": int(scan.n_rows),
        "seg_prob": float(scan.seg_prob),
        "near_support_ratio": near_support_ratio(probability, threshold),
        "segmentation_ms": float(segmentation_ms),
        "extraction_ms": float(extraction_ms),
    }


def failed_frame_record(frame: DecodedFrame, sample_index: int | None = None) -> dict:
    return {
        "frame_number": frame.number,
        "sample_index": int(frame.number if sample_index is None else sample_index),
        "frame_path": str(frame.path),
        "decode_status": frame.error or "decode_error",
        "scan_ok": None,
        "scan_reason": "",
        "n_rows": 0,
        "seg_prob": None,
        "near_support_ratio": None,
        "segmentation_ms": None,
        "extraction_ms": None,
    }


def _timing_summary(records: list[dict], key: str) -> dict:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    if not values:
        return {"mean_ms": None, "p95_ms": None}
    return {"mean_ms": float(np.mean(values)), "p95_ms": float(np.percentile(values, 95))}


def summarize_backend(records: list[dict], scan_rows: int) -> dict:
    decoded = [record for record in records if record.get("decode_status") == "ok"]
    scans = [record for record in decoded if record.get("scan_ok") is not None]
    successes = sum(bool(record["scan_ok"]) for record in scans)
    supported = [record for record in decoded
                 if record.get("near_support_ratio") is not None
                 and float(record["near_support_ratio"]) >= NEAR_SUPPORT_THRESHOLD]
    adjacent = [(first, second) for first, second in zip(records, records[1:])
                if first.get("decode_status") == second.get("decode_status") == "ok"
                and second.get("sample_index", second["frame_number"])
                == first.get("sample_index", first["frame_number"]) + 1]
    supported_pairs = sum(
        float(first["near_support_ratio"]) >= NEAR_SUPPORT_THRESHOLD
        and float(second["near_support_ratio"]) >= NEAR_SUPPORT_THRESHOLD
        for first, second in adjacent
        if first.get("near_support_ratio") is not None and second.get("near_support_ratio") is not None
    )
    valid_support_pairs = sum(
        first.get("near_support_ratio") is not None and second.get("near_support_ratio") is not None
        for first, second in adjacent
    )
    near_values = [float(record["near_support_ratio"]) for record in decoded
                   if record.get("near_support_ratio") is not None]
    row_coverage = [min(max(float(record.get("n_rows", 0)) / max(scan_rows, 1), 0.0), 1.0)
                    for record in decoded]
    denominator = len(scans)
    return {
        "frame_count": len(records),
        "decode_error_count": sum(record.get("decode_status") != "ok" for record in records),
        "decoded_frame_count": len(decoded),
        "road_extraction_success_count": successes,
        "road_extraction_success_rate": successes / denominator if denominator else None,
        "road_loss_ratio": (denominator - successes) / denominator if denominator else None,
        "mean_scan_row_coverage": float(np.mean(row_coverage)) if row_coverage else None,
        "near_support_frame_rate": len(supported) / len(decoded) if decoded else None,
        "mean_near_support_ratio": float(np.mean(near_values)) if near_values else None,
        "consecutive_frame_pairs": valid_support_pairs,
        "consecutive_supported_pairs": supported_pairs,
        "near_support_continuity": (supported_pairs / valid_support_pairs
                                     if valid_support_pairs else None),
        "segmentation_timing": _timing_summary(decoded, "segmentation_ms"),
        "extraction_timing": _timing_summary(decoded, "extraction_ms"),
    }


def _make_runner(cfg: dict, backend: str, width: int, height: int, horizon_v: float,
                 device: str = "cpu"):
    if backend not in BACKENDS:
        raise ValueError(f"未知分割后端：{backend}")
    backend_cfg = copy.deepcopy(cfg)
    backend_cfg["device"] = device
    backend_cfg["segmentation"]["backend"] = backend
    segmenter = build_segmenter(backend_cfg, device, width, height)
    work_width, work_height = work_size_for(backend_cfg, width, height)
    extractor = RoadExtractor(backend_cfg, width, height, work_width, work_height)
    return {"name": backend, "config": backend_cfg, "segmenter": segmenter,
            "extractor": extractor, "horizon_v": horizon_v}


def compare_frames(paths: list[Path], cfg: dict, max_frames: int | None = None,
                   full_pipeline_lost: bool = False, device: str = "cpu") -> dict:
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("max_frames 必须大于 0")
        paths = paths[:max_frames]
    if not paths:
        raise ValueError("没有找到数字命名的 JPG/JPEG 帧")

    first_valid = next((frame for frame in iter_decoded_frames(paths) if frame.image is not None), None)
    if first_valid is None:
        raise ValueError("目录中的数字命名图像均无法解码")
    height, width = first_valid.image.shape[:2]
    calibration = load_calibration(cfg)
    camera = build_camera(cfg, width, height, calibration, None)
    horizon_v = camera.horizon_v()
    runners = [_make_runner(cfg, backend, width, height, horizon_v, device) for backend in BACKENDS]

    # Warm up each backend on the same first valid frame, then alternate execution order
    # to reduce first-call and CPU-temperature bias in timing summaries.
    for runner in runners:
        runner["segmenter"].predict(first_valid.image)

    records = {backend: [] for backend in BACKENDS}
    pipeline_lost = {backend: {"attempted": False, "lost_count": 0, "frame_count": 0, "ratio": None}
                     for backend in BACKENDS}
    pipelines = {}
    try:
        if full_pipeline_lost:
            from ruralav.live import live_config
            from ruralav.pipeline import Pipeline

            for runner in runners:
                backend = runner["name"]
                pipeline_cfg = live_config(runner["config"], {"speed_kmh": 10.0})
                pipeline_cfg["frontend_process"] = False
                pipeline_cfg["parallel_motion"] = False
                pipelines[backend] = Pipeline(pipeline_cfg, "CARLA_0.9.16", width, height, front_process=False)
                pipeline_lost[backend]["attempted"] = True

        # CARLA names the 5 Hz camera files with world ticks. Use capture order
        # for tracking, leaving a gap in pipeline indices on decode failures.
        for sample_index, frame in enumerate(iter_decoded_frames(paths)):
            if frame.image is None:
                for runner in runners:
                    runner["extractor"].reset()
                for backend in BACKENDS:
                    records[backend].append(failed_frame_record(frame, sample_index))
                continue
            order = runners if sample_index % 2 else list(reversed(runners))
            current = {}
            for runner in order:
                start = time.perf_counter()
                probability = runner["segmenter"].predict(frame.image)
                segmentation_ms = (time.perf_counter() - start) * 1000.0
                current[runner["name"]] = analyze_probability(
                    probability, runner["extractor"], runner["horizon_v"],
                    float(runner["config"]["segmentation"]["prob_threshold"]),
                    frame.number, frame.path, segmentation_ms, sample_index)
            for backend in BACKENDS:
                records[backend].append(current[backend])
                if full_pipeline_lost:
                    pipeline = pipelines[backend]
                    # Offline comparison has no vehicle link to supply the fixed replay speed.
                    if cfg["vehicle"].get("carla_navigation"):
                        pipeline.speed.set_carla_speed(10.0, frame.number)
                    result = pipeline.process(sample_index, sample_index / 5.0, frame.image)
                    pipeline_lost[backend]["frame_count"] += 1
                    pipeline_lost[backend]["lost_count"] += result.road.status == "fail"
    finally:
        for pipeline in pipelines.values():
            pipeline.close()

    for backend in BACKENDS:
        count = pipeline_lost[backend]["frame_count"]
        if count:
            pipeline_lost[backend]["ratio"] = pipeline_lost[backend]["lost_count"] / count
    return {
        "input_frames": len(paths),
        "image_size": [width, height],
        "device": device,
        "near_support_definition": {
            "region": "horizontal center 60%, vertical 82%-96% of work-resolution probability map",
            "pixel_threshold": float(cfg["segmentation"]["prob_threshold"]),
            "frame_support_threshold": NEAR_SUPPORT_THRESHOLD,
            "interpretation": "heuristic support metric without pixel labels",
        },
        "summaries": {
            backend: {
                **summarize_backend(records[backend], int(cfg["road"]["scan_rows"])),
                "full_pipeline_lost": pipeline_lost[backend],
            }
            for backend in BACKENDS
        },
        "records": records,
    }


def write_report(output_dir: str | Path, report: dict) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    csv_path = output_dir / "frames.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ("backend", "frame_number", "sample_index", "frame_path", "decode_status", "scan_ok", "scan_reason",
              "n_rows", "seg_prob", "near_support_ratio", "segmentation_ms", "extraction_ms")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for backend, rows in report["records"].items():
            for row in rows:
                writer.writerow({"backend": backend, **row})
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help=f"CARLA 数字命名 JPG 帧目录（默认 {DEFAULT_INPUT}）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"CARLA 客户端 YAML 配置（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"JSON/CSV 报告目录（默认 {DEFAULT_OUTPUT}）")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="限制处理的源帧数量，用于短时检查；默认处理全部帧")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="推理设备（默认 CPU）")
    parser.add_argument("--full-pipeline-lost", action="store_true",
                        help="额外运行两套完整流水线并统计 road.status=fail 比例，耗时较长")
    args = parser.parse_args(argv)
    try:
        paths = numbered_images(args.input)
        if not paths:
            raise ValueError(f"目录内没有数字命名的 JPG/JPEG 帧：{args.input}")
        cfg = load_config(args.config)
        report = compare_frames(paths, cfg, args.max_frames, args.full_pipeline_lost, args.device)
        report["input_directory"] = str(args.input.resolve())
        report["config_file"] = str(args.config.resolve())
        json_path, csv_path = write_report(args.output, report)
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"错误：{error}\n")
    print(f"已处理 {report['input_frames']} 帧，尺寸 {report['image_size'][0]}x{report['image_size'][1]}，设备 {report['device']}")
    for backend, summary in report["summaries"].items():
        print(f"{backend}: 道路提取成功率={summary['road_extraction_success_rate']}, "
              f"近路面连续率={summary['near_support_continuity']}, "
              f"分割均耗={summary['segmentation_timing']['mean_ms']} ms")
    print(f"JSON 报告：{json_path}\nCSV 明细：{csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
