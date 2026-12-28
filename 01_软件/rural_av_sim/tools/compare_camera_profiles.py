"""Compare the same local recording across launch profiles, without GUI or transport."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from ruralav import config, live
from ruralav.video import recorded_frame_times
from tools.benchmark_perception import benchmark_options
from tools.benchmark_pipeline import (SAFETY_FIELDS, advice_transitions, compare, match_camera_geometry, require_camera_models,
                                      reset_replay, stage_summary, trace_frame)


def profiles(reference, device, speed, *, include_presets=False):
    carla = ROOT.parents[1] / "09_模拟软件" / "CARLA"
    presets = (("fast_to_camera", "configs/fast.yaml", True),
               ("accurate_to_camera", "configs/accurate.yaml", True)) if include_presets else ()
    for name, path, streaming in (
        ("recording", None, False), ("camera_preview", None, True),
        ("camera_vehicle", config.LIVE_VEHICLE_CONFIG, True),
        ("lane", carla/"client_lane.yaml", True), ("vision", carla/"client_vision.yaml", True),
        ("route", carla/"client_carla.yaml", True), ("carla_replay", "configs/carla_cuda.yaml", False),
        ("cloud_replay", "configs/cloud_ascend.yaml", False),
        ("vehicle_replay", "configs/vehicle_ascend.yaml", False), *presets,
    ):
        cfg = config.load_config(path, overrides={"device": device})
        if streaming:
            cfg = live.live_config(cfg, {"speed_kmh": speed, "pipelined": False})
        cfg["live"].update(active=streaming, record=False)
        cfg["vehicle"]["enabled"] = False
        cfg["vehicle"]["transport"].update(dry_run=True, host="127.0.0.1", control_api_host="")
        # All sources see the original lens/crop. Preserve source-specific decision options.
        match_camera_geometry(cfg, reference)
        # Pipeline applies the matching lens profile later. Keep that lens,
        # but never re-open its logged speed or steering for this comparison.
        for options in (cfg, *(cfg.get("camera_profiles") or [])):
            options.setdefault("camera", {})["auto_horizon"] = False
            options.setdefault("speed", {}).update(source="constant", constant_kmh=speed, osd_csv=None)
            options.setdefault("prediction", {}).update(speed_source="constant", osd_csv=None)
            options.setdefault("steering_wheel", {})["sensor_csv"] = None
            options["frontend_process"] = False
        benchmark_options(cfg, device, False)
        yield name, cfg


def read_clip(path, start, count, stride):
    if not path.is_file() or path.suffix.lower() not in (".avi", ".mov", ".mp4", ".mkv"):
        raise ValueError("Expected a local video file")
    if min(start, count-1, stride-1) < 0:
        raise ValueError("Invalid frame selection")
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read frame rate")
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        times = recorded_frame_times(path, int(frame_count)) if math.isfinite(frame_count) else None
        if times is not None and start + (count - 1) * stride >= len(times):
            raise ValueError("Short recording")
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError("Cannot seek to the requested frame")
        frames = []
        for i in range(count):
            if i:
                for _ in range(stride-1):
                    if not cap.grab():
                        raise ValueError("Short recording")
            ok, image = cap.read()
            if not ok:
                raise ValueError("Short recording")
            index = start + i * stride
            t = times[index] - times[start] if times is not None else i * stride / fps
            frames.append((index, t, image))
        return frames, fps
    finally:
        cap.release()


def read_session(path, start, count, stride):
    """Pair raw RGB with its own exposure time and ego speed, never a previous run's outputs."""
    if count < 1 or stride < 1 or (start is not None and start < 0):
        raise ValueError("Invalid frame selection")
    frames, speeds = [], []
    previous = None
    with (path / "frames.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            number = row.get("frame")
            if type(number) is not int or number < 0 or (previous is not None and number <= previous):
                raise ValueError("Missing, duplicate or out-of-order frame identity")
            previous = number
            if start is None:
                start = number
            expected = start + len(frames) * stride
            if number < expected:
                continue
            if number != expected:
                raise ValueError(f"Missing metadata for frame {expected}")
            stamp, speed = row.get("video_s"), row.get("prediction_raw_speed_mps")
            if (type(stamp) not in (float, int) or not math.isfinite(stamp) or stamp < 0
                    or (frames and stamp <= frames[-1][1])):
                raise ValueError(f"Invalid exposure time for frame {number}")
            if type(speed) not in (float, int) or not 0 <= speed * 3.6 <= 120.:
                raise ValueError(f"Missing or invalid ego speed for frame {number}")
            file = path / "inputs" / f"{number}.png"
            data = file.read_bytes() if file.is_file() else b""
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Missing or invalid PNG for frame {number}")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or (frames and image.shape != frames[0][2].shape):
                raise ValueError(f"Invalid or inconsistent image for frame {number}")
            frames.append((number, stamp, image))
            speeds.append(speed * 3.6)
            if len(frames) == count:
                return frames, speeds
    raise ValueError("Short recording")


def process(cfg, path, frames, speed, *, speeds=None, stages=None, require_models=False):
    from ruralav.pipeline import Pipeline

    if speeds is not None and len(speeds) != len(frames):
        raise ValueError("Expected one observed speed for every exposure")
    height, width = frames[0][2].shape[:2]
    pipe = Pipeline(cfg, path.name, width, height)
    try:
        if require_models:
            require_camera_models(pipe, cfg, width, height)
        reset_replay(pipe)
        if speeds is not None and not pipe.speed.live:
            # Exercise the recording's causal sample lookup. A changing constant
            # would bypass observed-speed filtering and invalidate the comparison.
            pipe.speed.prediction_speed_source = "osd_csv"
            pipe.speed.observation_t = np.asarray([t for _, t, _ in frames], dtype=float)
            pipe.speed.observation_v = np.asarray(speeds, dtype=float) / 3.6
        result = []
        for i, (number, t, image) in enumerate(frames):
            kmh = speed if speeds is None else speeds[i]
            if pipe.speed.live:
                if config.carla_live_vehicle(cfg["vehicle"]):
                    pipe.speed.set_carla_speed(kmh, number)
                else:
                    pipe.speed.set_live_kmh(kmh)
            out = pipe.process(i, t, image.copy())
            if pipe.metric_depth and pipe.metric_depth.last_error:
                raise RuntimeError(pipe.metric_depth.last_error)
            row = trace_frame(number, out, cfg)
            if speeds is not None and row["raw_speed_mps"] != kmh / 3.6:
                raise RuntimeError(f"Speed input mismatch for frame {number}")
            if stages is not None:
                stages.append(out.timing_ms)
            result.append(row)
        return result
    finally:
        pipe.close()


def matches_reference(diffs):
    """Exact same-device check. Older incomplete traces cannot certify parity."""
    required = (*SAFETY_FIELDS, "light", "advice", "raw_light", "stop_kind", "stop_distance_m", "stop_measured",
                "stop_reached", "stop_approach", "display_angle", "control_angle", "guidance",
                "restart_path_blocked", "restart_path_verified", "pavement_unverified",
                "steering_valid", "objects")
    return (all(key + "_differences" in diffs for key in required)
            and not diffs.get("unavailable_fields")
            and diffs.get("max_angle_delta_deg") in (None, 0.)
            and not any(rows for key, rows in diffs.items() if key.endswith("_differences")))


def main():
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", HF_HUB_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Local video or capture directory with inputs/N.png and frames.jsonl")
    parser.add_argument("--start", type=int, help="First original frame number (default: first recorded frame)")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--speed-kmh", type=float, help="Video only, default 12. Captures always use exposure speeds.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--geometry-config", type=Path,
                        help="Use the recording camera calibration and scan grid for every profile")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Write the report and fail on any decision difference")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output file")
    if args.video.is_dir():
        if args.speed_kmh is not None:
            parser.error("Cannot override observed speeds for a capture")
        frames, speeds = read_session(args.video, args.start, args.count, args.stride)
        fps = None
        initial_speed = speeds[0]
    else:
        args.speed_kmh = 12. if args.speed_kmh is None else args.speed_kmh
        if not 0 <= args.speed_kmh <= 120:
            parser.error("Use 0..120 km/h")
        frames, fps = read_clip(args.video, args.start or 0, args.count, args.stride)
        speeds = None
        initial_speed = args.speed_kmh
    reference = config.load_config(overrides={"device": args.device})
    if args.geometry_config is not None:
        geometry = config.load_config(args.geometry_config, overrides={"device": args.device})
        match_camera_geometry(reference, geometry)
    device = config.resolve_device(reference)
    sha = hashlib.sha256()
    inputs = []
    for i, (number, t, image) in enumerate(frames):
        kmh = initial_speed if speeds is None else speeds[i]
        inputs.append(dict(frame=number, t_s=t, speed_kmh=kmh))
        sha.update(f"{number},{t},{kmh},{image.shape}".encode())
        sha.update(image.tobytes())
    reports = {}
    base = None
    for name, cfg in profiles(reference, device, initial_speed, include_presets=True):
        print(f"{name} on {device}", flush=True)
        stages = []
        trace = process(cfg, args.video, frames, initial_speed, speeds=speeds, stages=stages, require_models=True)
        current = dict(trace=trace, manifest=sha.hexdigest(),
                       models=[cfg["segmentation"], cfg["obstacles"]["weights"],
                               cfg["obstacles"]["hazards"]["weights"],
                               cfg["obstacles"]["distance"]["metric_depth"]["weights"]])
        if base is None:
            base = current
        diffs = compare(base, current)
        constraints = Counter(key for row in trace if row["decision"] for key in row["decision"]["constraints"])
        reports[name] = dict(trace=trace, vs_recording=diffs, advice=dict(Counter(r["advice"] for r in trace)),
                             advice_transitions=advice_transitions(inputs, trace),
                             constraints=dict(constraints), stages=stage_summary(stages))
        print(json.dumps(diffs), flush=True)
        gc.collect()
    divergent = [name for name, report in reports.items() if not matches_reference(report["vs_recording"])]
    data = dict(divergent_profiles=divergent, device=device, fps=fps, start=frames[0][0], frames=len(frames),
                inputs=inputs, speed_source="capture" if speeds is not None else "assumed",
                stride=args.stride, assumed_speed_kmh=args.speed_kmh, inputs_sha256=sha.hexdigest(),
                geometry_config=args.geometry_config.name if args.geometry_config else None, profiles=reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False)+"\n")

    if args.strict and divergent:
        print("Decision differences: " + ", ".join(divergent), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
