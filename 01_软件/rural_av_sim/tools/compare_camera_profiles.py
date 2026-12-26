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

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from ruralav import config, live
from ruralav.video import recorded_frame_times
from tools.benchmark_perception import benchmark_options
from tools.benchmark_pipeline import SAFETY_FIELDS, compare, match_camera_geometry, reset_replay, trace_frame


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


def process(cfg, path, frames, speed):
    from ruralav.pipeline import Pipeline

    height, width = frames[0][2].shape[:2]
    pipe = Pipeline(cfg, path.name, width, height)
    try:
        reset_replay(pipe)
        result = []
        for i, (number, t, image) in enumerate(frames):
            if pipe.speed.live:
                if config.carla_live_vehicle(cfg["vehicle"]):
                    pipe.speed.set_carla_speed(speed, i)
                else:
                    pipe.speed.set_live_kmh(speed)
            out = pipe.process(i, t, image.copy())
            if pipe.metric_depth and pipe.metric_depth.last_error:
                raise RuntimeError(pipe.metric_depth.last_error)
            result.append(trace_frame(number, out, cfg))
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
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--speed-kmh", type=float, default=12.)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--geometry-config", type=Path,
                        help="Use the recording camera calibration and scan grid for every profile")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Write the report and fail on any decision difference")
    args = parser.parse_args()
    if not 0 <= args.speed_kmh <= 120 or args.out.exists():
        parser.error("Use 0..120 km/h and a new output file")
    frames, fps = read_clip(args.video, args.start, args.count, args.stride)
    reference = config.load_config(overrides={"device": args.device})
    if args.geometry_config is not None:
        geometry = config.load_config(args.geometry_config, overrides={"device": args.device})
        match_camera_geometry(reference, geometry)
    device = config.resolve_device(reference)
    sha = hashlib.sha256()
    for number, t, image in frames:
        sha.update(f"{number},{t},{args.speed_kmh},{image.shape}".encode())
        sha.update(image.tobytes())
    reports = {}
    base = None
    for name, cfg in profiles(reference, device, args.speed_kmh, include_presets=True):
        print(f"{name} on {device}", flush=True)
        trace = process(cfg, args.video, frames, args.speed_kmh)
        # Shared in-process frames and model configuration, no network or file-backed telemetry.
        current = dict(trace=trace, manifest=sha.hexdigest(),
                       models=[cfg["segmentation"], cfg["obstacles"]["weights"],
                               cfg["obstacles"]["hazards"]["weights"],
                               cfg["obstacles"]["distance"]["metric_depth"]["weights"]])
        if base is None:
            base = current
        diffs = compare(base, current)
        diffs["refinement_differences"] = [a["frame"] for a, b in zip(base["trace"], trace)
                                           if a["refinement"] != b["refinement"]]
        reports[name] = dict(trace=trace, vs_recording=diffs, advice=dict(Counter(r["advice"] for r in trace)))
        print(json.dumps(diffs), flush=True)
        gc.collect()
    divergent = [name for name, report in reports.items() if not matches_reference(report["vs_recording"])]
    data = dict(divergent_profiles=divergent, device=device, fps=fps, start=args.start, frames=len(frames),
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
