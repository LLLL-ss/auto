"""Local latest-frame replay using measured service times. No vehicle, map or live NPU."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import csv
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

from tools.benchmark_perception import benchmark_options
from tools.benchmark_pipeline import reset_replay
from tools.replay_carla_shadow import capture_time, read_jsonl


def latest_frames(stamps, start, end, durations_ms):
    """Take the newest exposure available when idle. Never repeat an exposure."""
    if not durations_ms or any(not math.isfinite(t) or t <= 0 for t in durations_ms):
        raise ValueError("Expected positive measured processing durations")
    if any(b < a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Capture time moved backwards")
    ready = start
    last = bisect_left(stamps, start)-1
    i = 0
    while ready < end and last+1 < len(stamps):
        begin = max(ready, stamps[last+1])
        if begin >= end:
            break
        last = bisect_right(stamps, begin)-1
        ready = begin + durations_ms[i % len(durations_ms)] / 1000.
        yield last, begin, ready
        i += 1


def score(trace, truth):
    changes = [b["wall"] for a, b in zip(truth, truth[1:])
               if a["state"] == "Red" and b["state"] == "Green"]
    if len(changes) != 1:
        raise ValueError("A single red-to-green transition is required for scoring")
    switch = changes[0]
    stamps = [row["wall"] for row in truth]
    def during(color):
        return [r for r in trace if stamps[0] <= r["captured"] <= stamps[-1]
                and truth[bisect_right(stamps, r["captured"])-1]["state"] == color]
    red = during("Red")
    green = [r for r in during("Green") if r["captured"] >= switch and r["light"] == "green"]
    return dict(frames=len(trace), red_frames=len(red), red_seen=any(r["light"] == "red" for r in red),
                green_on_red=sum(r["light"] == "green" for r in red),
                green_ready_s=round(green[0]["ready"]-switch, 3) if green else None,
                green_motion_s=next((round(r["ready"]-switch, 3) for r in green
                                     if r["advice"] in ("CRUISE", "SLOW", "PASS")), None))


def replay(pipe, scene, offset, timings):
    base = ROOT/"outputs/carla_check"
    rgb = base/"rgb"/f"live-c21b_{scene}"
    session = base/f"guic21b_{scene}"
    start = capture_time(read_jsonl(session/"frames.jsonl")[0]) + offset
    with (rgb/"telemetry.csv").open(encoding="utf-8-sig", newline="") as stream:
        telemetry = list(csv.DictReader(stream))
    wall = [float(r["wall_time"]) for r in telemetry]
    ids = [int(r["frame"]) for r in telemetry]
    frames = sorted(int(p.stem) for p in rgb.glob("*.jpg") if p.stem.isdigit()
                    and ids[0] <= int(p.stem) <= ids[-1])
    if (any(b <= a for a, b in zip(ids, ids[1:])) or any(b <= a for a, b in zip(wall, wall[1:]))
            or not wall[0] <= start < start+8. <= wall[-1]):
        raise ValueError(f"Unusable timeline for {scene}")
    stamps = np.interp(frames, ids, wall).tolist()
    reports = {}
    for name, durations in timings.items():
        reset_replay(pipe)
        trace = []
        for i, begin, ready in latest_frames(stamps, start, start+8., durations):
            image = cv2.imdecode(np.fromfile(rgb/f"{frames[i]:010d}.jpg", np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (480, 640, 3):
                raise ValueError("Invalid capture")
            speed = float(telemetry[bisect_right(wall, stamps[i])-1]["speed_kmh"])
            pipe.speed.set_live_kmh(speed)
            out = pipe.process(len(trace), stamps[i]-start, image)
            if pipe.metric_depth.last_error:
                raise RuntimeError(pipe.metric_depth.last_error)
            trace.append(dict(rgb=frames[i], captured=stamps[i], begin=begin, ready=ready,
                              light=out.signal.state, raw=out.signal.raw_state,
                              turning=bool(out.signal.turning), speed_kmh=speed,
                              observation_age_s=float(out.signal.observation_age_s),
                              advice=out.advisory.state, reason=out.advisory.reason))
        if not trace:
            raise ValueError("No frames in window")
        reports[name] = dict(trace=trace)
    truth = read_jsonl(session/"lamps.jsonl")
    for name, report in reports.items():
        report["score"] = score(report["trace"], truth)
        print(scene, name, report["score"], flush=True)
    return reports


def main():
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", HF_HUB_OFFLINE="1")
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    source = ROOT/"outputs/carla_shadow/ascend_910b2_results"
    timings = {}
    for name in ("pipeline_cuda132", "cuda_repeat132", "cloud132", "vehicle132"):
        data = json.loads((source/(name+".json")).read_bytes())
        timings[name] = [r["ms"] for r in data["trace"]]
    cfg = load_config("configs/carla_cuda.yaml")
    if cfg["vehicle"]["enabled"] or not cfg["vehicle"]["transport"]["dry_run"]:
        raise ValueError("Only offline replay is allowed")
    cfg["camera"]["auto_horizon"] = False
    cfg["live"].update(active=True, pipelined=False, record=False)
    benchmark_options(cfg, "cuda", False)
    pipe = Pipeline(cfg, "offline_sequence", 640, 480)
    try:
        results = dict(inference=pipe.device, duration_s=8.,
                       method="Projected sequential latest-frame replay using recorded process times. "
                              "All networks run locally on CUDA. No camera I/O delay or vehicle response.",
                       scenes={})
        for name, offset in (("light_pairH", 0.), ("light_pairI", 16.),
                             ("light_pairJ", 0.), ("light9", 20.)):
            results["scenes"][name] = replay(pipe, name, offset, timings)
    finally:
        pipe.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
