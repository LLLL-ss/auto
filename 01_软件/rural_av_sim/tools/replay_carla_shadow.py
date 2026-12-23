"""Replay CARLA camera observations, with no simulator, vehicle or network connection."""
from __future__ import annotations

import argparse
from bisect import bisect_right, bisect_left
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from ruralav.config import load_config
from ruralav.perception.traffic_light import TrafficLightRecognizer, classify_lamp
from ruralav.perception.autoware_color import hsv_color
from ruralav.planning.shadow_mpc import LateralMPC
from ruralav.types import Obstacle


def capture_time(row):
    # received_age already includes analysis. Do not subtract latency twice.
    return row["wall"] - (row["received_age_ms"] + row["gui_ms"]) / 1000.


def lane_points(row, rear_offset):
    lane = row.get("lane")
    if (not lane or not lane.get("valid") or not row.get("engaged") or not row.get("playing")
            or row.get("state") != "CRUISE" or not row.get("guidance_valid") or not row.get("steering_valid")
            or not row.get("guidance_anchored") or row.get("guidance_pavement_unverified") is not False
            or row.get("guidance_age_s") != 0. or row.get("steering_corridor_source") != "painted_lane"):
        return None
    end = row.get("guidance_target_x_m")
    values = (end, row.get("guidance_target_y_m"), lane.get("extent_m"),
              lane.get("offset_m"), lane.get("slope"), lane.get("quadratic"))
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        return None
    if not 2.75 <= end <= min(7., lane["extent_m"]):
        return None
    x = np.arange(2.25, end+.001, .25)
    # LaneCamera measures positive right. MarkedLane and MPC use positive left.
    y = -(lane["offset_m"] + x*(lane["slope"] + x*lane["quadratic"]))
    if not math.isclose(y[-1], row["guidance_target_y_m"], abs_tol=.01):
        return None
    return np.column_stack((x + rear_offset, y))


def light_summary(observations, truth):
    """Only scoring reads lamp truth. Ignore initial green before a stop."""
    stamps = [r["wall"] for r in truth]
    transitions = [b["wall"] for a, b in zip(truth, truth[1:])
                   if a["state"] == "Red" and b["state"] == "Green"]
    if len(transitions) > 1:
        raise ValueError("Score one red-to-green transition per capture")
    red = Counter()
    after = Counter()
    first = None
    for stamp, state in observations:
        if not stamps or not stamps[0] <= stamp <= stamps[-1]:
            continue
        actual = truth[bisect_right(stamps, stamp)-1]["state"]
        if actual == "Red":
            red[state] += 1
        elif actual == "Green" and transitions and stamp >= transitions[0]:
            delay = stamp - transitions[0]
            if first is None and state == "green":
                first = round(delay, 3)
            if delay >= 1.:
                after[state] += 1
    return dict(red_frames=sum(red.values()), red_as_green=red["green"], red_states=dict(red),
                first_green_s=first, after_1s=dict(after))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def compare_rois(img, boxes, options):
    """Identical detector crops. Never infer a map ID or score a side light against ego truth."""
    height, width = img.shape[:2]
    for lamp in boxes:
        l, t, r, b = map(round, lamp.box)
        x0, y0, x1, y1 = max(l, 0), max(t, 0), min(r, width), min(b, height)
        if x0 >= x1 or y0 >= y1:
            continue
        box = [x0, y0, x1, y1]
        label, conf = hsv_color(img[y0:y1, x0:x1])
        local, _, _ = classify_lamp(img, box, options)
        yield dict(box=box, score=lamp.score, local=local, autoware_hsv=label, hsv_confidence=conf)


def replay_lights(rows, rgb, telemetry, output):
    # Reuse the detector observations only. Zero-score boxes were synthesized
    # by the old classifier and must never be treated as new detector hits.
    files = {int(f.stem): f for f in rgb.glob("*.jpg") if f.stem.isdigit()}
    ids = sorted(files)
    stamps = [float(r["wall_time"]) for r in telemetry]
    frames = [int(r["frame"]) for r in telemetry]
    readers = []
    for enabled in (False, True):
        cfg = load_config("configs/carla_cuda.yaml", overrides={
            "obstacles": {"traffic_lights": {"compact_pair_recheck": enabled}}})
        readers.append(TrafficLightRecognizer(cfg, 640, 480))
    observations = [[], []]
    roi_counts = {"local": Counter(), "autoware_hsv": Counter()}
    skipped = 0
    last_id = -1
    for row in rows:
        t = capture_time(row)
        if not ids or not stamps[0] <= t <= stamps[-1] or not row.get("signal"):
            skipped += 1
            for reader in readers:
                reader.reset()
            continue
        number = float(np.interp(t, stamps, frames))
        pos = bisect_left(ids, number)
        idx = min(ids[max(pos-1, 0):pos+1], key=lambda i: abs(i-number))
        if idx <= last_id or abs(idx-number) > 6:
            skipped += 1
            for reader in readers:
                reader.reset()
            continue
        last_id = idx
        img = cv2.imdecode(np.fromfile(files[idx], np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape != (480, 640, 3):
            raise ValueError(f"Invalid CARLA frame {idx}")
        boxes = [Obstacle(None, "traffic light", b["score"], tuple(b["box"]))
                 for b in row["signal"]["lamps"] if b["score"] > 0.]
        rois = list(compare_rois(img, boxes, readers[0].options))
        for name, counts in roi_counts.items():
            counts.update(item[name] for item in rois)
        yaw = row.get("prediction_yaw_rate")
        for reader, trace in zip(readers, observations):
            result = reader.update(img, boxes, row["video_s"], yaw if yaw is not None else math.nan)
            trace.append((t, result.state))
        output.write(json.dumps(dict(frame=row["frame"], rgb=idx, captured_at=t, rois=rois,
                                     baseline=observations[0][-1][1], candidate=observations[1][-1][1]))+"\n")
    return observations, skipped, roi_counts


def compare_steering(rows, telemetry, output):
    vehicle = yaml.safe_load((ROOT/"configs/carla_town10hd_opt_calibration.yaml").read_text("utf8"))["vehicle"]
    controller = LateralMPC(vehicle["wheelbase_m"])
    stamps = [float(r["wall_time"]) for r in telemetry]
    previous = None
    times, changes, differences = [], [], []
    eligible = 0
    for row in rows:
        stamp = capture_time(row)
        dt = stamp-previous if previous is not None else None
        previous = stamp
        path = lane_points(row, vehicle["rear_axle_to_camera_m"])
        if path is None or row.get("steering_corridor_curvature") is None or dt is None:
            continue
        eligible += 1
        # Most recent feedback at exposure time only. No access to future steering.
        i = bisect_right(stamps, stamp)-1
        if (i < 0 or stamp-stamps[i] > .25 or not telemetry[i].get("wheel_deg")
                or not telemetry[i].get("speed_kmh")):
            continue
        try:
            angle = -float(telemetry[i]["wheel_deg"])
            speed = float(telemetry[i]["speed_kmh"])/3.6
            curvature = float(row["steering_corridor_curvature"])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(curvature):
            continue
        start = perf_counter()
        suggestion = controller.suggest(path, speed, angle, dt)
        elapsed = (perf_counter()-start)*1e3
        if suggestion is None:
            continue
        pp = math.degrees(math.atan(vehicle["wheelbase_m"] * curvature))
        times.append(elapsed)
        differences.append(abs(suggestion-pp))
        changes.append([abs(pp-angle), abs(suggestion-angle)])
        output.write(json.dumps(dict(frame=row["frame"], captured_at=stamp, feedback_at=stamps[i], speed_mps=speed,
                                     measured_left_deg=angle, pursuit_left_deg=pp, mpc_left_deg=suggestion,
                                     solve_ms=elapsed, path_rear_xy_m=path.tolist()), allow_nan=False)+"\n")
    summary = dict(eligible=eligible, compared=len(times))
    if times:
        summary.update(solve_p95_ms=round(float(np.percentile(times, 95)), 3),
                       median_abs_difference_deg=round(float(np.median(differences)), 3),
                       median_abs_step_deg=dict(zip(("pursuit", "mpc"), np.median(changes, axis=0).round(3).tolist())))
    return summary


def evaluate(base, run, out):
    if Path(run).name != run or not run.isascii() or not run.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run name")
    gui, rgb = base/f"gui{run}", base/"rgb"/f"live-{run}"
    rows = read_jsonl(gui/"frames.jsonl")
    with (rgb/"telemetry.csv").open(encoding="utf-8-sig", newline="") as f:
        telemetry = list(csv.DictReader(f))
    if not rows or not telemetry:
        raise ValueError(f"Empty recording: {run}")
    with (out/f"{run}_steering.jsonl").open("w", encoding="utf8") as stream:
        result = dict(run=run, frames=len(rows), steering=compare_steering(rows, telemetry, stream))
    truth_file = gui/"lamps.jsonl"
    if truth_file.is_file() and truth_file.stat().st_size:
        with (out/f"{run}_signals.jsonl").open("w", encoding="utf8") as stream:
            traces, skipped, counts = replay_lights(rows, rgb, telemetry, stream)
        truth = read_jsonl(truth_file)
        result["signals"] = dict(skipped=skipped, roi_colors=counts, baseline=light_summary(traces[0], truth),
                                 candidate=light_summary(traces[1], truth))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run identifiers, e.g. c21b_light9 c21b_right5")
    parser.add_argument("--base", type=Path, default=ROOT/"outputs/carla_check")
    parser.add_argument("--out", type=Path, default=ROOT.parent.parent/"测试&运行缓存"/"测试结果"/"carla_shadow")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for run in args.runs:
        result = evaluate(args.base, run, args.out)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    (args.out/"summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
