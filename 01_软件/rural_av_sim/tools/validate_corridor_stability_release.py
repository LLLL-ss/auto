"""Compare frozen/current pipelines on identical short development-video windows.

Run before and after in separate processes. Availability and adjacent-frame
variation are diagnostics, not steering accuracy: there is no synchronized CAN
steering or true trajectory for these recordings.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import fields, is_dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import validate_distance_corridor_release as common

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/直行归零与走廊稳定_v0.18.1_20261109"
BASELINE = RECORD / "修改前_v0.18.0"
CASES = (
    ("reported_straight", "云E29415_1", 5008, 5152, (5096,)),
    ("sharp_bend", "云E29729_2", 1760, 1888, (1832,)),
    ("wiper_sweep", "云E29415_1", 2432, 2592, (2508,)),
)
LIMITATION = ("Identical development-video frames, reset at each window; no synchronized steering "
              "or trajectory truth. Smoothness, nonzero-angle count and semantic-mask support are "
              "diagnostics and cannot establish steering accuracy. The reported straight window "
              "includes frame 5096 from the user's screenshot.")
clean, finite = common.clean, common.finite
write_json, write_csv, save_png, sha = common.write_json, common.write_csv, common.save_png, common.sha


def scalar_fields(value):
    if value is None:
        return {}
    names = [item.name for item in fields(value)] if is_dataclass(value) else vars(value)
    return clean({name: getattr(value, name) for name in names
                  if getattr(value, name) is None
                  or isinstance(getattr(value, name), (str, bool, int, float, np.generic))})


def rounded(value):
    return None if value is None else np.round(np.asarray(value, float), 5).tolist()


def center_samples(center):
    if center is None:
        return [None] * 4
    points = np.asarray(center, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return [None] * 4
    points = points[np.isfinite(points).all(1)]
    points = points[np.argsort(points[:, 0])]
    if len(points) < 2:
        return [None] * 4
    return [float(np.interp(x, points[:, 0], points[:, 1]))
            if points[0, 0] <= x <= points[-1, 0] else None for x in (5., 10., 15., 20.)]


def row_from_result(result, pixels):
    guide, turn = result.road_guidance, result.vehicle_turn
    displayed = result.displayed_corridor_px
    return clean(dict(
        frame=result.frame_idx, t_s=result.t_s, input_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
        guidance_valid=guide.valid, guidance_source=guide.source, guidance_reason=guide.reason,
        guidance=scalar_fields(guide), guidance_center_ground=rounded(guide.center_ground),
        guidance_center_y_5_10_15_20_m=center_samples(guide.center_ground),
        steering_valid=turn.valid, steering_angle_deg=turn.angle_deg,
        steering_raw_angle_deg=turn.raw_angle_deg, steering_direction=turn.direction,
        steering_source=turn.source, steering_corridor_source=turn.corridor_source,
        steering_status=turn.status, steering_note=turn.note,
        steering_target_x_m=turn.corridor_target_x_m, steering_target_y_m=turn.corridor_target_y_m,
        displayed_available=displayed is not None, displayed_source=result.displayed_corridor_source,
        displayed_polygon_px=rounded(displayed),
        road_status=result.road.status, road_confidence=result.road.confidence,
        wiper_active=result.wiper_active, wiper_coverage=result.wiper_coverage,
        prediction_valid=result.prediction.valid, prediction_source=result.prediction.source,
        prediction_motion_status=getattr(result.prediction, "motion_observation_status", "unavailable"),
        prediction_motion_age_s=getattr(result.prediction, "motion_observation_age_s", 0.),
        motion_valid=result.motion.valid, motion_yaw_deg_s=result.motion.yaw_rate_deg_s,
        pipeline_ms=result.timing_ms.get("pipeline", 0.),
    ))


def adjacent_angle_metrics(rows, eligible=None):
    steps, second, rates = [], [], []
    def valid(row):
        return row["steering_valid"] and finite(row["steering_angle_deg"]) and (eligible is None or row["frame"] in eligible)
    for a, b in zip(rows, rows[1:]):
        if valid(a) and valid(b) and b["frame"] == a["frame"] + 1:
            delta = abs(b["steering_angle_deg"] - a["steering_angle_deg"])
            steps.append(delta)
            if b["t_s"] > a["t_s"]:
                rates.append(delta / (b["t_s"]-a["t_s"]))
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        if all(valid(row) for row in (a, b, c)) and c["frame"] == b["frame"]+1 == a["frame"]+2:
            second.append(abs(c["steering_angle_deg"] - 2*b["steering_angle_deg"] + a["steering_angle_deg"]))
    return {"adjacent_pairs": len(steps), "step_deg": common.quantiles(steps),
            "second_difference_deg": common.quantiles(second), "rate_deg_s": common.quantiles(rates)}


def polygon_raster(polygon, shape):
    import cv2
    height, width = shape
    mask = np.zeros((max(1, height//4), max(1, width//4)), np.uint8)
    if polygon is not None and len(polygon) >= 3:
        cv2.fillPoly(mask, [np.rint(np.asarray(polygon)*[mask.shape[1]/width, mask.shape[0]/height]).astype(np.int32)], 1)
    return mask.astype(bool)


def geometry_metrics(rows, shape, eligible=None):
    iou_change, center_steps = [], []
    previous = None
    for row in rows:
        now = polygon_raster(row["displayed_polygon_px"], shape) if row["displayed_available"] else None
        if previous is not None:
            old_row, old = previous
            if (old is not None and now is not None and row["frame"] == old_row["frame"]+1
                    and (eligible is None or (row["frame"] in eligible and old_row["frame"] in eligible))):
                union = np.count_nonzero(old | now)
                if union:
                    iou_change.append(1.-np.count_nonzero(old & now)/union)
                paired = [(a, b) for a, b in zip(old_row["guidance_center_y_5_10_15_20_m"],
                                                row["guidance_center_y_5_10_15_20_m"])
                          if finite(a) and finite(b)]
                if paired:
                    center_steps.append(float(np.mean([abs(a-b) for a, b in paired])))
        previous = row, now
    return {"polygon_one_minus_iou": common.quantiles(iou_change),
            "mean_center_lateral_step_m_at_common_distances": common.quantiles(center_steps),
            "raster_scale": .25, "fixed_center_distances_m": [5., 10., 15., 20.]}


def longest_run(rows, key, value):
    best = current = 0
    previous = None
    for row in rows:
        current = current+1 if bool(row[key]) == value and (previous is None or row["frame"] == previous+1) else int(bool(row[key]) == value)
        best = max(best, current)
        previous = row["frame"]
    return best


def metrics(rows, shape):
    result = {"frames": len(rows), "wiper_frames": sum(row["wiper_active"] for row in rows),
              "display_sources": dict(Counter(row["displayed_source"] for row in rows)),
              "guidance_invalid_reasons": dict(Counter(row["guidance_reason"] for row in rows if not row["guidance_valid"])),
              "steering_invalid_reasons": dict(Counter(row["steering_note"] for row in rows if not row["steering_valid"])),
              "angle_variation": adjacent_angle_metrics(rows), "geometry_variation": geometry_metrics(rows, shape),
              "angle_absolute_deg": common.quantiles([abs(row["steering_angle_deg"]) for row in rows if finite(row["steering_angle_deg"])]),
              "zero_angle_valid_frames": sum(row["steering_valid"] and row["steering_angle_deg"] == 0. for row in rows),
              "pipeline_ms": common.quantiles([row["pipeline_ms"] for row in rows])}
    for key in ("guidance_valid", "steering_valid", "displayed_available"):
        count = sum(row[key] for row in rows)
        result[key] = {"frames": count, "ratio": count/len(rows) if rows else None,
                       "longest_available_run_frames": longest_run(rows, key, True),
                       "longest_missing_run_frames": longest_run(rows, key, False)}
    return result


def source_hashes(root):
    return {str(path.relative_to(root)): sha(path) for path in sorted([*root.glob("ruralav/**/*.py"), *root.glob("configs/*.yaml")])}


def run_case(pipe, source, renderer, case, destination):
    name, _, start, end, targets = case
    destination.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(start)
    write_json(destination/"context.json", {"case": case, "config": pipe.cfg, "calibration": pipe.calib,
                                           "selfcal": pipe.selfcal, "description": pipe.describe()})
    rows, event_saved = [], False
    for index in range(start, end):
        frame, pixels = source.read()
        assert frame == index and pixels is not None
        original = pixels.copy()
        result = pipe.process(frame, source.time_of(frame), pixels)
        assert np.array_equal(original, pixels), "pipeline mutated input video pixels"
        row = row_from_result(result, pixels)
        assert row["steering_valid"] == finite(row["steering_angle_deg"])
        rows.append(row)
        if index in targets or (result.wiper_active and not event_saved):
            save_png(destination/f"frame_{index:06d}_raw.png", pixels)
            save_png(destination/f"frame_{index:06d}_rendered.png", renderer.draw(pixels, result, {"bev": False}))
            write_json(destination/f"frame_{index:06d}.json", row)
            if result.wiper_active:
                event_saved = True
        if (index-start+1) % 32 == 0:
            print(f"{name}: {index-start+1}/{end-start}", flush=True)
    write_json(destination/"observations.json", rows)
    write_csv(destination/"observations.csv", rows)
    stats = metrics(rows, (source.height, source.width))
    stats["target_frames"] = {str(row["frame"]): row for row in rows if row["frame"] in targets}
    write_json(destination/"metrics.json", stats)
    return stats


def run(mode, output, selected):
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    source_root = BASELINE if mode == "before" else APP
    sys.path.insert(0, str(source_root))
    import ruralav.config as config
    config.DEFAULT_CONFIG = source_root/"configs/default.yaml"
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    hashes = source_hashes(source_root)
    report = {"mode": mode, "source_root": str(source_root), "source_sha256": hashes,
              "limitation": LIMITATION, "cases": {}, "videos": {}}
    cases = [case for case in CASES if not selected or case[0] in selected]
    for stem in dict.fromkeys(case[1] for case in cases):
        video = ROOT/"02_原始数据/行车录像"/(stem+".mp4")
        original_stat = video.stat()
        source = VideoSource(video)
        report["videos"][stem] = {"path": str(video), "bytes": original_stat.st_size,
                                   "mtime_ns": original_stat.st_mtime_ns, "fps": source.fps,
                                   "width": source.width, "height": source.height}
        pipe = Pipeline(config.load_config(), video, source.width, source.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        for case in (item for item in cases if item[1] == stem):
            started = time.perf_counter()
            stats = run_case(pipe, source, renderer, case, output/mode/case[0])
            stats["wall_s"] = time.perf_counter()-started
            report["cases"][case[0]] = stats
            write_json(output/mode/"summary.json", report)
            print(f"DONE {mode} {case[0]}: steering {stats['steering_valid']['frames']}/{stats['frames']}; "
                  f"guidance {stats['guidance_valid']['frames']}/{stats['frames']}; "
                  f"display {stats['displayed_available']['frames']}/{stats['frames']}", flush=True)
        source.close()
        current_stat = video.stat()
        assert (current_stat.st_size, current_stat.st_mtime_ns) == (original_stat.st_size, original_stat.st_mtime_ns)
        del source, renderer, pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert hashes == source_hashes(source_root), "validation source changed during this run"
    write_json(output/mode/"summary.json", report)


def compare(output, selected):
    import cv2
    summaries = [json.loads((output/mode/"summary.json").read_text(encoding="utf-8")) for mode in ("before", "after")]
    assert summaries[0]["videos"] == summaries[1]["videos"], "video context changed"
    report = {"limitation": LIMITATION, "cases": {}}
    for case in CASES:
        name, stem, _, _, targets = case
        if selected and name not in selected:
            continue
        versions = [json.loads((output/mode/name/"observations.json").read_text(encoding="utf-8")) for mode in ("before", "after")]
        assert [row["frame"] for row in versions[0]] == [row["frame"] for row in versions[1]]
        assert [row["input_sha256"] for row in versions[0]] == [row["input_sha256"] for row in versions[1]], "decoded frames differ"
        video = summaries[0]["videos"][stem]
        shape = video["height"], video["width"]
        common_valid = {a["frame"] for a, b in zip(*versions) if a["steering_valid"] and b["steering_valid"]}
        common_display = {a["frame"] for a, b in zip(*versions) if a["displayed_available"] and b["displayed_available"]}
        item = {mode: metrics(rows, shape) for mode, rows in zip(("before", "after"), versions)}
        item["identical_input_frames"] = True
        item["common_valid_angle_variation"] = {mode: adjacent_angle_metrics(rows, common_valid) for mode, rows in zip(("before", "after"), versions)}
        item["common_available_geometry_variation"] = {mode: geometry_metrics(rows, shape, common_display) for mode, rows in zip(("before", "after"), versions)}
        for key in ("guidance_valid", "steering_valid", "displayed_available"):
            item[key+"_changes"] = {"gained": [a["frame"] for a, b in zip(*versions) if not a[key] and b[key]],
                                    "lost": [a["frame"] for a, b in zip(*versions) if a[key] and not b[key]]}
        item["target_frames"] = {str(frame): {mode: next(row for row in rows if row["frame"] == frame)
                                             for mode, rows in zip(("before", "after"), versions)} for frame in targets}
        for frame in targets:
            images = [cv2.imdecode(np.fromfile(output/mode/name/f"frame_{frame:06d}_rendered.png", np.uint8), cv2.IMREAD_COLOR) for mode in ("before", "after")]
            if all(value is not None for value in images):
                save_png(output/f"comparison_{name}_{frame:06d}.png", np.concatenate(images, axis=1))
        report["cases"][name] = item
    write_json(output/"comparison.json", report)
    print(json.dumps(clean({name: {mode: {key: stats[mode][key] for key in
                        ("frames", "guidance_valid", "steering_valid", "displayed_available", "angle_variation", "geometry_variation", "zero_angle_valid_frames")}
                        for mode in ("before", "after")} for name, stats in report["cases"].items()}), ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after", "compare"), required=True)
    parser.add_argument("--out", type=Path, default=RECORD/"validation")
    parser.add_argument("--cases", default="")
    args = parser.parse_args()
    selected = set(filter(None, args.cases.split(",")))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        compare(args.out, selected)
    else:
        run(args.mode, args.out, selected)


if __name__ == "__main__":
    main()
