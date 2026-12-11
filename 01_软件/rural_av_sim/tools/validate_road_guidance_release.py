"""Compare frozen v0.17 motion bands with visible-road guidance on video windows.

Run each mode in a separate Python process. These development-video checks
measure availability, source consistency and road support, not steering error.
The left-road interval below is a screenshot-based diagnostic, not CAN truth.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import fields, is_dataclass
import gc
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
RECORD = ROOT / "07_整理记录/道路约束走廊与转角_v0.18.0_20261109"
BASELINE = RECORD / "修改前_v0.17.0"
CASES = (
    ("reported_slow_approach", "云E29415_1", 4560, 4896, (4687, 4738, 4789, 4814)),
    ("normal_oncoming", "云E29415_1", 720, 816, (800,)),
    ("reported_exit", "云E29415_1", 4896, 5024, (4960,)),
    ("sharp_bend", "云E29729_2", 1760, 1888, (1832,)),
    ("stop_29415_2", "云E29415_2", 5808, 5872, (5864,)),
)
LIMITATION = ("Development videos; no synchronized steering/trajectory truth. The reported "
              "4780..4820 interval has a visually leftward road; direction disagreement is a "
              "diagnostic, not measured steering error. Road guidance is separate from timed motion.")
clean, finite = common.clean, common.finite
write_json, write_csv, save_png, sha = common.write_json, common.write_csv, common.save_png, common.sha


def scalar_fields(value):
    if value is None:
        return {}
    names = [item.name for item in fields(value)] if is_dataclass(value) else vars(value)
    return clean({name: getattr(value, name) for name in names
                  if getattr(value, name) is None
                  or isinstance(getattr(value, name), (str, bool, int, float, np.generic))})


def area(polygon):
    import cv2
    if polygon is None:
        return 0.
    points = np.asarray(polygon, np.float32)
    return float(abs(cv2.contourArea(points))) if points.ndim == 2 and len(points) >= 3 else 0.


def mask_support(polygon, mask, width, height):
    """Diagnostic support only: preview and displayed-road masks may differ."""
    import cv2
    if polygon is None or mask is None:
        return None
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size:
        return None
    h, w = mask.shape
    raster = np.zeros((h, w), np.uint8)
    scaled = np.rint(np.asarray(polygon) * [w / width, h / height]).astype(np.int32)
    cv2.fillPoly(raster, [scaled], 1)
    selected = raster > 0
    return float(np.mean(mask[selected] > .5)) if selected.any() else None


def row_from_result(result, pipe):
    prediction, turn, road = result.prediction, result.vehicle_turn, result.road
    guidance = getattr(result, "road_guidance", None)
    displayed = result.displayed_corridor_px
    guide_scalars = scalar_fields(guidance)
    row = dict(
        frame=result.frame_idx, t_s=result.t_s,
        steering_valid=turn.valid, steering_angle_deg=turn.angle_deg,
        steering_raw_angle_deg=turn.raw_angle_deg, steering_direction=turn.direction,
        steering_source=turn.source, steering_corridor_source=getattr(turn, "corridor_source", ""),
        steering_status=turn.status, steering_note=turn.note,
        steering_target_x_m=turn.corridor_target_x_m,
        steering_target_y_m=turn.corridor_target_y_m,
        steering_lookahead_m=turn.corridor_lookahead_m,
        road_status=road.status, road_confidence=road.confidence,
        road_source=road.geometry_source, road_conf_parts=road.conf_parts,
        road_ref_ground=road.ref_ground,
        guidance=guide_scalars,
        guidance_valid=bool(guidance is not None and getattr(guidance, "valid", False)),
        guidance_source=getattr(guidance, "source", "unavailable"),
        guidance_reason=getattr(guidance, "reason", ""),
        guidance_center_ground_m=getattr(guidance, "center_ground", None),
        guidance_polygon_ground_m=getattr(guidance, "polygon_ground", None),
        guidance_polygon_px=getattr(guidance, "polygon_px", None),
        prediction=scalar_fields(prediction),
        prediction_valid=prediction.valid, prediction_source=prediction.source,
        prediction_horizon_s=prediction.horizon_s, prediction_speed_mps=prediction.speed_mps,
        prediction_forward_m=prediction.displacement_forward_m,
        prediction_left_m=prediction.displacement_left_m,
        prediction_center_ground_m=prediction.center_ground,
        prediction_polygon_ground_m=prediction.polygon_ground,
        time_corridor_px=result.corridor_px,
        time_corridor_available=result.corridor_px is not None,
        displayed_corridor_available=displayed is not None,
        displayed_corridor_source=result.displayed_corridor_source,
        displayed_corridor_px=displayed, displayed_corridor_area_px2=area(displayed),
        displayed_support_in_road_mask=mask_support(displayed, road.support_mask, pipe.W, pipe.H),
        raw_observed_speed_mps=pipe.speed.observed_at(result.t_s)[0],
        motion=scalar_fields(result.motion), steering=scalar_fields(turn),
    )
    row.update({"guidance_"+key: value for key, value in guide_scalars.items()})
    return clean(row)


def metrics(rows):
    left = [row for row in rows if 4780 <= row["frame"] <= 4820]
    stopped = [row for row in rows if finite(row["raw_observed_speed_mps"])
               and row["raw_observed_speed_mps"] <= .05]
    return dict(
        frames=len(rows), steering_valid=sum(row["steering_valid"] for row in rows),
        guidance_valid=sum(row["guidance_valid"] for row in rows),
        time_corridor_available=sum(row["time_corridor_available"] for row in rows),
        displayed_corridor_available=sum(row["displayed_corridor_available"] for row in rows),
        longest_steering_missing_frames=common.longest_missing(rows, "steering_valid"),
        longest_display_missing_frames=common.longest_missing(rows, "displayed_corridor_available"),
        display_sources=dict(Counter(row["displayed_corridor_source"] for row in rows)),
        steering_invalid_reasons=dict(Counter(row["steering_note"] for row in rows if not row["steering_valid"])),
        guidance_invalid_reasons=dict(Counter(row["guidance_reason"] for row in rows if not row["guidance_valid"])),
        displayed_area_px2=common.quantiles([row["displayed_corridor_area_px2"] for row in rows
                                           if row["displayed_corridor_available"]]),
        displayed_support_in_road_mask=common.quantiles([row["displayed_support_in_road_mask"] for row in rows
                                                       if finite(row["displayed_support_in_road_mask"])]),
        visually_left_interval=dict(frames=len(left), steering_valid=sum(row["steering_valid"] for row in left),
            valid_right_direction_frames=[row["frame"] for row in left
                                          if row["steering_valid"] and row["steering_direction"] == "right"],
            valid_negative_angle_frames=[row["frame"] for row in left
                                         if row["steering_valid"] and row["steering_angle_deg"] < -8.]),
        stopped=dict(frames=len(stopped), steering_valid=sum(row["steering_valid"] for row in stopped),
                     displayed_corridor_available=sum(row["displayed_corridor_available"] for row in stopped)),
    )


def assert_number(actual, expected, context):
    if finite(expected):
        assert actual != "" and math.isclose(float(actual), expected, abs_tol=1e-6), context
    else:
        assert actual == "", context


def check_exports(destination, rows):
    checks, guidance_columns = 0, set()
    for filename in ("frames.csv", "prediction.csv", "steering.csv"):
        with (destination / filename).open(encoding="utf-8-sig", newline="") as stream:
            exported = list(csv.DictReader(stream))
        assert len(exported) == len(rows), filename
        for actual, expected in zip(exported, rows):
            assert None not in actual and int(actual["frame"]) == expected["frame"], filename
            if "steering_wheel_valid" in actual:
                assert int(actual["steering_wheel_valid"]) == int(expected["steering_valid"])
                assert_number(actual["steering_wheel_angle_deg"], expected["steering_angle_deg"], filename)
                checks += 2
            for column, key in (("prediction_horizon_s", "prediction_horizon_s"),
                                ("prediction_forward_m", "prediction_forward_m"),
                                ("prediction_left_m", "prediction_left_m"),
                                ("prediction_speed_mps", "prediction_speed_mps")):
                if column in actual:
                    assert_number(actual[column], expected[key], (filename, column))
                    checks += 1
            if "corridor_display_source" in actual:
                assert actual["corridor_display_source"] == expected["displayed_corridor_source"]
                assert int(actual["corridor_display_available"]) == int(expected["displayed_corridor_available"])
                checks += 2
            if "steering_corridor_source" in actual:
                assert actual["steering_corridor_source"] == expected["steering_corridor_source"]
                checks += 1
            # Capture every new scalar guidance field shared by the dataclass
            # and CSV schema; baseline files legitimately have no such fields.
            for field, value in expected["guidance"].items():
                column = next((prefix + field for prefix in ("road_guidance_", "guidance_")
                               if prefix + field in actual), None)
                if column is None:
                    continue
                guidance_columns.add(column)
                if isinstance(value, bool):
                    assert actual[column] == str(int(value)), (filename, column)
                elif isinstance(value, str):
                    assert actual[column] == value, (filename, column)
                elif finite(value):
                    assert_number(actual[column], value, (filename, column))
                checks += 1
    return {"files_checked": 3, "rows_checked": len(rows) * 3, "scalar_checks": checks,
            "guidance_columns_checked": sorted(guidance_columns), "consistent": True}


def run_case(pipe, source, renderer, case, destination):
    from ruralav.export import FrameCSV, PredictionCSV, SteeringCSV
    name, stem, start, end, targets = case
    destination.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(start)
    write_json(destination / "context.json", {"case": case, "config": pipe.cfg,
        "calibration": pipe.calib, "selfcal": pipe.selfcal, "description": pipe.describe()})
    writers = [FrameCSV(destination / "frames.csv", 12), PredictionCSV(destination / "prediction.csv"),
               SteeringCSV(destination / "steering.csv")]
    rows = []
    try:
        for index in range(start, end):
            frame, pixels = source.read()
            assert frame == index and pixels is not None
            original = pixels.copy()
            result = pipe.process(frame, source.time_of(frame), pixels)
            assert np.array_equal(original, pixels), "pipeline mutated original video frame"
            row = row_from_result(result, pipe)
            assert row["steering_valid"] == finite(row["steering_angle_deg"])
            writers[0].write(result, result.timing_ms)
            for writer in writers[1:]:
                writer.write(result)
            if index in targets:
                import pickle
                with (destination / f"frame_{index:06d}_result.pkl").open("wb") as stream:
                    pickle.dump((result, pipe.cam), stream, protocol=5)
                save_png(destination / f"frame_{index:06d}_raw.png", pixels)
                save_png(destination / f"frame_{index:06d}_rendered.png", renderer.draw(pixels, result, {"bev": False}))
                write_json(destination / f"frame_{index:06d}.json", row)
            rows.append(row)
            if (index - start + 1) % 64 == 0:
                print(f"{name}: {index-start+1}/{end-start}", flush=True)
    finally:
        for writer in writers:
            writer.close()
    write_json(destination / "observations.json", rows)
    write_csv(destination / "observations.csv", rows)
    result = metrics(rows)
    result["exports"] = check_exports(destination, rows)
    result["targets"] = {str(row["frame"]): row for row in rows if row["frame"] in targets}
    write_json(destination / "metrics.json", result)
    return result


def source_hashes(root):
    paths = sorted([*root.glob("ruralav/**/*.py"), *root.glob("configs/*.yaml")])
    return {str(path.relative_to(root)): sha(path) for path in paths}


def run(mode, output, selected):
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    source_root = BASELINE if mode == "before" else APP
    sys.path.insert(0, str(source_root))
    import ruralav.config as config
    config.DEFAULT_CONFIG = source_root / "configs/default.yaml"
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    import torch
    hashes = source_hashes(source_root)
    summary_path = output / mode / "summary.json"
    report = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"cases": {}, "videos": {}}
    report.update(mode=mode, source_root=str(source_root), source_sha256=hashes, limitation=LIMITATION)
    cases = [case for case in CASES if not selected or case[0] in selected]
    for stem in dict.fromkeys(case[1] for case in cases):
        path = ROOT / "02_原始数据/行车录像" / (stem + ".mp4")
        original_stat = path.stat()
        source = VideoSource(path)
        report["videos"][stem] = dict(path=str(path), bytes=original_stat.st_size,
            mtime_ns=original_stat.st_mtime_ns, fps=source.fps, width=source.width, height=source.height)
        pipe = Pipeline(config.load_config(), path, source.width, source.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        for case in (item for item in cases if item[1] == stem):
            started = time.perf_counter()
            stats = run_case(pipe, source, renderer, case, output / mode / case[0])
            stats.update(wall_s=time.perf_counter() - started, source_sha256=hashes)
            report["cases"][case[0]] = stats
            write_json(summary_path, report)
            print(f"DONE {mode} {case[0]}: angle {stats['steering_valid']}/{stats['frames']}; "
                  f"display {stats['displayed_corridor_available']}/{stats['frames']}", flush=True)
        source.close()
        current_stat = path.stat()
        assert (current_stat.st_size, current_stat.st_mtime_ns) == (original_stat.st_size, original_stat.st_mtime_ns)
        del pipe, source, renderer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert hashes == source_hashes(source_root), "source changed during validation"
    write_json(summary_path, report)


def equal_numeric(a, b):
    if a is None or b is None:
        return a is b
    try:
        return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), atol=1e-8, rtol=1e-8, equal_nan=True))
    except (TypeError, ValueError):
        return a == b


def compare(output, selected):
    import cv2
    summaries = [json.loads((output / mode / "summary.json").read_text(encoding="utf-8"))
                 for mode in ("before", "after")]
    report = {"limitation": LIMITATION, "cases": {}}
    available = summaries[0]["cases"].keys() & summaries[1]["cases"].keys()
    compact = {}
    for case in CASES:
        name, stem, _, _, targets = case
        if name not in available or selected and name not in selected:
            continue
        assert summaries[0]["videos"][stem] == summaries[1]["videos"][stem], "video context changed"
        paired = [json.loads((output / mode / name / "observations.json").read_text(encoding="utf-8"))
                  for mode in ("before", "after")]
        assert [row["frame"] for row in paired[0]] == [row["frame"] for row in paired[1]]
        item = {mode: metrics(rows) for mode, rows in zip(("before", "after"), paired)}
        unchanged_fields = ("prediction_valid", "prediction_source", "prediction_horizon_s",
            "prediction_speed_mps", "prediction_forward_m", "prediction_left_m", "prediction_center_ground_m",
            "prediction_polygon_ground_m", "time_corridor_px")
        item["timed_prediction_changed_frames"] = {key: [a["frame"] for a, b in zip(*paired)
            if not equal_numeric(a[key], b[key])] for key in unchanged_fields}
        item["timed_prediction_unchanged"] = not any(item["timed_prediction_changed_frames"].values())
        for key in ("steering_valid", "guidance_valid", "displayed_corridor_available"):
            item[key + "_changes"] = dict(gained=[a["frame"] for a, b in zip(*paired) if not a[key] and b[key]],
                                           lost=[a["frame"] for a, b in zip(*paired) if a[key] and not b[key]])
        item["target_frames"] = {str(frame): {mode: next(row for row in rows if row["frame"] == frame)
                                  for mode, rows in zip(("before", "after"), paired)} for frame in targets}
        for frame in targets:
            images = [cv2.imdecode(np.fromfile(output / mode / name / f"frame_{frame:06d}_rendered.png", np.uint8),
                                  cv2.IMREAD_COLOR) for mode in ("before", "after")]
            if all(image is not None for image in images):
                save_png(output / f"comparison_{name}_{frame:06d}.png", np.concatenate(images, axis=1))
        report["cases"][name] = item
        compact[name] = {mode: {key: item[mode][key] for key in
            ("frames", "steering_valid", "guidance_valid", "displayed_corridor_available")}
            for mode in ("before", "after")}
        compact[name]["timed_prediction_unchanged"] = item["timed_prediction_unchanged"]
        compact[name]["right_labels_in_visually_left_interval"] = {
            mode: len(item[mode]["visually_left_interval"]["valid_right_direction_frames"])
            for mode in ("before", "after")}
    write_json(output / "comparison.json", report)
    write_json(output / "comparison_summary.json", compact)
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("before", "after", "compare"))
    parser.add_argument("--out", type=Path, default=RECORD / "validation")
    parser.add_argument("--cases", default="", help="Comma-separated case names; empty runs all five")
    args = parser.parse_args()
    selected = set(filter(None, args.cases.split(",")))
    unknown = selected - {case[0] for case in CASES}
    if unknown:
        parser.error(f"Unknown cases: {sorted(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        compare(args.out, selected)
    else:
        run(args.mode, args.out, selected)


if __name__ == "__main__":
    main()
