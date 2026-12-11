"""Same-frame bend corridor regression, with optional local planner captures."""
from __future__ import annotations

import argparse
import copy
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import validate_corridor_stability_release as validation

APP = Path(__file__).resolve().parents[1]
RECORD = APP.parents[1]/"07_整理记录/弯道走廊完整性_v0.18.2_20261109"
CASES = (
    ("reported_right", "云E29415_1", 5936, 6096, (5997, 6052)),
    ("reported_left", "云E29415_1", 6656, 6800, (6729,)),
    ("straight_control", "云E29415_1", 5008, 5104, (5096,)),
    ("wiper_control", "云E29415_1", 2432, 2592, (2508,)),
    ("sharp_control", "云E29729_2", 1760, 1888, (1832,)),
)


def run_case(pipe, source, renderer, case, destination):
    """Retain exact planner inputs without rerunning GPU inference for probes."""
    import ruralav.pipeline as pipeline_module
    name, _, start, end, targets = case
    destination.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(start)
    validation.write_json(destination/"context.json", {
        "case": case, "config": pipe.cfg, "calibration": pipe.calib,
        "selfcal": pipe.selfcal, "description": pipe.describe()})
    capture = destination.parent.name == "before" and name.startswith("reported")
    current, frames, originals = {}, [], []
    original_preview = pipeline_module.preview_road
    if capture:
        def preview(*args, **kwargs):
            current["preview_args"] = copy.deepcopy(args)
            current["preview_kwargs"] = copy.deepcopy(kwargs)
            return original_preview(*args, **kwargs)
        pipeline_module.preview_road = preview
    for key, tracker in (("primary", pipe.road_guidance_primary), ("preview", pipe.road_guidance),
                         ("motion", pipe.pavement_motion_guidance.visible)):
        original = tracker.update
        originals.append((tracker, original))
        def wrapped(*args, _key=key, _original=original, **kwargs):
            current[_key] = dict(args=copy.deepcopy(args) if capture else args,
                                 kwargs=copy.deepcopy(kwargs) if capture else kwargs)
            output = _original(*args, **kwargs)
            current[_key]["output"] = copy.deepcopy(output) if capture else output
            return output
        tracker.update = wrapped
    rows = []
    try:
        for index in range(start, end):
            frame, pixels = source.read()
            assert frame == index and pixels is not None
            current.clear()
            result = pipe.process(frame, source.time_of(frame), pixels)
            row = validation.row_from_result(result, pixels)
            guide = result.road_guidance
            row["guidance_length_m"] = guide.distance_m if guide.valid else None
            row["display_height_px"] = float(np.ptp(guide.polygon_px[:, 1])) if guide.valid else None
            if guide.valid:
                import cv2
                branch = "motion" if guide.source == "pavement_supported_motion_preview" else pipe.guidance_selector.branch
                rec = current[branch]
                mask = np.asarray(rec["args"][0].support_mask) > 0
                if guide.source == "wiper_road_guidance":
                    hidden = np.asarray(rec["kwargs"]["occlusion_mask"], np.uint8)
                    mask |= cv2.resize(hidden, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                polygon = np.asarray(guide.polygon_px)
                raster = np.zeros(mask.shape, np.uint8)
                cv2.fillPoly(raster, [np.rint(polygon*[mask.shape[1]/source.width, mask.shape[0]/source.height]).astype(np.int32)], 1)
                covered = raster > 0
                fraction = float(np.mean(mask[covered]))
                interior_ok = bool(np.all(mask[cv2.erode(raster, np.ones((3, 3), np.uint8)) > 0]))
                n = len(guide.center_ground)
                widths = np.linalg.norm(guide.polygon_ground[:n]-guide.polygon_ground[n:][::-1], axis=1)
                assert np.allclose(widths, guide.width_m, atol=1e-6), (index, "width changed")
                assert fraction >= .99 and interior_ok, (index, branch, fraction, interior_ok)
                row.update(current_band_support=fraction, current_band_interior_supported=interior_ok)
            rows.append(row)
            if capture:
                frames.append(dict(frame=frame, inputs=copy.deepcopy(current),
                    result=copy.deepcopy(result), cam=copy.deepcopy(pipe.cam)))
            if index in targets:
                validation.save_png(destination/f"frame_{index:06d}_raw.png", pixels)
                validation.save_png(destination/f"frame_{index:06d}_rendered.png",
                                    renderer.draw(pixels, result, {"bev": False}))
                validation.write_json(destination/f"frame_{index:06d}.json", row)
            if (index-start+1) % 32 == 0:
                print(f"{name}: {index-start+1}/{end-start}", flush=True)
        validation.write_json(destination/"observations.json", rows)
        validation.write_csv(destination/"observations.csv", rows)
        stats = validation.metrics(rows, (source.height, source.width))
        stats["length_m"] = validation.common.quantiles([r["guidance_length_m"] for r in rows
                                                       if r["guidance_length_m"] is not None])
        stats["display_height_px"] = validation.common.quantiles([r["display_height_px"] for r in rows
                                                                 if r["display_height_px"] is not None])
        stats["target_frames"] = {str(r["frame"]): r for r in rows if r["frame"] in targets}
        validation.write_json(destination/"metrics.json", stats)
        if capture:
            with (destination/"planner_inputs.pkl").open("wb") as stream:
                pickle.dump(dict(cfg=pipe.cfg, selfcal=pipe.selfcal, vehicle=pipe.vehicle,
                                 frames=frames), stream, protocol=5)
        return stats
    finally:
        pipeline_module.preview_road = original_preview
        for tracker, original in originals:
            tracker.update = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after", "compare", "replay"), required=True)
    parser.add_argument("--cases", default="")
    parser.add_argument("--out", type=Path, default=RECORD/"validation")
    args = parser.parse_args()
    validation.BASELINE = RECORD/"修改前_v0.18.1"
    validation.CASES = CASES
    validation.run_case = run_case
    selected = set(filter(None, args.cases.split(",")))
    if args.mode == "replay":
        replay(args.out, selected)
    elif args.mode == "compare":
        validation.compare(args.out, selected)
    else:
        validation.run(args.mode, args.out, selected)


def replay(output, selected):
    sys.path.insert(0, str(APP))
    from dataclasses import replace
    from ruralav.config import load_config
    from ruralav.pipeline import _guidance_road_and_occlusion
    from ruralav.perception.preview_verge import preview_road
    from ruralav.planning.road_guidance import VisibleRoadGuidance, PavementSupportedMotionGuidance
    from ruralav.planning.guidance_selection import RoadGuidanceSelector, RoadMotionGuidanceSelector, GuidanceRangeFilter
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    for case in CASES:
        name = case[0]
        if not name.startswith("reported") or selected and name not in selected:
            continue
        with (output/"before"/name/"planner_inputs.pkl").open("rb") as stream:
            payload = pickle.load(stream)
        cfg = payload["cfg"]
        cfg["road_guidance"].update(load_config()["road_guidance"])
        first = payload["frames"][0]
        camera = first["cam"]
        primary = VisibleRoadGuidance(cfg, camera, payload["selfcal"], payload["vehicle"], stabilize_extent=False)
        preview = VisibleRoadGuidance(cfg, camera, payload["selfcal"], payload["vehicle"], stabilize_extent=False)
        motion = PavementSupportedMotionGuidance(cfg, camera, payload["selfcal"], payload["vehicle"], stabilize_extent=False)
        selector = RoadGuidanceSelector()
        source_selector = RoadMotionGuidanceSelector()
        ranges = GuidanceRangeFilter(cfg, camera.height)
        steering = CorridorSteeringEstimator(cfg, vehicle=payload["vehicle"])
        rows, stage_reasons = [], []
        for f in payload["frames"]:
            inputs, result = f["inputs"], f["result"]
            args, kwargs = inputs["preview_args"], inputs["preview_kwargs"]
            geometry = preview_road(*args, **kwargs)
            frame_road, hidden = _guidance_road_and_occlusion(geometry, args[3],
                inputs["preview"]["kwargs"]["occlusion_mask"], result.obstacles, camera.width, camera.height)
            timestamp, speed = inputs["primary"]["args"][1:]
            for tracker in (primary, preview, motion):
                tracker.cam = f["cam"]
            motion.visible.cam = f["cam"]
            a = primary.update(*inputs["primary"]["args"], **inputs["primary"]["kwargs"])
            b = preview.update(frame_road, timestamp, speed, occlusion_mask=hidden,
                               transform=inputs["preview"]["kwargs"]["transform"])
            guide = selector.update(a, b, timestamp)
            supplement = motion.update(result.prediction, timestamp, (args[3] >= .5).astype(np.uint8), speed)
            guide = ranges.update(source_selector.update(guide, supplement, cfg, timestamp), timestamp)
            turn = steering.update(result.prediction, timestamp, guide)
            row = validation.row_from_result(replace(result, road_guidance=guide, steering_wheel_turn=turn),
                                             np.zeros((1, 1, 3), np.uint8))
            rows.append(row)
            stage_reasons.append((f["frame"], a.reason, b.reason, supplement.reason))
        destination = output/"replay"/name
        validation.write_json(destination/"observations.json", rows)
        validation.write_json(destination/"stage_reasons.json", stage_reasons)
        stats = validation.metrics(rows, (camera.height, camera.width))
        validation.write_json(destination/"metrics.json", stats)
        print(name, "valid", stats["guidance_valid"], flush=True)
        for target in case[4]:
            row = next(r for r in rows if r["frame"] == target)
            print(target, row["guidance_valid"], row["guidance_reason"], row["guidance"]["distance_m"],
                  row["guidance_center_ground"][0] if row["guidance_center_ground"] else None, flush=True)


if __name__ == "__main__":
    main()
