"""Capture short real-video guidance inputs for deterministic CPU replay.

This development tool wraps the two existing guidance instances; it changes no
pipeline decisions. The pickle contains trusted local Python objects and is
intended only for this project's own diagnostic replay.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

import validate_corridor_stability_release as validation

APP, ROOT, RECORD = validation.APP, validation.ROOT, validation.RECORD


def tracker_state(tracker):
    return copy.deepcopy({name: value for name, value in vars(tracker).items() if name != "update"})


def capture(output, selected):
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(APP))
    import ruralav.config as config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    import torch
    config.DEFAULT_CONFIG = APP/"configs/default.yaml"
    torch.manual_seed(0)
    np.random.seed(0)
    hashes = validation.source_hashes(APP)
    cases = sorted((case for case in validation.CASES if not selected or case[0] in selected),
                   key=lambda case: {"wiper_sweep": 0, "reported_straight": 1, "sharp_bend": 2}[case[0]])
    report = {"cases": {}, "source_sha256": hashes}
    for stem in dict.fromkeys(case[1] for case in cases):
        video = ROOT/"02_原始数据/行车录像"/(stem+".mp4")
        source = VideoSource(video)
        pipe = Pipeline(config.load_config(), video, source.width, source.height)
        current = {}
        stages = {"preview": pipe.road_guidance, "primary": pipe.road_guidance_primary,
                  "selector": pipe.guidance_selector, "supported_motion": pipe.pavement_motion_guidance,
                  "corridor_steering": pipe.corridor_steering}
        if hasattr(pipe, "guidance_range"):
            stages["range_filter"] = pipe.guidance_range
        for kind, tracker in stages.items():
            original = tracker.update
            def wrapped(*args, _kind=kind, _tracker=tracker, _original=original, **kwargs):
                record = {"kind": _kind, "args": copy.deepcopy(args), "kwargs": copy.deepcopy(kwargs),
                          "cam": copy.deepcopy(getattr(_tracker, "cam", None)),
                          "state_before": tracker_state(_tracker)}
                if _kind in ("preview", "primary"):
                    record.update(road=copy.deepcopy(args[0]), t_s=args[1], speed_mps=args[2],
                                  occlusion_mask=copy.deepcopy(kwargs.get("occlusion_mask")),
                                  transform=copy.deepcopy(kwargs.get("transform")))
                result = _original(*args, **kwargs)
                record["output"] = copy.deepcopy(result)
                if _kind in ("preview", "primary"):
                    record["guidance_result"] = record["output"]
                current[_kind] = record
                return result
            tracker.update = wrapped
        for case in (case for case in cases if case[1] == stem):
            name, _, start, end, targets = case
            pipe.reset()
            source.seek(start)
            payload = {"cfg": copy.deepcopy(pipe.cfg), "selfcal": copy.deepcopy(pipe.selfcal),
                       "vehicle": copy.deepcopy(pipe.vehicle), "source_sha256": hashes,
                       "video": str(video), "case": case, "start": start, "end_exclusive": end, "frames": [],
                       "width": source.width, "height": source.height, "limitation": validation.LIMITATION}
            started = time.perf_counter()
            for index in range(start, end):
                frame, pixels = source.read()
                assert frame == index and pixels is not None
                current.clear()
                result = pipe.process(frame, source.time_of(frame), pixels)
                assert {"preview", "primary", "supported_motion", "selector", "corridor_steering"} <= set(current)
                payload["frames"].append({"frame": frame,
                    "inputs": {key: value for key, value in current.items() if key in ("preview", "primary")},
                    "stages": dict(current), "cam": copy.deepcopy(pipe.cam),
                    "motion": validation.scalar_fields(result.motion), "result": copy.deepcopy(result),
                    "summary": validation.row_from_result(result, pixels)})
                if (index-start+1) % 32 == 0:
                    print(f"capture {name}: {index-start+1}/{end-start}", flush=True)
            payload["source_sha256_end"] = validation.source_hashes(APP)
            payload["disk_source_changed_during_run"] = hashes != payload["source_sha256_end"]
            payload["wall_s"] = time.perf_counter()-started
            path = output if name == "wiper_sweep" else output.with_name(name+"_geometry.pkl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                pickle.dump(payload, stream, protocol=5)
            stats = {"path": str(path), "frames": len(payload["frames"]), "bytes": path.stat().st_size,
                     "wall_s": payload["wall_s"], "disk_source_changed_during_run": payload["disk_source_changed_during_run"]}
            report["cases"][name] = stats
            validation.write_json(output.with_suffix(".capture.json"), report)
            print(json.dumps(stats, ensure_ascii=False), flush=True)
            del payload
        source.close()
        del stages, pipe, source
        __import__("gc").collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def diagnose(path):
    sys.path.insert(0, str(APP))
    from ruralav.planning.road_guidance import VisibleRoadGuidance
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    targets = {2475, 2498, 2545, 2574}
    diagnostics = []
    for frame in payload["frames"]:
        if frame["frame"] not in targets:
            continue
        for kind, rec in frame["inputs"].items():
            road, state = rec["road"], rec["state_before"]
            tracker = VisibleRoadGuidance(payload["cfg"], rec["cam"], payload["selfcal"], payload["vehicle"])
            for name, value in state.items():
                setattr(tracker, name, copy.deepcopy(value))
            projection = road.path_camera if road.path_camera is not None else rec["cam"]
            scale = tracker._scale(road, projection)
            transported = tracker._transport(projection, scale, rec["transform"])
            hidden = rec["occlusion_mask"]
            age = rec["t_s"]-state["anchor_t"] if state["anchor_t"] is not None else None
            mask = road.support_mask
            half = .5*float((payload["vehicle"] or {}).get("width_m", tracker.options.get("width_m", 1.8)))+float(tracker.options.get("margin_m", .25))
            band_ok = (transported is not None and mask is not None and
                       tracker._checked_band(transported, half, projection, scale, np.asarray(mask), hidden) is not None)
            diagnostics.append({"frame": frame["frame"], "kind": kind, "road_usable": road.usable,
                "road_status": road.status, "road_reason": road.reason,
                "road_has_ref": road.ref_ground is not None, "road_has_support_mask": mask is not None,
                "has_occlusion": hidden is not None and bool(np.any(hidden)),
                "has_transform": rec["transform"] is not None,
                "has_tracked_points": state["tracked_points"] is not None,
                "tracked_t_matches_previous": state["tracked_t"] == state["previous_t"],
                "anchor_age_s": age, "transported": transported is not None,
                "transported_band_supported_outside_wiper": band_ok,
                "result_valid": rec["guidance_result"].valid,
                "result_reason": rec["guidance_result"].reason})
    report = {"capture": str(path), "disk_source_changed_during_capture": payload["disk_source_changed_during_run"],
              "source_sha256": payload["source_sha256"], "diagnostics": diagnostics}
    validation.write_json(path.with_suffix(".diagnostics.json"), report)
    print(json.dumps(validation.clean(diagnostics), ensure_ascii=False, indent=2))


def payload_paths(output, selected):
    return [(case[0], output if case[0] == "wiper_sweep" else output.with_name(case[0]+"_geometry.pkl"))
            for case in validation.CASES if not selected or case[0] in selected]


def replay(output, selected, destination, selection_hook=None, steering_return_rate=None):
    sys.path.insert(0, str(APP))
    from ruralav.config import load_config
    from ruralav.planning.road_guidance import VisibleRoadGuidance, PavementSupportedMotionGuidance
    from ruralav.planning.guidance_selection import RoadGuidanceSelector, GuidanceRangeFilter, select_current_guidance
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    report = {"source_sha256": validation.source_hashes(APP), "cases": {}, "limitation": validation.LIMITATION}
    for name, path in payload_paths(output, selected):
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        first = payload["frames"][0]
        cfg, selfcal, vehicle = copy.deepcopy(payload["cfg"]), payload["selfcal"], payload["vehicle"]
        latest = load_config()
        # Keep the captured video's camera/profile inputs; refresh the owning
        # planning configuration so replay follows today's shipped settings.
        cfg["road_guidance"].update(latest["road_guidance"])
        cfg["steering_wheel"]["corridor_control"].update(latest["steering_wheel"]["corridor_control"])
        stages = {"preview": VisibleRoadGuidance(cfg, first["inputs"]["preview"]["cam"], selfcal, vehicle),
                  "primary": VisibleRoadGuidance(cfg, first["inputs"]["primary"]["cam"], selfcal, vehicle),
                  "selector": RoadGuidanceSelector(),
                  "supported_motion": PavementSupportedMotionGuidance(cfg, first["stages"]["supported_motion"]["cam"], selfcal, vehicle),
                  "corridor_steering": CorridorSteeringEstimator(cfg, vehicle=vehicle),
                  "range_filter": GuidanceRangeFilter(cfg, payload["height"])}
        # Restore the captured reset state, including any model parameters
        # selected by the original Pipeline constructor. Later frames advance
        # sequentially; their stored state is not used to overwrite replay.
        for kind, tracker in stages.items():
            if kind in first["stages"]:
                for key, value in first["stages"][kind]["state_before"].items():
                    setattr(tracker, key, copy.deepcopy(value))
        for kind in ("preview", "primary", "range_filter", "supported_motion"):
            stages[kind].options = cfg["road_guidance"]
        stages["supported_motion"].visible.options = {**cfg["road_guidance"],
            "max_lateral_adjustment_m": 0., "geometry_tau_s": 0.,
            "lateral_continuity_weight": 0., "confirmation_recovery_s": 0.}
        stages["corridor_steering"].options = cfg["steering_wheel"]["corridor_control"]
        stages["corridor_steering"].return_rate = cfg["steering_wheel"]["corridor_control"]["return_rate_limit_deg_s"]
        if steering_return_rate is not None:
            stages["corridor_steering"].return_rate = steering_return_rate
        rows, differences = [], []
        started = time.perf_counter()
        for frame in payload["frames"]:
            current = {}
            for kind in ("preview", "primary"):
                rec = frame["inputs"][kind]
                stages[kind].cam = copy.deepcopy(rec["cam"])
                current[kind] = stages[kind].update(*copy.deepcopy(rec["args"]), **copy.deepcopy(rec["kwargs"]))
            timestamp = frame["result"].t_s
            guidance = stages["selector"].update(current["primary"], current["preview"], timestamp)
            rec = frame["stages"]["supported_motion"]
            supported = stages["supported_motion"]
            supported.cam = copy.deepcopy(rec["cam"])
            supported.visible.cam = supported.cam
            supplement = supported.update(*copy.deepcopy(rec["args"]), **copy.deepcopy(rec["kwargs"]))
            guidance = select_current_guidance(guidance, supplement, cfg)
            if selection_hook is not None:
                guidance = selection_hook(guidance, supplement, frame)
            if "range_filter" in frame["stages"]:
                guidance = stages["range_filter"].update(guidance, timestamp)
            prediction = copy.deepcopy(frame["result"].prediction)
            turn = stages["corridor_steering"].update(prediction, timestamp, guidance)
            result = replace(frame["result"], road_guidance=guidance, steering_wheel_turn=turn)
            row = validation.row_from_result(result, np.zeros((1, 1, 3), np.uint8))
            row["input_sha256"] = frame["summary"]["input_sha256"]
            rows.append(row)
            original = frame["summary"]
            changed = []
            for key in ("steering_valid", "steering_angle_deg", "guidance_valid", "guidance_source", "displayed_polygon_px"):
                a, b = row[key], original[key]
                if isinstance(a, (str, bool)) or a is None or b is None:
                    same = a == b
                else:
                    same = np.shape(a) == np.shape(b) and np.allclose(a, b, atol=1e-8, rtol=1e-8)
                if not same:
                    changed.append(key)
            if changed:
                differences.append({"frame": frame["frame"], "fields": changed})
        stats = validation.metrics(rows, (payload["height"], payload["width"]))
        stats.update(cpu_replay_wall_s=time.perf_counter()-started, capture_path=str(path),
                     replay_changed_frames=differences,
                     capture_source_equals_current=payload["source_sha256"] == report["source_sha256"])
        validation.write_json(destination/name/"observations.json", rows)
        validation.write_json(destination/name/"metrics.json", stats)
        report["cases"][name] = stats
        validation.write_json(destination/"summary.json", report)
        print(f"CPU replay {name}: {stats['guidance_valid']['frames']}/{stats['frames']} guidance; "
              f"{len(differences)} frames differ from captured output; {stats['cpu_replay_wall_s']:.1f}s", flush=True)


def export_capture(output, selected, destination):
    """Materialize captured full-pipeline outputs without rerunning inference."""
    sys.path.insert(0, str(APP))
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    report = {"mode": "after", "source_root": str(APP), "cases": {}, "videos": {},
              "limitation": validation.LIMITATION, "method": "full_pipeline_capture; no CPU replay substitution"}
    for name, path in payload_paths(output, selected):
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        assert not payload["disk_source_changed_during_run"], "capture source changed"
        report["source_sha256"] = payload["source_sha256"]
        rows = [frame["summary"] for frame in payload["frames"]]
        stats = validation.metrics(rows, (payload["height"], payload["width"]))
        stats["wall_s"] = payload["wall_s"]
        targets = payload["case"][4]
        stats["target_frames"] = {str(row["frame"]): row for row in rows if row["frame"] in targets}
        validation.write_json(destination/name/"observations.json", rows)
        validation.write_csv(destination/name/"observations.csv", rows)
        validation.write_json(destination/name/"metrics.json", stats)
        report["cases"][name] = stats
        source = VideoSource(payload["video"])
        video = Path(payload["video"])
        status = video.stat()
        report["videos"][video.stem] = {"path": str(video), "bytes": status.st_size, "mtime_ns": status.st_mtime_ns,
                                        "fps": source.fps, "width": source.width, "height": source.height}
        first_wiper = next((frame["frame"] for frame in payload["frames"] if frame["result"].wiper_active), None)
        for frame in payload["frames"]:
            if frame["frame"] not in targets and frame["frame"] != first_wiper:
                continue
            source.seek(frame["frame"])
            index, pixels = source.read()
            assert index == frame["frame"]
            assert validation.row_from_result(frame["result"], pixels)["input_sha256"] == frame["summary"]["input_sha256"]
            prefix = destination/name/f"frame_{index:06d}"
            validation.save_png(prefix.with_name(prefix.name+"_raw.png"), pixels)
            renderer = Renderer(payload["cfg"], frame["cam"])
            validation.save_png(prefix.with_name(prefix.name+"_rendered.png"), renderer.draw(pixels, frame["result"], {"bev": False}))
            validation.write_json(prefix.with_suffix(".json"), frame["summary"])
        source.close()
        validation.write_json(destination/"summary.json", report)
        print(f"Exported captured {name}: {len(rows)} full-pipeline frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("capture", "diagnose", "replay", "export"), default="capture")
    parser.add_argument("--out", type=Path, default=RECORD/"rain_geometry.pkl")
    parser.add_argument("--cases", default="")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.out, set(filter(None, args.cases.split(","))))
    elif args.mode == "diagnose":
        diagnose(args.out)
    elif args.mode == "replay":
        replay(args.out, set(filter(None, args.cases.split(","))), args.destination or RECORD/"validation/cpu_replay_final")
    else:
        export_capture(args.out, set(filter(None, args.cases.split(","))), args.destination or RECORD/"validation/after")


if __name__ == "__main__":
    main()
