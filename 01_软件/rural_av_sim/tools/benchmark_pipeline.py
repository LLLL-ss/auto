"""Replay an isolated Ascend kit with the production camera pipeline, no vehicle I/O."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import chain
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))


def reset_replay(pipe):
    """Start each comparison with the same tie-breaks between verified free exits."""
    pipe.reset()
    if pipe.roaming is not None:
        pipe.roaming.rng.seed(0)


def match_camera_geometry(cfg, reference):
    """Match only the lens calibration and scan grid for the same RGB recording."""
    cfg["calibration"] = deepcopy(reference["calibration"])
    for key in ("horizon_margin_ratio", "roi_bottom_ratio", "scan_rows"):
        cfg["road"][key] = reference["road"][key]
    cfg["road"]["fit"]["x_max_h"] = reference["road"]["fit"]["x_max_h"]


# A matching advisory alone cannot establish the same stop/restart behavior.
SAFETY_FIELDS = ("crosswalk_only", "crosswalk", "blocker_kind", "observation_age_s",
                 "turning", "unresolved_amber", "amber_panel_at", "amber_panel_verified",
                 "guidance_age_s", "vehicle_anchored",
                 "in_corridor", "distant_stop_candidate", "decision", "advice_reason",
                 "raw_speed_mps", "speed_mps", "lamps", "green_pair_frames", "stop_age_s",
                 "stop_bar_m", "queue_guard", "obstacle_evidence", "refinement", "refinement_adopted")


def _finite_or_none(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _obstacle_evidence(out):
    # A tracker can assign different numeric IDs on a fresh process. Preserve
    # which observation blocked motion, including changes within one class.
    rows = [dict(cls=ob.cls, box=list(map(float, ob.box)), source=ob.detection_source,
                 classification=ob.classification_source, age_s=_finite_or_none(ob.observation_age_s),
                 corridor=bool(ob.in_corridor), outside_lane=bool(ob.lane_outside),
                 blocker=i == out.advisory.blocker_index, clear_kind=ob.clear_kind,
                 low_profile_confirmed=bool(ob.low_profile_confirmed), pass_side=ob.pass_side,
                 compact_ground_match=bool(ob.compact_ground_match),
                 compact_multiview=bool(ob.compact_multiview),
                 compact_box=list(map(float, ob.compact_box)) if ob.compact_box is not None else None,
                 distance_status=ob.distance_status, distance_m=_finite_or_none(ob.distance_m),
                 distance_conflict=bool(ob.distance_conflict))
            for i, ob in enumerate(out.obstacles)]
    return sorted(rows, key=lambda row: (row["cls"], row["box"], row["source"], row["blocker"]))


def trace_frame(frame, out, cfg):
    """Compare the selected wheel target before actuator scaling or any vehicle I/O."""
    from ruralav.planning.steering_wheel import steer_basis

    turn, guide = out.steering_wheel_turn, out.road_guidance
    basis = steer_basis(out, cfg["vehicle"], cfg["steering_wheel"]["steering_ratio"])
    stop = out.signal.stop
    guard = getattr(out.signal, 'queue_guard', None)
    gap = stop.distance_m if stop is not None else math.nan
    decision = getattr(out.advisory, "decision", None)
    if decision is not None:
        limit = getattr(decision, 'visible_braking_speed_mps', None)
        decision = dict(initial_state=decision.initial_state, initial_reason=decision.initial_reason,
                        constraints=list(decision.constraints), signal_pending=bool(decision.signal_pending),
                        waiting_for_green=bool(decision.waiting_for_green))
        if limit is not None:
            decision["visible_braking_speed_mps"] = _finite_or_none(limit)
    return dict(frame=frame, light=out.signal.state, raw_light=out.signal.raw_state, advice=out.advisory.state,
                decision=decision, advice_reason=out.advisory.reason,
                raw_speed_mps=_finite_or_none(out.prediction.raw_speed_mps),
                speed_mps=_finite_or_none(out.prediction.speed_mps),
                lamps=sorted([lamp.color, lamp.shape, bool(lamp.relevant)] for lamp in out.signal.lamps),
                green_pair_frames=int(out.signal.green_pair_frames),
                stop_age_s=_finite_or_none(stop.observation_age_s) if stop is not None else None,
                stop_bar_m=_finite_or_none(stop.stop_bar_m) if stop is not None else None,
                queue_guard=None if guard is None else dict(distance_m=_finite_or_none(guard.distance_m),
                    age_s=_finite_or_none(guard.observation_age_s), bar_m=_finite_or_none(guard.stop_bar_m),
                    reached=bool(guard.reached)),
                obstacle_evidence=_obstacle_evidence(out),
                crosswalk_only=bool(out.advisory.crosswalk_only), crosswalk=bool(out.advisory.crosswalk),
                blocker_kind=out.advisory.blocker_kind,
                observation_age_s=_finite_or_none(out.signal.observation_age_s),
                turning=bool(out.signal.turning), unresolved_amber=bool(out.signal.unresolved_amber),
                amber_panel_at=out.signal.amber_panel_at, amber_panel_verified=bool(out.signal.amber_panel_verified),
                distant_stop_candidate=bool(out.signal.distant_stop_candidate),
                guidance_age_s=_finite_or_none(guide.observation_age_s),
                vehicle_anchored=bool(guide.vehicle_anchored),
                in_corridor=sorted(ob.cls for ob in out.obstacles if ob.in_corridor),
                stop_kind=stop.kind if stop is not None else None,
                stop_distance_m=float(gap) if math.isfinite(gap) else None,
                stop_measured=bool(out.signal.stop_measured),
                stop_reached=bool(stop and stop.reached), stop_approach=bool(getattr(stop, "approach", False)),
                objects=sorted(ob.cls for ob in out.obstacles), guidance=bool(guide.valid),
                steering_valid=bool(turn.valid),
                angle_deg=float(turn.angle_deg) if turn.valid and math.isfinite(turn.angle_deg) else None,
                control_angle_deg=basis[0] if basis is not None else None,
                restart_path_blocked=bool(guide.restart_path_blocked),
                restart_path_verified=bool(guide.restart_path_verified),
                pavement_unverified=bool(guide.pavement_unverified),
                refinement_adopted=bool(out.timing_ms.get("refinement_adopted", False)),
                refinement=bool(out.timing_ms["refinement_attempted"]))


def _compare_limits(result, a, b, name, unit, value):
    """Only quantify two actual measurements. A missing limit stays a difference."""
    changed, deltas = [], []
    for x, y in zip(a, b):
        before, after = value(x), value(y)
        if before != after:
            changed.append(y["frame"])
        if before is not None and after is not None:
            deltas.append((abs(before-after), y["frame"]))
    maximum, frame = max(deltas, key=lambda item: item[0], default=(None, None))
    result[f"{name}_{unit}_differences"] = changed
    result[f"common_{name}_samples"] = len(deltas)
    result[f"max_{name}_delta_{unit}"] = maximum
    result[f"max_{name}_delta_frame"] = frame if maximum else None


def _low_contacts(row):
    # Track labels vary between independent runs. Compare the number and
    # path membership of confirmed contacts, preserving duplicate classes.
    return sorted((item["cls"], item["corridor"], item["blocker"])
                  for item in row["obstacle_evidence"] if item["low_profile_confirmed"])


def compare(reference, current):
    if reference["manifest"] != current["manifest"] or reference["models"] != current["models"]:
        raise ValueError("Use matching images, speeds, timestamps and model weights")
    a, b = reference["trace"], current["trace"]
    if not a or [r["frame"] for r in a] != [r["frame"] for r in b]:
        raise ValueError("Frame identities or order differ")
    result = {}
    for key in ("light", "advice", "guidance", "steering_valid", "objects"):
        result[key + "_differences"] = [y["frame"] for x, y in zip(a, b) if x[key] != y[key]]
    angles = [abs(x["angle_deg"] - y["angle_deg"]) for x, y in zip(a, b)
              if x["angle_deg"] is not None and y["angle_deg"] is not None]
    result.update(common_angles=len(angles), max_angle_delta_deg=max(angles, default=None))
    # Older reference kits recorded display angles only. An absent field is
    # different from an explicit null (this frame has no usable target).
    for key in (*SAFETY_FIELDS, "control_angle_deg", "restart_path_blocked", "restart_path_verified", "pavement_unverified",
                "raw_light", "stop_kind", "stop_distance_m", "stop_measured", "stop_reached", "stop_approach"):
        if not all(key in row for row in chain(a, b)):
            if any(key in row for row in chain(a, b)):
                result.setdefault("unavailable_fields", []).append(key)
            continue
        if key == "stop_distance_m":
            _compare_limits(result, a, b, "stop_distance", "m", lambda row: row["stop_distance_m"])
            continue
        if key == "decision" and any("visible_braking_speed_mps" in (row[key] or {}) for row in chain(a, b)):
            _compare_limits(result, a, b, "visible_braking_speed", "mps",
                            lambda row: (row["decision"] or {}).get("visible_braking_speed_mps"))
        if key == "obstacle_evidence" and all(
                isinstance(row[key], list) and all(
                    {"cls", "corridor", "blocker", "low_profile_confirmed"}.issubset(item) for item in row[key])
                for row in chain(a, b)):
            result["low_profile_differences"] = [y["frame"] for x, y in zip(a, b)
                                                 if _low_contacts(x) != _low_contacts(y)]
        name = "control_angle" if key == "control_angle_deg" else key
        result[name + "_differences"] = [y["frame"] for x, y in zip(a, b) if x[key] != y[key]]
        if key == "control_angle_deg":
            deltas = [abs(x[key] - y[key]) for x, y in zip(a, b) if x[key] is not None and y[key] is not None]
            result.update(common_control_angles=len(deltas), max_control_angle_delta_deg=max(deltas, default=None))
    # Only add the frame list to modern traces. Keep the legacy report schema.
    if "control_angle_deg" in a[0] and "control_angle_deg" in b[0]:
        result["display_angle_differences"] = [y["frame"] for x, y in zip(a, b) if x["angle_deg"] != y["angle_deg"]]
    return result


def advice_transitions(frames, trace):
    """Show restarts followed by another veto, even when every profile agrees.

    These are planner transitions. Use the vehicle STOP log for actual braking.
    Do not count an initial state, or link two independent replay segments.
    """
    if len(frames) != len(trace):
        raise ValueError("Incomplete replay")
    events = []
    rolling = began = None
    for i, (sample, row) in enumerate(zip(frames, trace)):
        if sample["frame"] != row["frame"]:
            raise ValueError("Mismatched frame identity")
        moving = row["advice"] in ("CRUISE", "SLOW", "PASS")
        if not i or sample.get("scene") != frames[i-1].get("scene"):
            began = None
        elif moving != rolling:
            event = dict(frame=row["frame"], t_s=sample["t_s"], advice=row["advice"],
                         raw_light=row["raw_light"], light=row["light"],
                         reason=row["advice_reason"], blocker=row["blocker_kind"],
                         constraints=(row["decision"] or {}).get("constraints", []))
            if moving:
                began = sample
            elif began is not None:
                event.update(resumed_at=began["frame"],
                             moving_advice_s=round(sample["t_s"] - began["t_s"], 4))
            events.append(event)
        rolling = moving
    return events


def timing_windows(frames, trace, signal):
    """Project back-to-back processing only. Never infer a brake or a light from this.

    A decision from exposure i may be needed until result i+1 arrives. For
    N independent signal samples, N-1 processing intervals separate their
    exposures. Reset both calculations whenever the replay resets its state.
    """
    from ruralav.planning.camera_decision import MAX_CAMERA_AGE_S

    count, limit = int(signal["confirm_frames"]), float(signal["window_s"]) * 1000.
    if (count < 1 or not math.isfinite(limit) or limit <= 0
            or not frames or len(frames) != len(trace)):
        raise ValueError("Invalid timing window or incomplete replay")
    budget = MAX_CAMERA_AGE_S * 1000.
    pairs = windows = fits = 0
    over = []
    first = 0
    for i, (sample, row) in enumerate(zip(frames, trace)):
        if (sample["frame"] != row["frame"] or not math.isfinite(row["ms"]) or row["ms"] <= 0):
            raise ValueError("Invalid frame order or processing time")
        if i and sample["scene"] != frames[i-1]["scene"]:
            first = i
        if i > first:
            pairs += 1
            if trace[i-1]["ms"] + row["ms"] > budget:
                over.append(trace[i-1]["frame"])
        if i - first + 1 >= count:
            windows += 1
            fits += int(math.fsum(x["ms"] for x in trace[i-count+1:i]) <= limit)
    return dict(scope="serial processing only, excludes capture, queue, feedback and actuation",
                camera_budget_ms=budget, pairs=pairs, over_budget_frames=over,
                signal_frames=count, signal_window_ms=limit, windows=windows, within_window=fits)


def stage_summary(rows):
    """Inclusive timings can overlap. Do not sum stage percentiles."""
    summary = {}
    for name in ("detect", "segment", "motion_wait", "signal", "road_scan", "road_track",
                 "refinement", "ranging_submit", "ranging", "guidance", "plan", "pipeline"):
        samples = [row[name] for row in rows if name in row]
        if samples:
            median, p95 = np.percentile(samples, [50, 95])
            summary[name] = dict(p50_ms=round(float(median), 3), p95_ms=round(float(p95), 3),
                                 samples=len(samples))
    return summary


def require_camera_models(pipe, cfg, width, height):
    """Both replay tools must exercise the same five models on every device."""
    if pipe.device == "cpu" and pipe.refiner is None and cfg["segmentation"]["refinement"]["enabled"]:
        # CPU live mode omits the slower B2. Restore it for offline comparisons.
        from ruralav.perception.segmentation import build_segmenter
        refined = deepcopy(cfg)
        model = cfg["segmentation"]["refinement"]["model_dir"]
        refined["segmentation"]["segformer"].update(model_dir=model, cpu_model_dir=model)
        pipe.refiner = build_segmenter(refined, "cpu", width, height)
    if not all((pipe.refiner, pipe.detector, pipe.hazards, pipe.metric_depth, pipe.marked_lane)):
        raise RuntimeError("Expected B2 refinement, both detectors, depth and marked lane")


def run(config, device):
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from tools.benchmark_perception import benchmark_options, read_images

    manifest = (ROOT/"replay/manifest.json").read_bytes()
    frames = json.loads(manifest)
    images, hashes = read_images([ROOT/"replay"/r["frame"] for r in frames])
    if list(hashes) != [r["sha256"] for r in frames]:
        raise ValueError("Unexpected replay image digest")
    cfg = load_config(config, overrides={"device": device} if device else None)
    if cfg["vehicle"]["enabled"] or not cfg["vehicle"]["transport"]["dry_run"]:
        raise ValueError("Only offline profiles are accepted")
    # Same simulated lens and crop on every machine. No signal, map or actor metadata.
    camera = load_config(ROOT/"configs/carla_cuda.yaml")
    match_camera_geometry(cfg, camera)
    cfg["camera"]["auto_horizon"] = False
    cfg["live"].update(active=True, pipelined=False)
    cfg["frontend_process"] = False
    benchmark_options(cfg, cfg["device"], False)
    pipe = Pipeline(cfg, "offline_sequence", 640, 480)
    try:
        require_camera_models(pipe, cfg, 640, 480)
        models = {}
        for name in (cfg["segmentation"]["segformer"]["model_dir"] + "/pytorch_model.bin",
                     cfg["segmentation"]["refinement"]["model_dir"] + "/pytorch_model.bin",
                     cfg["obstacles"]["weights"], cfg["obstacles"]["hazards"]["weights"],
                     cfg["obstacles"]["distance"]["metric_depth"]["weights"]):
            models[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        pipe.process(0, 0., images[0])
        pipe._refiner_predict(images[0])
        pipe.metric_depth.predict(images[0], pipe.cam.fx)
        trace = []
        stages = []
        previous = None
        for i, (row, image) in enumerate(zip(frames, images)):
            if previous != row["scene"]:
                reset_replay(pipe)
                previous = row["scene"]
            pipe.speed.set_live_kmh(row["speed_kmh"])
            start = perf_counter()
            out = pipe.process(i, row["t_s"], image)
            ms = (perf_counter()-start)*1000.
            if pipe.metric_depth.last_error:
                raise RuntimeError(pipe.metric_depth.last_error)
            stages.append(out.timing_ms)
            trace.append(dict(trace_frame(row["frame"], out, cfg),
                              opening=pipe.side_opening.confirmed if pipe.side_opening else "", ms=round(ms, 3)))
        dt = [r["ms"] for r in trace]
        return dict(device=pipe.device, manifest=hashlib.sha256(manifest).hexdigest(), models=models,
                    frames=len(trace), p50_ms=round(float(np.median(dt)), 3),
                    p95_ms=round(float(np.percentile(dt, 95)), 3),
                    lights=dict(Counter(r["light"] for r in trace)),
                    advice=dict(Counter(r["advice"] for r in trace)), stages=stage_summary(stages),
                    advice_transitions=advice_transitions(frames, trace),
                    timing_windows=timing_windows(frames, trace, cfg["obstacles"]["traffic_lights"]),
                    fps=round(len(dt)*1000/sum(dt), 3), trace=trace)
    finally:
        pipe.close()


def main():
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", HF_HUB_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cloud_ascend.yaml")
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.reference and args.out.resolve() == args.reference.resolve():
        parser.error("Choose a new report path")
    result = run(args.config, args.device)
    if args.reference:
        result["comparison"] = compare(json.loads(args.reference.read_bytes()), result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("trace", "models", "manifest")}))


if __name__ == "__main__":
    main()
