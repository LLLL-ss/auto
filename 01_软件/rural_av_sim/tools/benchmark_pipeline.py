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
                 "turning", "unresolved_amber", "guidance_age_s", "vehicle_anchored",
                 "in_corridor", "distant_stop_candidate", "decision", "advice_reason",
                 "raw_speed_mps", "speed_mps", "lamps", "green_pair_frames", "stop_age_s",
                 "stop_bar_m", "obstacle_evidence", "refinement", "refinement_adopted")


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
    gap = stop.distance_m if stop is not None else math.nan
    decision = getattr(out.advisory, "decision", None)
    if decision is not None:
        decision = dict(initial_state=decision.initial_state, initial_reason=decision.initial_reason,
                        constraints=list(decision.constraints), signal_pending=bool(decision.signal_pending),
                        waiting_for_green=bool(decision.waiting_for_green))
    return dict(frame=frame, light=out.signal.state, raw_light=out.signal.raw_state, advice=out.advisory.state,
                decision=decision, advice_reason=out.advisory.reason,
                raw_speed_mps=_finite_or_none(out.prediction.raw_speed_mps),
                speed_mps=_finite_or_none(out.prediction.speed_mps),
                lamps=sorted([lamp.color, lamp.shape, bool(lamp.relevant)] for lamp in out.signal.lamps),
                green_pair_frames=int(out.signal.green_pair_frames),
                stop_age_s=_finite_or_none(stop.observation_age_s) if stop is not None else None,
                stop_bar_m=_finite_or_none(stop.stop_bar_m) if stop is not None else None,
                obstacle_evidence=_obstacle_evidence(out),
                crosswalk_only=bool(out.advisory.crosswalk_only), crosswalk=bool(out.advisory.crosswalk),
                blocker_kind=out.advisory.blocker_kind,
                observation_age_s=_finite_or_none(out.signal.observation_age_s),
                turning=bool(out.signal.turning), unresolved_amber=bool(out.signal.unresolved_amber),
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
        name = "control_angle" if key == "control_angle_deg" else key
        result[name + "_differences"] = [y["frame"] for x, y in zip(a, b) if x[key] != y[key]]
        if key == "control_angle_deg":
            deltas = [abs(x[key] - y[key]) for x, y in zip(a, b) if x[key] is not None and y[key] is not None]
            result.update(common_control_angles=len(deltas), max_control_angle_delta_deg=max(deltas, default=None))
    # Only add the frame list to modern traces. Keep the legacy report schema.
    if "control_angle_deg" in a[0] and "control_angle_deg" in b[0]:
        result["display_angle_differences"] = [y["frame"] for x, y in zip(a, b) if x["angle_deg"] != y["angle_deg"]]
    return result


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
