"""Two checks of the pipeline's state handling on real footage (read-only for the project).

A. After reset(), does a pipeline that has already processed another part of the recording give the same
   results as a newly built one? For each recording: a new pipeline processes window W (run 1); a second new
   pipeline processes W again (run 2, the repeatability of the computation itself); the second pipeline then
   processes a far-away window, is reset and processes W a third time (run 3). Any field in which run 3
   differs from run 1 while run 2 does not is state that reset() leaves behind.

B. Does state keyed by object or by time keep growing during a long stretch? One pipeline processes a
   stretch with traffic; the sizes of every container found in the pipeline's objects are sampled.
"""
from __future__ import annotations

import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(r"d:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
VIDEOS = Path(r"d:\codex_paper\自动驾驶项目\02_原始数据\行车录像")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))

from ruralav.config import load_config  # noqa: E402
from ruralav.pipeline import Pipeline  # noqa: E402
from ruralav.vehicle.mapping import target_from_result  # noqa: E402
from ruralav.video import VideoSource  # noqa: E402


def number(value, digits=6):
    if value is None:
        return None
    value = float(value)
    return None if not math.isfinite(value) else round(value, digits)


def signature(result, cfg) -> dict:
    turn, road, guidance, prediction = result.steering_wheel_turn, result.road, result.road_guidance, result.prediction
    target = target_from_result(result, cfg["vehicle"], 15.)
    return {
        "advice": result.advisory.state, "advice_reason": result.advisory.reason,
        "turn_valid": bool(turn.valid), "turn_angle": number(turn.angle_deg), "turn_confidence": number(turn.confidence),
        "turn_status": turn.status,
        "road_status": road.status, "road_confidence": number(road.confidence),
        "road_heading": number(result.steer.road_heading_deg),
        "guidance_valid": bool(guidance.valid), "guidance_source": guidance.source,
        "guidance_distance": number(guidance.distance_m), "guidance_target": [number(guidance.target_x_m), number(guidance.target_y_m)],
        "prediction_valid": bool(prediction.valid), "prediction_yaw": number(prediction.yaw_rate_deg_s),
        "motion_valid": bool(result.motion.valid), "motion_yaw": number(result.motion.yaw_rate_deg_s),
        "horizon": number(result.horizon_v, 4), "wiper": bool(result.wiper_active),
        "objects": sorted((ob.cls, tuple(round(float(v), 2) for v in ob.box), ob.track_id, number(ob.distance_m, 4),
                           ob.distance_status, bool(ob.in_corridor)) for ob in result.obstacles),
        "vehicle_target": [target.mode, number(target.steer_units), target.reason],
    }


def run(pipe, src, cfg, start, count):
    pipe.reset()
    src.seek(start)
    rows = []
    for _ in range(count):
        idx, image = src.read()
        if image is None:
            break
        rows.append(signature(pipe.process(idx, src.time_of(idx), image), cfg))
    return rows


def differing(a, b) -> dict:
    fields = collections.Counter()
    for x, y in zip(a, b):
        for key in x:
            if x[key] != y[key]:
                fields[key] += 1
    return dict(fields)


def part_a() -> dict:
    out = {}
    for name, window, elsewhere in (("云E29415_1", 2127, 9000), ("云E29729_2", 1711, 6000), ("云E29729_1", 960, 14100)):
        video = VIDEOS / f"{name}.mp4"
        cfg = load_config(None)
        src = VideoSource(video)
        try:
            first = Pipeline(cfg, video, src.width, src.height)
            try:
                run1 = run(first, src, cfg, window, 96)
            finally:
                first.close()
            second = Pipeline(cfg, video, src.width, src.height)
            try:
                run2 = run(second, src, cfg, window, 96)
                run(second, src, cfg, elsewhere, 96)
                run3 = run(second, src, cfg, window, 96)
            finally:
                second.close()
        finally:
            src.close()
        out[name] = {"window": [window, window + 95], "other_window": [elsewhere, elsewhere + 95], "frames": len(run1),
                     "new_pipeline_twice_fields_that_differ": differing(run1, run2),
                     "after_reset_fields_that_differ": differing(run1, run3),
                     "after_reset_vs_same_pipeline_before_fields_that_differ": differing(run2, run3)}
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
    return out


def containers(root, limit=4) -> dict:
    """Sizes of dicts, lists, sets and deques reachable from the pipeline's own objects (not numpy arrays)."""
    sizes, seen = {}, set()

    def visit(obj, path, depth):
        if id(obj) in seen or depth > limit:
            return
        seen.add(id(obj))
        if isinstance(obj, (dict, list, set, collections.deque)):
            if not path.endswith((".cfg", ".options", ".opts", ".priors")) and "cfg" not in path.split(".")[-1]:
                sizes[path] = len(obj)
            return
        if isinstance(obj, (str, bytes, int, float, np.ndarray, type(None))) or type(obj).__module__.split(".")[0] in (
                "torch", "ultralytics", "transformers", "cv2", "numpy", "concurrent", "threading", "multiprocessing"):
            return
        if type(obj).__module__.startswith("ruralav") and hasattr(obj, "__dict__"):
            for key, value in vars(obj).items():
                visit(value, f"{path}.{key}", depth + 1)

    visit(root, "pipe", 0)
    return sizes


def part_b() -> dict:
    name, start, count, every = "云E29729_1", 0, 2400, 400
    video = VIDEOS / f"{name}.mp4"
    cfg = load_config(None)
    src = VideoSource(video)
    pipe = Pipeline(cfg, video, src.width, src.height)
    samples, ids, t0 = [], set(), time.monotonic()
    try:
        src.seek(start)
        for i in range(count):
            idx, image = src.read()
            if image is None:
                break
            result = pipe.process(idx, src.time_of(idx), image)
            ids.update(ob.track_id for ob in result.obstacles if ob.track_id is not None)
            if (i + 1) % every == 0:
                samples.append({"frames": i + 1, "track_ids_seen": len(ids), "sizes": containers(pipe)})
                print(f"  {i + 1} frames, {len(ids)} track ids, {time.monotonic() - t0:.0f} s", flush=True)
    finally:
        pipe.close()
        src.close()
    first, last = samples[0]["sizes"], samples[-1]["sizes"]
    grown = {key: [s["sizes"].get(key, 0) for s in samples] for key in last
             if last[key] > max(first.get(key, 0), 8) * 1.5 and last[key] - first.get(key, 0) > 16}
    largest = dict(sorted(last.items(), key=lambda item: -item[1])[:12])
    report = {"recording": name, "frames": samples[-1]["frames"], "track_ids_seen": samples[-1]["track_ids_seen"],
              "containers_followed": len(last), "containers_that_kept_growing": grown, "largest_at_the_end": largest}
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    return report


if __name__ == "__main__":
    report = {"A_reset": part_a(), "B_growth": part_b()}
    (HERE / "probe_reset_and_state.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
