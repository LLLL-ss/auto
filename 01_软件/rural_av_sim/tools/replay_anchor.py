"""Replay the display-corridor stage on cached inputs of all development videos.

Reads the caches written by tools/cache_anchor_inputs.py, runs the current
``VehicleAnchoredGuidance`` + ``CorridorSteeringEstimator`` code on every
frame, and scores all videos with the same metrics, so one change is judged
on the four videos together instead of one window at a time.

Usage:
  python tools/replay_anchor.py --cache <dir> [--videos a,b] [--set key=value ...]
         [--csv <dir>] [--old] [--tag name]
``--set`` overrides road_guidance.vehicle_anchor options (YAML scalars).
``--old`` scores the outputs recorded when the cache was made (the baseline).

Metrics (moving frames = speed > 2 m/s; engineering regression, no ground truth):
  shown      displayed corridor / moving frames
  turn       same, on frames with |yaw| >= 6 deg/s
  gap4/max   blank runs of >= 4 frames while moving / longest blank run
  pinned     shown frames whose bottom-edge midpoint is within 3 px of the pin
  dB95/99/mx frame-to-frame move of the bottom-edge midpoint (px)
  dW99       frame-to-frame change of the bottom-edge width (px)
  dL95/99    frame-to-frame change of the corridor length (m)
  tip99      frame-to-frame lateral acceleration of the far tip (px, 2nd difference)
  unver      shown frames flagged pavement-unverified
  cover      mean fraction of band pixels on this frame's pavement mask
  steer      valid steering suggestion / moving frames
  dS99       frame-to-frame change of the steering suggestion (deg)
  p15 / p15_90 / p15turn / p15turn90 / p20_90
             pointing: |corridor centre - driven path| 15 m (20 m) ahead, median and P90,
             over all shown frames and over turning frames (metres). The driven path is
             integrated from the recording's own later motion; it is the driver's path,
             not a road-centre ground truth.
  dP95/dP99  frame-to-frame change of that difference at 15 m (metres): pointing jitter
  reach20    shown frames whose corridor reaches 20 m
"""
from __future__ import annotations

import argparse
import csv
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
VIDEOS = ["云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2"]
COLUMNS = ["frame", "t_s", "speed", "yaw", "road_status", "wiper", "src_valid", "src_source", "shown", "source",
           "anchored", "unverified", "bottom_u", "bottom_w", "near_x", "length_m", "tip_u", "cover",
           "steer_valid", "steer_deg", "steer_raw", "kin_deg", "road_w", "y15", "d15", "y20", "d20", "src_y15", "target_x", "target_y", "reason"]


def _coverage(g, mask, width, height):
    import cv2
    h, w = mask.shape
    raster = np.zeros((h, w), np.uint8)
    px = np.asarray(g.polygon_px, float)
    if not np.isfinite(px).all():
        return math.nan
    cv2.fillPoly(raster, [np.rint(px*[w/width, h/height]).astype(np.int32)], 1)
    covered = raster > 0
    return float(np.mean(mask[covered] > 0)) if covered.any() else math.nan


def replay(job):
    cache, video, overrides, use_old, csv_dir, tree, steer_overrides = job
    # ``tree`` selects which source tree provides the stage (e.g. a backup of the
    # previous version), so both versions are scored on identical cached inputs.
    sys.path.insert(0, tree)
    import inspect
    import yaml
    from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    folder = Path(cache)/video
    with (folder/"meta.pkl").open("rb") as stream:
        meta = pickle.load(stream)
    cfg = meta["cfg"]
    current = yaml.safe_load((Path(tree)/"configs/default.yaml").read_text(encoding="utf-8"))
    cfg["road_guidance"]["vehicle_anchor"] = dict(current["road_guidance"].get("vehicle_anchor", {}))
    cfg["road_guidance"]["vehicle_anchor"].update(overrides)
    control = dict(current["steering_wheel"].get("corridor_control", {}))
    control["bend_fusion"] = dict(control.get("bend_fusion", {}))
    for key, value in steer_overrides.items():
        target = control
        *parents, leaf = key.split(".")
        for name in parents:
            target = target.setdefault(name, {})
        target[leaf] = value
    cfg["steering_wheel"] = {**current["steering_wheel"], "corridor_control": control}
    cameras = meta["cameras"]
    stage = VehicleAnchoredGuidance(cfg, cameras, meta["selfcal"], meta["vehicle"])
    steering = CorridorSteeringEstimator(cfg, video, meta["vehicle"])
    if hasattr(steering, "view_half_angle"):
        steering.view_half_angle = math.atan(.5*meta["width"]/cameras[0].fx)
    takes_boxes = "boxes" in inspect.signature(stage.update).parameters
    W, H = meta["width"], meta["height"]
    rows, last_frame = [], None
    for chunk in sorted(folder.glob("chunk_*.pkl")):
        with chunk.open("rb") as stream:
            frames = pickle.load(stream)
        if frames and "boxes" not in frames[0]:
            break                 # older cache chunk without object boxes
        for f in frames:
            if last_frame is not None and f["frame"] != last_frame+1:
                stage.reset()
                steering.reset()
            last_frame = f["frame"]
            for camera, (pitch, yaw, height_m) in zip(cameras, f["cams"]):
                camera.pitch, camera.yaw, camera.height_m = pitch, yaw, height_m
            mask = np.unpackbits(f["mask"])[:f["mask_shape"][0]*f["mask_shape"][1]].reshape(f["mask_shape"])
            p = f["prediction"]
            if use_old:
                g = f["old"]
                steer_valid, steer = f["old_steer"][0], f["old_steer"][1]
                raw = f["old_steer"][2]
            else:
                g = (stage.update(f["guidance"], p, f["t"], mask, f["speed"], boxes=f["boxes"]) if takes_boxes
                     else stage.update(f["guidance"], p, f["t"], mask, f["speed"]))
                turn = steering.update(p, f["t"], g)
                steer_valid, steer = bool(turn.valid), float(turn.angle_deg)
                raw = float(turn.raw_angle_deg)
            row = dict(frame=f["frame"], t_s=round(f["t"], 4), speed=round(f["speed"], 2),
                       yaw=round(float(getattr(p, "yaw_rate_deg_s", math.nan)), 2), road_status=f["road_status"],
                       wiper=int(f["wiper"]), src_valid=int(f["guidance"].valid),
                       src_source=f["guidance"].source if f["guidance"].valid else "",
                       shown=int(g.valid), source=g.source if g.valid else "",
                       anchored=int(getattr(g, "vehicle_anchored", False)),
                       unverified=int(getattr(g, "pavement_unverified", False)),
                       steer_valid=int(steer_valid), steer_deg=round(steer, 2) if steer_valid else "",
                       reason=g.reason[:40])
            # Reference only: steering-wheel angle implied by the measured yaw rate and speed
            # (same bicycle model and reference parameters), where the motion is observed.
            yaw_now, v_now = float(getattr(p, "yaw_rate_deg_s", math.nan)), float(getattr(p, "speed_mps", math.nan))
            if (getattr(p, "valid", False) and getattr(p, "motion_observation_status", "") == "observed"
                    and math.isfinite(yaw_now) and math.isfinite(v_now) and v_now > 2.):
                row["kin_deg"] = round(steering.ratio*math.degrees(math.atan(steering.wheelbase*math.radians(yaw_now)/v_now)), 2)
            if math.isfinite(raw):
                row["steer_raw"] = round(raw, 2)
            if not use_old and math.isfinite(getattr(turn, "road_preview_weight", math.nan)):
                row["road_w"] = round(turn.road_preview_weight, 2)
            if g.valid and math.isfinite(g.target_x_m):
                row["target_x"], row["target_y"] = round(float(g.target_x_m), 2), round(float(g.target_y_m), 3)
            if g.valid and g.polygon_px is not None:
                px = np.asarray(g.polygon_px, float)
                n = len(px)//2
                centre = np.asarray(g.center_ground, float)
                row.update(bottom_u=round(float(.5*(px[0, 0]+px[2*n-1, 0])), 1),
                           bottom_w=round(float(abs(px[0, 0]-px[2*n-1, 0])), 1),
                           near_x=round(float(centre[0, 0]), 2), length_m=round(float(g.distance_m), 2),
                           tip_u=round(float(.5*(px[n-1, 0]+px[n, 0])), 1),
                           cover=round(_coverage(g, mask, W, H), 3))
                # Lateral position of the corridor centre 15 m and 20 m ahead of the camera ground point.
                for distance, key in ((15., "y15"), (20., "y20")):
                    if centre[0, 0] <= distance <= centre[-1, 0]:
                        row[key] = round(float(np.interp(distance, centre[:, 0], centre[:, 1])), 3)
            source = f["guidance"]
            if source.valid and source.center_ground is not None:
                c = np.asarray(source.center_ground, float)
                if len(c) >= 2 and c[0, 0] <= 15. <= c[-1, 0]:
                    row["src_y15"] = round(float(np.interp(15., c[:, 0], c[:, 1])), 3)
            # Motion of this frame, for the path the vehicle actually drives next.
            row["_yaw"] = yaw_now if math.isfinite(yaw_now) else f.get("motion_yaw", math.nan)
            row["_v"] = v_now if math.isfinite(v_now) else f["speed"]
            rows.append(row)
    _driven(rows)
    if csv_dir:
        Path(csv_dir).mkdir(parents=True, exist_ok=True)
        with (Path(csv_dir)/f"{video}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, COLUMNS, restval="")
            writer.writeheader()
            writer.writerows(rows)
    return video, score(rows, W)


def _driven(rows, fps=16.):
    """Where the vehicle actually goes: lateral offset of the driven path 15 m and 20 m ahead.

    For every frame the measured yaw rate and speed of the following frames are
    integrated in that frame's vehicle coordinates until the path has advanced
    15 m / 20 m. This is the driver's path in the recording (a reference for the
    corridor's pointing), not a ground truth of the road centre.
    """
    n = len(rows)
    yaw = np.array([math.radians(r.pop("_yaw")) for r in rows])
    v = np.array([r.pop("_v") for r in rows])
    frame = np.array([r["frame"] for r in rows])
    dt = 1./fps
    for i in range(n):
        x = y = heading = 0.
        want = [(15., "d15"), (20., "d20")]
        for j in range(i, min(n, i+160)):
            if frame[j] != frame[i]+(j-i) or not (math.isfinite(yaw[j]) and math.isfinite(v[j])):
                break
            step = v[j]*dt
            nx, ny = x+step*math.cos(heading+.5*yaw[j]*dt), y+step*math.sin(heading+.5*yaw[j]*dt)
            while want and nx >= want[0][0] > x:
                share = (want[0][0]-x)/max(nx-x, 1e-9)
                rows[i][want[0][1]] = round(y+share*(ny-y), 3)
                want.pop(0)
            x, y, heading = nx, ny, heading+yaw[j]*dt
            if not want or abs(heading) > 1.4:
                break


def _array(rows, key):
    return np.array([float(r[key]) if r.get(key, "") != "" else math.nan for r in rows])


def _q(values, q):
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if len(values) else math.nan


def score(rows, width):
    frame = _array(rows, "frame")
    consecutive = np.r_[False, np.diff(frame) == 1]
    speed, yaw = _array(rows, "speed"), _array(rows, "yaw")
    shown = _array(rows, "shown") > 0
    moving = speed > 2.
    turning = moving & (np.abs(yaw) >= 6.)
    both = consecutive & shown & np.r_[False, shown[:-1]]
    def delta(key):
        v = _array(rows, key)
        return np.abs(np.r_[math.nan, np.diff(v)])[both]
    bottom = _array(rows, "bottom_u")
    tip = _array(rows, "tip_u")
    second = np.abs(np.r_[math.nan, math.nan, tip[2:]-2*tip[1:-1]+tip[:-2]])
    three = both & np.r_[False, both[:-1]]
    # blank runs while moving
    runs, i, n = [], 0, len(rows)
    blank = moving & ~shown
    while i < n:
        if blank[i]:
            j = i
            while j < n and blank[j] and (j == i or consecutive[j]):
                j += 1
            runs.append(j-i)
            i = j
        else:
            i += 1
    runs = np.array(runs or [0])
    steer_valid = _array(rows, "steer_valid") > 0
    steer = _array(rows, "steer_deg")
    ds = np.abs(np.r_[math.nan, np.diff(steer)])[consecutive & steer_valid & np.r_[False, steer_valid[:-1]]]
    pin = np.nanmedian(bottom) if np.isfinite(bottom).any() else math.nan
    # Pointing: corridor centre against the driven path, and its frame-to-frame steadiness.
    y15, d15, y20, d20 = (_array(rows, k) for k in ("y15", "d15", "y20", "d20"))
    e15, e20 = np.abs(y15-d15), np.abs(y20-d20)
    in_turn = turning & np.isfinite(e15)
    jitter = np.abs(np.r_[math.nan, np.diff(y15-d15)])[both]
    return dict(
        frames=len(rows), moving=int(moving.sum()), shown=float(shown[moving].mean()) if moving.any() else math.nan,
        turn=float(shown[turning].mean()) if turning.any() else math.nan, turn_n=int(turning.sum()),
        gap4=int((runs >= 4).sum()), gapmax=int(runs.max()), blank=int(blank.sum()),
        pinned=float(np.mean(np.abs(bottom[shown]-pin) <= 3.)) if shown.any() else math.nan,
        dB95=_q(delta("bottom_u"), .95), dB99=_q(delta("bottom_u"), .99), dBmax=_q(delta("bottom_u"), 1.),
        jumps20=int(np.sum(delta("bottom_u") > 20.)),
        dW99=_q(delta("bottom_w"), .99), dX99=_q(delta("near_x"), .99),
        dL95=_q(delta("length_m"), .95), dL99=_q(delta("length_m"), .99),
        tip99=_q(second[three], .99), tip95=_q(second[three], .95),
        unver=float((_array(rows, "unverified")[shown] > 0).mean()) if shown.any() else math.nan,
        cover=float(np.nanmean(_array(rows, "cover")[shown])) if shown.any() else math.nan,
        cover_p05=_q(_array(rows, "cover")[shown], .05),
        steer=float(steer_valid[moving].mean()) if moving.any() else math.nan, dS99=_q(ds, .99),
        len50=_q(_array(rows, "length_m")[shown], .5),
        p15=_q(e15, .5), p15_90=_q(e15, .9), p15turn=_q(e15[in_turn], .5), p15turn90=_q(e15[in_turn], .9),
        p20=_q(e20, .5), p20_90=_q(e20, .9), dP95=_q(jitter, .95), dP99=_q(jitter, .99),
        reach20=float(np.isfinite(y20)[shown].mean()) if shown.any() else math.nan)


def table(results):
    keys = ["moving", "shown", "turn", "gap4", "gapmax", "pinned", "dB95", "dB99", "dBmax", "jumps20", "dW99",
            "dX99", "dL95", "dL99", "tip95", "tip99", "unver", "cover", "cover_p05", "len50", "steer", "dS99"]
    keys = [k for k in keys if k not in ("dB95", "dB99", "dBmax", "jumps20", "dW99", "dX99", "pinned", "cover_p05")]
    keys += ["p15", "p15_90", "p15turn", "p15turn90", "p20_90", "dP95", "dP99", "reach20"]
    lines = ["video        "+" ".join(f"{k:>9}" for k in keys)]
    for video, s in results:
        cells = []
        for k in keys:
            v = s[k]
            cells.append(f"{v:>9d}" if isinstance(v, int) else f"{v:>9.3f}" if abs(v) < 10 else f"{v:>9.1f}")
        lines.append(f"{video[-8:]:<12} "+" ".join(cells))
    return "\n".join(lines)


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--videos", default=",".join(VIDEOS))
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--steer", action="append", default=[],
                        help="override steering_wheel.corridor_control options, e.g. tracking_tau_s=0.3")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--old", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--app", type=Path, default=APP, help="source tree providing ruralav and configs")
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = yaml.safe_load(value)
    steer = {}
    for item in args.steer:
        key, value = item.split("=", 1)
        steer[key] = yaml.safe_load(value)
    videos = [v for v in args.videos.split(",") if (args.cache/v/"meta.pkl").exists()]
    started = time.perf_counter()
    jobs = [(str(args.cache), v, overrides, args.old, str(args.csv) if args.csv else "", str(args.app), steer) for v in videos]
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        results = list(pool.map(replay, jobs))
    print(f"[{args.tag or ('old' if args.old else 'new')}] overrides={overrides} ({time.perf_counter()-started:.0f}s)")
    print(table(results), flush=True)
    if args.csv:
        import json
        (args.csv/"summary.json").write_text(json.dumps(dict(results), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
