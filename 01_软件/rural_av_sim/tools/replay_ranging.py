"""Replay the obstacle ranger on cached detections/depth of all development videos and score it.

Reads the caches written by tools/cache_obstacle_inputs.py, runs the current
``ObstacleRanger`` on every frame (the depth map is rebuilt from the cached
per-box patches, so the ranger sees what it sees in the full pipeline) and
scores all videos with the same metrics.

Usage:
  python tools/replay_ranging.py --cache <dir> [--videos a,b] [--set key=value ...]
         [--csv <dir>] [--app <source tree>] [--tag name]
``--set`` overrides obstacles.distance options (dotted keys allowed).
``--app`` scores another source tree (e.g. the backup of the previous version).

Metrics per video (engineering regression on development videos, no range ground truth):
  tracks     vehicle/person tracks with at least 16 displayed ranges
  up>15%     upward steps of the displayed range of more than 15 % and 2 m between
             consecutive frames, per 1000 displayed frames (a range that is
             closing should not jump back up)
  dn>15%     the same for downward steps
  rev        reversals larger than max(2 m, 10 %) per track-minute: the range
             goes down, up and down again (or the opposite)
  mono       share of tracks whose displayed range is monotone within 10 % over
             the stretch where the box height grows monotonically (closing objects)
  rough      median over tracks of the P90 |second difference| / range
  shown      displayed range / frames in which the object is tracked
  near_shown the same for near objects (box bottom in the lowest 30 % of the
             image or box height above 25 % of the image)
  switch     source changes per 100 displayed frames
  near_det / near_unshown   confident (>= 0.60) near detector boxes, and how many of them
             are not shown as an obstacle in that frame (tracker start-up or re-acquisition delay)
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
COLUMNS = ["frame", "t_s", "speed", "wiper", "track", "cls", "score", "x1", "y1", "x2", "y2", "detection",
           "shown", "distance", "status", "source", "target", "ground", "depth", "height", "std", "note"]


def replay(job):
    cache, video, overrides, csv_dir, tree = job
    sys.path.insert(0, tree)
    import copy
    import yaml
    from ruralav.perception.ranging import ObstacleRanger
    try:
        from ruralav.perception.obstacles import provisional_obstacles
    except ImportError:                      # source trees before v0.22.0
        provisional_obstacles = None
    folder = Path(cache)/video
    with (folder/"meta.pkl").open("rb") as stream:
        meta = pickle.load(stream)
    cfg = meta["cfg"]
    current = yaml.safe_load((Path(tree)/"configs/default.yaml").read_text(encoding="utf-8"))
    distance = copy.deepcopy(current["obstacles"]["distance"])
    for key, value in overrides.items():
        target = distance
        *parents, leaf = key.split(".")
        for name in parents:
            target = target.setdefault(name, {})
        target[leaf] = value
    cfg["obstacles"]["distance"] = distance
    cam = meta["camera"]
    ranger = ObstacleRanger(cfg, cam, meta["calib"], meta["selfcal"])
    W, H = meta["width"], meta["height"]
    instant = current["obstacles"].get("instant_near", {}) if provisional_obstacles else None
    names = meta["names"]
    unshown = strong = 0
    rows, last = [], None
    depth = np.full((H, W), np.nan, np.float32)
    takes_speed = "speed_mps" in ranger.update.__code__.co_varnames
    for chunk in sorted(folder.glob("chunk_*.pkl")):
        with chunk.open("rb") as stream:
            frames = pickle.load(stream)
        for f in frames:
            if last is not None and f["frame"] != last+1:
                ranger.reset()
            last = f["frame"]
            cam.pitch = f["pitch"]
            obstacles = copy.deepcopy(f["obstacles"])
            if provisional_obstacles is not None:
                obstacles += provisional_obstacles(f["raw"], names, obstacles, W, H, instant)
            # Strong near detector boxes of this frame that are not shown as an obstacle.
            boxes = np.asarray([ob.box for ob in obstacles], np.float32).reshape(-1, 4)
            for row in f["raw"]:
                if row[4] < .60 or not (row[3] >= .60*H or row[3]-row[1] >= .15*H):
                    continue
                strong += 1
                lo, hi = np.maximum(boxes[:, :2], row[:2]), np.minimum(boxes[:, 2:], row[2:4])
                inter = np.prod(np.maximum(hi-lo, 0.), axis=1)
                area = float(np.prod(row[2:4]-row[:2]))
                others = np.prod(boxes[:, 2:]-boxes[:, :2], axis=1)
                if not (len(boxes) and (np.any(inter/np.maximum(area+others-inter, 1e-6) >= .3)
                                        or np.any(inter >= .6*np.minimum(area, others)))):
                    unshown += 1
            used = []
            for k, (a, b, patch) in f["patches"].items():
                depth[b:b+patch.shape[0], a:a+patch.shape[1]] = patch
                used.append((a, b, patch.shape))
            if takes_speed:
                ranger.update(obstacles, f["t"], depth if used else None, speed_mps=f["speed"])
            else:
                ranger.update(obstacles, f["t"], depth if used else None)
            for a, b, shape in used:
                depth[b:b+shape[0], a:a+shape[1]] = np.nan
            for ob in obstacles:
                rows.append(dict(
                    frame=f["frame"], t_s=round(f["t"], 4), speed=round(f["speed"], 2), wiper=int(f["wiper"]),
                    track=ob.track_id, cls=ob.cls, score=round(ob.score, 3),
                    x1=round(ob.box[0], 1), y1=round(ob.box[1], 1), x2=round(ob.box[2], 1), y2=round(ob.box[3], 1),
                    detection=ob.detection_source, shown=int(ob.distance_valid),
                    distance=round(ob.distance_m, 3) if ob.distance_valid else "", status=ob.distance_status,
                    source=ob.distance_source, target=ob.distance_target,
                    ground=round(ob.distance_ground_m, 2) if math.isfinite(ob.distance_ground_m) else "",
                    depth=round(ob.distance_depth_m, 2) if math.isfinite(ob.distance_depth_m) else "",
                    height=round(ob.distance_height_m, 2) if math.isfinite(ob.distance_height_m) else "",
                    std=round(ob.distance_std_m, 2) if math.isfinite(ob.distance_std_m) else "",
                    note=ob.distance_note[:60]))
    if csv_dir:
        Path(csv_dir).mkdir(parents=True, exist_ok=True)
        with (Path(csv_dir)/f"{video}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, COLUMNS, restval="")
            writer.writeheader()
            writer.writerows(rows)
    result = score(rows, H)
    result.update(near_det=strong, near_unshown=unshown)
    return video, result


def _reversals(values, absolute=2., relative=.10):
    count, anchor, direction = 0, values[0], 0
    for v in values[1:]:
        threshold = max(absolute, relative*anchor)
        if direction >= 0 and v < anchor-threshold:
            count += direction > 0
            direction, anchor = -1, v
        elif direction <= 0 and v > anchor+threshold:
            count += direction < 0
            direction, anchor = 1, v
        elif (direction > 0 and v > anchor) or (direction < 0 and v < anchor):
            anchor = v
    return count


def score(rows, height):
    tracks = {}
    for r in rows:
        if r["track"] is not None:
            tracks.setdefault(r["track"], []).append(r)
    shown_frames = up = down = switches = reversal = 0
    minutes = 0.
    rough, mono, mono_n = [], 0, 0
    tracked = shown = near_tracked = near_shown = 0
    kept = 0
    for items in tracks.values():
        for r in items:
            near = r["y2"] >= .70*height or r["y2"]-r["y1"] >= .25*height
            tracked += 1
            shown += r["shown"]
            near_tracked += near
            near_shown += near and r["shown"]
        seq = [r for r in items if r["shown"]]
        if len(seq) < 16:
            continue
        kept += 1
        frame = np.array([r["frame"] for r in seq])
        d = np.array([float(r["distance"]) for r in seq])
        consecutive = np.diff(frame) == 1
        step = np.diff(d)
        relative = step/np.maximum(d[:-1], 1e-6)
        up += int(np.sum(consecutive & (relative > .15) & (step > 2.)))
        down += int(np.sum(consecutive & (relative < -.15) & (step < -2.)))
        shown_frames += len(seq)
        sources = np.array([r["source"] for r in seq])
        switches += int(np.sum(consecutive & (sources[1:] != sources[:-1])))
        reversal += _reversals(d)
        minutes += len(seq)/16./60.
        second = np.abs(d[2:]-2*d[1:-1]+d[:-2])/np.maximum(d[1:-1], 1e-6)
        ok = consecutive[1:] & consecutive[:-1]
        if ok.sum() >= 8:
            rough.append(float(np.quantile(second[ok], .9)))
        # closing objects: box height grows by at least 40 % from the first to the last third
        heights = np.array([r["y2"]-r["y1"] for r in seq])
        third = max(3, len(seq)//3)
        if np.median(heights[-third:]) > 1.4*np.median(heights[:third]):
            mono_n += 1
            running = np.minimum.accumulate(d)
            mono += bool(np.all(d <= 1.10*running+.5))
    per = 1000./max(shown_frames, 1)
    return dict(tracks=kept, up=up*per, down=down*per, rev=reversal/max(minutes, 1e-9),
                mono=mono/max(mono_n, 1), closing=mono_n, rough=float(np.median(rough)) if rough else math.nan,
                shown=shown/max(tracked, 1), near_shown=near_shown/max(near_tracked, 1), near=near_tracked,
                switch=100.*switches/max(shown_frames, 1), frames=shown_frames)


def table(results):
    keys = ["tracks", "frames", "up", "down", "rev", "closing", "mono", "rough", "shown", "near", "near_shown", "switch",
            "near_det", "near_unshown"]
    lines = ["video      "+" ".join(f"{k:>10}" for k in keys)]
    for video, s in results:
        cells = [f"{s[k]:>10d}" if isinstance(s[k], int) else f"{s[k]:>10.3f}" for k in keys]
        lines.append(f"{video[-8:]:<10} "+" ".join(cells))
    return "\n".join(lines)


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--videos", default=",".join(VIDEOS))
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--app", type=Path, default=APP)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = yaml.safe_load(value)
    videos = [v for v in args.videos.split(",") if (args.cache/v/"meta.pkl").exists()]
    started = time.perf_counter()
    jobs = [(str(args.cache), v, overrides, str(args.csv) if args.csv else "", str(args.app)) for v in videos]
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        results = list(pool.map(replay, jobs))
    print(f"[{args.tag or 'current'}] overrides={overrides} ({time.perf_counter()-started:.0f}s)")
    print(table(results), flush=True)
    if args.csv:
        import json
        (args.csv/"summary.json").write_text(json.dumps(dict(results), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
