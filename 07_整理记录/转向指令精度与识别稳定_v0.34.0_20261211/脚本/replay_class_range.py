"""Replay the class consensus and the ranger of a source tree on obstacle caches; class and range stability metrics.

  python replay_class_range.py --cache DIR [--videos a,b] [--app TREE] [--cls key=value ...] [--set key=value ...]
                               [--csv DIR] [--tag NAME] [--vkitti]

Per frame of tools/cache_obstacle_inputs.py (or cache_vkitti.py) caches: the detector's class of every detector
observation is restored (a 'temporal_consensus' or 'track_hold' revision is undone: cls = original_cls), ClassConsensus of the tree
runs again with obstacles.classification of the tree's default.yaml + --cls overrides, then the ranger exactly as
tools/replay_ranging.py of the tree (provisional near boxes, depth patches, speed). Optical-flow continuations keep the
class stored in the cache (approximation: in the app they would carry the class the hold gives).

With --cls hold_frames=0 and the tree of v0.33.0 the output equals tools/replay_ranging.py (checked by same_off).

Class metrics (vehicle, person, cycle, animal tracks with >= 16 frames):
  flips    class changes of a track between consecutive frames, per track-minute and in total
  single   changes that come back within 3 frames (a one-to-three-frame excursion)
  minority frames whose class differs from the track's most frequent class, %
  cross    flips across families (car <-> person etc.), which the hold does not touch
Range metrics: replay_ranging.score of the tree (up>15%, dn>15%, rev, mono, rough, shown, switch).
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = ["云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2"]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse(items):
    import yaml
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        out[key] = yaml.safe_load(value)
    return out


def replay(job):
    cache, video, cls_over, dist_over, csv_dir, tree = job
    sys.path.insert(0, tree)
    import yaml
    from ruralav.perception.classification import ClassConsensus
    from ruralav.perception.ranging import ObstacleRanger
    from ruralav.perception.obstacles import provisional_obstacles
    rr = load_module(Path(tree) / "tools" / "replay_ranging.py", "replay_ranging_tree")
    folder = Path(cache) / video
    with (folder / "meta.pkl").open("rb") as stream:
        meta = pickle.load(stream)
    cfg = meta["cfg"]
    current = yaml.safe_load((Path(tree) / "configs/default.yaml").read_text(encoding="utf-8"))
    distance = copy.deepcopy(current["obstacles"]["distance"])
    if "vkitti" in meta:
        distance.update(reference_scale=1.0, camera_height_m=meta["vkitti"]["camera_height_m"])
    for key, value in dist_over.items():
        target = distance
        *parents, leaf = key.split(".")
        for name in parents:
            target = target.setdefault(name, {})
        target[leaf] = value
    cfg["obstacles"]["distance"] = distance
    klass = copy.deepcopy(current["obstacles"].get("classification", {}))
    klass.update(cls_over)
    cfg["obstacles"]["classification"] = klass
    consensus = ClassConsensus(cfg)
    cam = meta["camera"]
    ranger = ObstacleRanger(cfg, cam, meta["calib"], meta["selfcal"])
    W, H = meta["width"], meta["height"]
    instant = current["obstacles"].get("instant_near", {})
    names = meta["names"]
    rows, last = [], None
    depth = np.full((H, W), np.nan, np.float32)
    for chunk in sorted(folder.glob("chunk_*.pkl")):
        with chunk.open("rb") as stream:
            frames = pickle.load(stream)
        for f in frames:
            if last is not None and f["frame"] != last + 1:
                ranger.reset()
                consensus.reset()
            last = f["frame"]
            cam.pitch = f["pitch"]
            obstacles = []
            for ob in copy.deepcopy(f["obstacles"]):
                if ob.classification_source in ("temporal_consensus", "track_hold"):
                    ob = replace(ob, cls=ob.original_cls, original_cls="", classification_source="detector",
                                 classification_note="")
                obstacles.append(ob)
            detector = [ob for ob in obstacles if ob.track_id is not None and ob.detection_source == "detector"]
            redone = iter(consensus.update(detector, f["t"]))
            obstacles = [next(redone) if (ob.track_id is not None and ob.detection_source == "detector") else ob
                         for ob in obstacles]
            obstacles += provisional_obstacles(f["raw"], names, obstacles, W, H, instant)
            used = []
            for k, (a, b, patch) in f["patches"].items():
                depth[b:b + patch.shape[0], a:a + patch.shape[1]] = patch
                used.append((a, b, patch.shape))
            if "speed_mps" in ranger.update.__code__.co_varnames:
                ranger.update(obstacles, f["t"], depth if used else None, speed_mps=f["speed"])
            else:
                ranger.update(obstacles, f["t"], depth if used else None)
            for a, b, shape in used:
                depth[b:b + shape[0], a:a + shape[1]] = np.nan
            for ob in obstacles:
                rows.append(dict(
                    frame=f["frame"], t_s=round(f["t"], 4), speed=round(f["speed"], 2),
                    wiper=int(f["wiper"]), track=ob.track_id, cls=ob.cls, score=round(ob.score, 3),
                    x1=round(ob.box[0], 1), y1=round(ob.box[1], 1), x2=round(ob.box[2], 1), y2=round(ob.box[3], 1),
                    detection=ob.detection_source, shown=int(ob.distance_valid),
                    distance=round(ob.distance_m, 3) if ob.distance_valid else "", status=ob.distance_status,
                    source=ob.distance_source, target=ob.distance_target,
                    ground=round(ob.distance_ground_m, 2) if math.isfinite(ob.distance_ground_m) else "",
                    depth=round(ob.distance_depth_m, 2) if math.isfinite(ob.distance_depth_m) else "",
                    height=round(ob.distance_height_m, 2) if math.isfinite(ob.distance_height_m) else "",
                    std=round(ob.distance_std_m, 2) if math.isfinite(ob.distance_std_m) else "",
                    note=ob.distance_note[:60], classification=ob.classification_source))
    if csv_dir:
        Path(csv_dir).mkdir(parents=True, exist_ok=True)
        with (Path(csv_dir) / f"{video}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, rr.COLUMNS + ["classification"], restval="")
            writer.writeheader()
            writer.writerows(rows)
    result = rr.score(rows, H)
    result.update(class_metrics(rows, meta.get("fps") or 16.))
    return video, result


def family(name):
    if name in {"car", "bus", "truck"}:
        return "vehicle"
    if name in {"bicycle", "motorcycle"}:
        return "cycle"
    if name in {"dog", "horse", "sheep", "cow"}:
        return "animal"
    return name


def class_metrics(rows, fps):
    tracks = defaultdict(list)
    for r in rows:
        if r["track"] is not None and family(r["cls"]) in ("vehicle", "person", "cycle", "animal"):
            tracks[r["track"]].append((r["frame"], r["cls"]))
    flips = single = cross = minority = frames = 0
    minutes = 0.
    for seq in tracks.values():
        if len(seq) < 16:
            continue
        seq.sort()
        cls = [c for _, c in seq]
        frames += len(cls)
        top = Counter(cls).most_common(1)[0][0]
        minority += sum(c != top for c in cls)
        minutes += len(cls) / fps / 60.
        for k in range(1, len(cls)):
            if cls[k] != cls[k - 1]:
                flips += 1
                cross += family(cls[k]) != family(cls[k - 1])
                if any(cls[j] == cls[k - 1] for j in range(k + 1, min(len(cls), k + 4))):
                    single += 1
    return dict(class_tracks=sum(len(s) >= 16 for s in tracks.values()), class_flips=flips,
                class_flips_per_track_min=flips / max(minutes, 1e-9), class_single=single, class_cross=cross,
                class_minority_pct=100. * minority / max(frames, 1))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--videos", default=",".join(VIDEOS))
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--cls", action="append", default=[])
    a.add_argument("--set", action="append", default=[])
    a.add_argument("--csv", type=Path)
    a.add_argument("--tag", default="")
    args = a.parse_args()
    videos = [v for v in args.videos.split(",") if (args.cache / v / "meta.pkl").exists()]
    jobs = [(str(args.cache), v, parse(args.cls), parse(args.set), str(args.csv) if args.csv else "",
             str(args.app.resolve())) for v in videos]
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        results = dict(pool.map(replay, jobs))
    keys = ("tracks", "up", "down", "rev", "mono", "rough", "shown", "switch")
    print(f"## {args.tag or args.cls}\n")
    print("| 录像 | 类别轨迹 | 类别翻转（次 / 每轨迹分钟） | 其中1–3帧即回 | 跨类族 | 少数类别帧 | " + " | ".join(keys) + " |")
    print("|---|---:|---|---:|---:|---:|" + "---:|" * len(keys))
    for v in videos:
        r = results[v]
        vals = " | ".join(f"{r[k]:.3f}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys)
        print(f"| {v} | {r['class_tracks']} | {r['class_flips']} / {r['class_flips_per_track_min']:.2f} | "
              f"{r['class_single']} | {r['class_cross']} | {r['class_minority_pct']:.2f}% | {vals} |")
    print("\nJSON " + json.dumps(dict(tag=args.tag, cls=args.cls, sets=args.set, results=results), ensure_ascii=False,
                                  default=float))


if __name__ == "__main__":
    main()
