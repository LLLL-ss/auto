"""Detection, tracking and ranging of one source tree against the Virtual KITTI 2 ground truth.

  python eval_vkitti.py --cache D:/codex_paper/output/vkitti-cache-20261211 [--app <tree>] [--set key=value ...]
                        [--tag NAME] [--csv DIR]

The ranger of the tree is replayed on the caches of cache_vkitti.py (tools/replay_ranging.py of the tree, its
obstacles.distance configuration + reference_scale 1 and the scene's camera height). --set changes obstacles.distance
keys as in replay_ranging.py. Detection / tracking come from the cache itself (made with the current tree).

Ground truth (datasets/vkitti2/textgt/<scene>/clone, camera 0): bbox.txt, info.txt (Car, Van, Truck), pose.txt.
  evaluated: box height >= 25 px, truncation <= 0.3, occupancy >= 0.5 (all classes are vehicles);
  ignored:   any other ground-truth box: an output overlapping it (IoU >= 0.5), or lying mostly inside it (>= 50 % of
             the output's own area, the KITTI DontCare rule), is neither a hit nor a false alarm. VKITTI2 boxes span
             the whole car including its occluded part, which a detector cannot see.
Matching: IoU >= 0.5, greedy by score, vehicle classes only (car, truck, bus; motorcycle and bicycle are not in the
ground truth, outputs of other classes are left out). Two output layers:
  model  the detector's rows after its own post-processing (score >= --model-score, default 0.45, the app's threshold)
  output the obstacles the app passes on (tracked boxes, flow / weak continuations included)
Tracking (output layer): per ground-truth track, the number of output track-id changes over its matched frames
(id switches), the number of gaps of 1-3 frames in its matches while the truth stays evaluated (flicker), and
class changes of the matched output (class flips).
Ranging: displayed distance (distance_valid) of matched outputs against the ground-truth ground-plane distance from
the camera's ground point to the nearest point of the object's footprint (pose.txt camera_space X/Z, ry, width,
length). Relative error |d - d_gt| / d_gt: median, 90 %, share within 10 % / 20 %, signed median (bias), per range bin.
Virtual KITTI 2 is a synthetic city (re-rendered KITTI sequences): cars and vans on paved roads with lane markings,
clear daylight in 'clone', a camera calibrated exactly. None of it is the rural recordings.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
GT = PROJECT / "datasets" / "vkitti2" / "textgt"
VEHICLE = {"car", "truck", "bus"}
BINS = ((0, 10), (10, 20), (20, 40), (40, 1e9))


def load_gt(scene, variant="clone"):
    folder = GT / scene / variant
    labels = {}
    for line in (folder / "info.txt").read_text().splitlines()[1:]:
        p = line.split()
        if p:
            labels[int(p[0])] = p[1]
    pose = {}
    for line in (folder / "pose.txt").read_text().splitlines()[1:]:
        p = line.split()
        if p and p[1] == "0":
            pose[(int(p[0]), int(p[2]))] = dict(w=float(p[4]), length=float(p[6]), X=float(p[13]), Y=float(p[14]),
                                               Z=float(p[15]), ry=float(p[16]))
    boxes = defaultdict(list)
    for line in (folder / "bbox.txt").read_text().splitlines()[1:]:
        p = line.split()
        if not p or p[1] != "0":
            continue
        frame, track = int(p[0]), int(p[2])
        l, r, t, b = (float(x) for x in p[3:7])
        trunc, occ = float(p[8]), float(p[9])
        evaluated = (b - t) >= 25 and trunc <= .3 and occ >= .5
        boxes[frame].append(dict(track=track, box=np.array([l, t, r, b]), evaluated=evaluated, label=labels.get(track),
                                 pose=pose.get((frame, track))))
    return boxes


def footprint_distance(pose):
    """Ground-plane distance from the camera's ground point to the nearest point of the footprint rectangle."""
    if pose is None:
        return math.nan
    c, s = math.cos(pose["ry"]), math.sin(pose["ry"])
    # KITTI convention: ry rotates around the camera Y axis; the length lies along x when ry = 0.
    rx, rz = np.array([c, -s]), np.array([s, c])
    p = np.array([-pose["X"], -pose["Z"]])                  # camera ground point relative to the object centre
    u, v = p @ rx, p @ rz
    u = np.clip(u, -pose["length"] / 2, pose["length"] / 2)
    v = np.clip(v, -pose["w"] / 2, pose["w"] / 2)
    nearest = u * rx + v * rz
    return float(np.linalg.norm(nearest - p))


def iou(a, b):
    lo, hi = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    inter = np.prod(np.maximum(hi - lo, 0.), axis=1)
    union = np.prod(a[2:] - a[:2]) + np.prod(b[:, 2:] - b[:, :2], axis=1) - inter
    return inter / np.maximum(union, 1e-9)


def match(gts, preds):
    """preds: list of (box, score, payload). Returns (matches [(gt index, pred index)], false alarms, ignored)."""
    order = sorted(range(len(preds)), key=lambda k: -preds[k][1])
    gb = np.array([g["box"] for g in gts]).reshape(-1, 4)
    used, out, fa, ign = set(), [], 0, 0
    for k in order:
        box = preds[k][0]
        if not len(gb):
            fa += 1
            continue
        ious = iou(box, gb)
        best, best_iou = None, .5
        for j in np.argsort(-ious):
            if ious[j] < .5:
                break
            if j in used:
                continue
            if gts[j]["evaluated"]:
                best, best_iou = j, ious[j]
                break
            best = ("ignore", j)
            break
        if best is None:
            # KITTI DontCare rule: an output lying mostly (>= 50 % of its own area) inside a ground-truth box that is not
            # evaluated (occluded, truncated, small) is ignored. VKITTI2 boxes span the whole car, occluded part
            # included, so a detector box of the visible part of an occluded car has IoU < 0.5 with it.
            lo, hi = np.maximum(box[:2], gb[:, :2]), np.minimum(box[2:], gb[:, 2:])
            ioa = np.prod(np.maximum(hi - lo, 0.), axis=1) / max(float(np.prod(box[2:] - box[:2])), 1e-9)
            if any(ioa[j] >= .5 and not gts[j]["evaluated"] for j in range(len(gts))):
                ign += 1
            else:
                fa += 1
        elif isinstance(best, tuple):
            used.add(best[1])
            ign += 1
        else:
            used.add(best)
            out.append((best, k))
    return out, fa, ign


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cache", type=Path, default=Path(r"D:/codex_paper/output/vkitti-cache-20261211"))
    a.add_argument("--app", type=Path, default=PROJECT / "01_软件" / "rural_av_sim")
    a.add_argument("--set", action="append", default=[])
    a.add_argument("--tag", default="")
    a.add_argument("--csv", type=Path)
    a.add_argument("--model-score", type=float, default=.45)
    a.add_argument("--from-csv", type=Path, help="read per-frame outputs written by replay_class_range.py instead of replaying")
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    import yaml
    replay = load_module(tree / "tools" / "replay_ranging.py", "replay_ranging_tree")
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = yaml.safe_load(value)
    total = defaultdict(float)
    errs, signed, by_bin = [], [], defaultdict(list)
    per_scene = []
    for folder in sorted(p for p in args.cache.iterdir() if (p / "meta.pkl").exists()):
        with (folder / "meta.pkl").open("rb") as stream:
            meta = pickle.load(stream)
        info = meta["vkitti"]
        names = meta["names"]
        scene_over = dict(reference_scale=1.0, camera_height_m=info["camera_height_m"], **overrides)
        if args.from_csv:
            csv_dir = str(args.from_csv)
        else:
            csv_dir = str(args.csv) if args.csv else str(HERE.parent / "复现输出" / "B" / "_vkitti_tmp")
            replay.replay((str(args.cache), folder.name, scene_over, csv_dir, str(tree)))
        rows = list(csv.DictReader((Path(csv_dir) / f"{folder.name}.csv").open(encoding="utf-8-sig")))
        out_by_frame = defaultdict(list)
        for r in rows:
            if r["cls"] in VEHICLE:
                out_by_frame[int(r["frame"])].append(r)
        gt = load_gt(info["scene"], info["variant"])
        raw_by_frame = {}
        for chunk in sorted(folder.glob("chunk_*.pkl")):
            with chunk.open("rb") as stream:
                for f in pickle.load(stream):
                    raw_by_frame[f["frame"]] = f["raw"]
        s = defaultdict(float)
        track_ids, track_cls, track_hits = defaultdict(list), defaultdict(list), defaultdict(list)
        for frame in sorted(raw_by_frame):
            gts = gt.get(frame, [])
            n_eval = sum(g["evaluated"] for g in gts)
            s["gt"] += n_eval
            raw = raw_by_frame[frame]
            model = [(row[:4], float(row[4]), None) for row in raw
                     if names.get(int(row[5])) in VEHICLE and row[4] >= args.model_score]
            m, fa, _ = match(gts, model)
            s["model_tp"] += len(m)
            s["model_fp"] += fa
            outs = [(np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]), float(r["score"]), r)
                    for r in out_by_frame.get(frame, [])]
            m, fa, _ = match(gts, outs)
            s["out_tp"] += len(m)
            s["out_fp"] += fa
            matched = {gts[j]["track"]: outs[k][2] for j, k in m}
            for g in gts:
                if g["evaluated"]:
                    track_hits[g["track"]].append((frame, g["track"] in matched))
            for j, k in m:
                g, r = gts[j], outs[k][2]
                track_ids[g["track"]].append(r["track"])
                track_cls[g["track"]].append(r["cls"])
                if r["shown"] == "1" and r["distance"] != "":
                    d, d_gt = float(r["distance"]), footprint_distance(g["pose"])
                    if math.isfinite(d_gt) and d_gt > 1.:
                        e = (d - d_gt) / d_gt
                        errs.append(abs(e))
                        signed.append(e)
                        for lo, hi in BINS:
                            if lo <= d_gt < hi:
                                by_bin[(lo, hi)].append(e)
                        s["ranged"] += 1
                s["matched"] += 1
        for track, ids in track_ids.items():
            ids = [x for x in ids if x != ""]
            s["id_switch"] += sum(1 for p, q in zip(ids, ids[1:]) if p != q)
            cls = track_cls[track]
            s["class_flip"] += sum(1 for p, q in zip(cls, cls[1:]) if p != q)
        for track, hits in track_hits.items():
            flags = [h for _, h in hits]
            k = 0
            while k < len(flags):
                if flags[k]:
                    k += 1
                    continue
                j = k
                while j + 1 < len(flags) and not flags[j + 1]:
                    j += 1
                if k > 0 and j + 1 < len(flags) and j - k + 1 <= 3:
                    s["flicker"] += 1
                k = j + 1
        s["tracks"] = len(track_ids)
        s["frames"] = len(raw_by_frame)
        per_scene.append((folder.name, dict(s), info["camera_height_m"]))
        for k, v in s.items():
            total[k] += v
    def pr(tp, fp, gt):
        return f"{100. * tp / max(gt, 1):.1f}% / {100. * tp / max(tp + fp, 1):.1f}%"
    print(f"# VKITTI2 clone, {args.tag or tree}\n")
    print("| 场景 | 帧 | 相机高度（m） | 真值框（评估） | 模型层 召回/精度 | 输出层 召回/精度 | 换号 | 闪断（1–3 帧） | 类别翻转 | 有距离的匹配 |")
    print("|---|---:|---:|---:|---|---|---:|---:|---:|---:|")
    for name, s, h in per_scene + [("合计", dict(total), math.nan)]:
        s = defaultdict(float, s)
        print(f"| {name} | {s['frames']:.0f} | {h:.3f} | {s['gt']:.0f} | {pr(s['model_tp'], s['model_fp'], s['gt'])} | "
              f"{pr(s['out_tp'], s['out_fp'], s['gt'])} | {s['id_switch']:.0f} | {s['flicker']:.0f} | "
              f"{s['class_flip']:.0f} | {s.get('ranged', 0):.0f} / {s.get('matched', 0):.0f} |")
    e, sg = np.array(errs), np.array(signed)
    print(f"\n测距（{len(e)} 个有距离的匹配）：相对误差中位 {100 * np.median(e):.1f}%，90% {100 * np.quantile(e, .9):.1f}%，"
          f"10% 以内 {100 * np.mean(e <= .1):.1f}%，20% 以内 {100 * np.mean(e <= .2):.1f}%，带符号中位 {100 * np.median(sg):+.1f}%\n")
    print("| 真值距离 | 个数 | 相对误差中位 | 90% | 带符号中位 |\n|---|---:|---:|---:|---:|")
    for (lo, hi) in BINS:
        v = np.array(by_bin[(lo, hi)])
        if len(v):
            print(f"| {lo}–{'' if hi > 1e8 else hi} m | {len(v)} | {100 * np.median(np.abs(v)):.1f}% | "
                  f"{100 * np.quantile(np.abs(v), .9):.1f}% | {100 * np.median(v):+.1f}% |")
    summary = dict(tag=args.tag, sets=args.set, total=dict(total), range_rel_median=float(np.median(e)),
                   range_rel_p90=float(np.quantile(e, .9)), range_signed_median=float(np.median(sg)),
                   scenes=[dict(name=n, **s) for n, s, _ in per_scene])
    print("\nJSON " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
