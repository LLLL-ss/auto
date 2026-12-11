"""Compare two `window_report.py` runs frame by frame on identical windows.

Reports, per video and overall:
- processing time (mean / p50 / p95) and frames per second;
- road-mask flicker: share of mask pixels that flip and flip back within three
  frames (A,B,A), and the frame-to-frame changed share; vehicle motion alone
  moves the mask smoothly and does not produce A,B,A flips;
- displayed boundary jitter: second difference of the scanned left/right edges;
- obstacle labels, distance availability and class changes;
- steering and corridor differences, and whether the two runs are identical.
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def masks(rows):
    out = []
    for r in rows:
        if r["mask"] is None:
            out.append(None)
        else:
            h, w = r["mask_shape"]
            out.append(np.unpackbits(r["mask"], axis=1)[:, :w].astype(bool))
    return out


def flicker(rows):
    """(A,B,A flip share, changed share) relative to the mask area, summed over the window."""
    m = masks(rows)
    flips = changed = area = 0
    turning_flips = turning_area = 0
    for i in range(1, len(m) - 1):
        a, b, c = m[i - 1], m[i], m[i + 1]
        if a is None or b is None or c is None:
            continue
        flip = int(np.count_nonzero((a != b) & (a == c)))
        size = int(max(np.count_nonzero(a | b | c), 1))
        flips += flip
        changed += int(np.count_nonzero(a != b))
        area += size
        if abs(rows[i]["yaw_rate"]) >= 4. if math.isfinite(rows[i]["yaw_rate"]) else False:
            turning_flips += flip
            turning_area += size
    return flips, changed, area, turning_flips, turning_area


def edge_jitter(rows):
    """Mean absolute second difference (px) of the scanned road edges at matching rows."""
    total = n = 0.
    for i in range(1, len(rows) - 1):
        trio = rows[i - 1:i + 2]
        if any(r["rows_v"] is None or r["edge_left"] is None for r in trio):
            continue
        if not (len(trio[0]["rows_v"]) == len(trio[1]["rows_v"]) == len(trio[2]["rows_v"])):
            continue
        if not (np.allclose(trio[0]["rows_v"], trio[1]["rows_v"], atol=1.5)
                and np.allclose(trio[1]["rows_v"], trio[2]["rows_v"], atol=1.5)):
            continue
        for key in ("edge_left", "edge_right"):
            second = trio[0][key] - 2 * trio[1][key] + trio[2][key]
            second = second[np.isfinite(second)]
            total += float(np.abs(second).sum())
            n += len(second)
    return total, n


def summarize(run):
    by_video = defaultdict(lambda: defaultdict(float))
    labels = defaultdict(Counter)
    for window in run["windows"]:
        rows = window["frames"]
        s = by_video[window["video"]]
        ms = [r["wall_ms"] for r in rows]
        s.setdefault("ms", [])
        s["ms"] = list(s["ms"]) + ms if isinstance(s["ms"], list) else ms
        f, c, a, tf, ta = flicker(rows)
        s["flip"] += f
        s["changed"] += c
        s["area"] += a
        s["tflip"] += tf
        s["tarea"] += ta
        jt, jn = edge_jitter(rows)
        s["jitter"] += jt
        s["jitter_n"] += jn
        for i, r in enumerate(rows):
            s["frames"] += 1
            s["turn_valid"] += r["turn_valid"]
            s["guidance"] += r["guidance_valid"]
            s["unverified"] += r["guidance_unverified"]
            s["road_ok"] += r["road_status"] in ("ok", "low", "hold")
            if i:
                s["status_switch"] += r["road_status"] != rows[i - 1]["road_status"]
                s["road_source_switch"] += r["road_source"] != rows[i - 1]["road_source"]
            for o in r["obstacles"]:
                labels[window["video"]][o["cls"]] += 1
                s["obstacles"] += 1
                s["no_distance"] += not (math.isfinite(o["dist"]) and o["dist"] >= 0)
                s["flow_held"] += o["src"] != "detector"
    return by_video, labels


def table(by_video):
    rows = []
    for video, s in list(by_video.items()) + [("全部", None)]:
        if s is None:
            s = defaultdict(float)
            s["ms"] = []
            for other in by_video.values():
                for key, value in other.items():
                    s[key] = (list(s["ms"]) + list(value)) if key == "ms" else s[key] + value
        ms = np.asarray(s["ms"])
        rows.append((video, int(s["frames"]), ms.mean(), np.median(ms), np.percentile(ms, 95), 1e3 / ms.mean(),
                     100 * s["flip"] / max(s["area"], 1), 100 * s["tflip"] / max(s["tarea"], 1),
                     100 * s["changed"] / max(s["area"], 1), s["jitter"] / max(s["jitter_n"], 1),
                     int(s["status_switch"]), int(s["road_source_switch"]),
                     100 * s["guidance"] / max(s["frames"], 1), 100 * s["turn_valid"] / max(s["frames"], 1),
                     int(s["obstacles"]), int(s["no_distance"]), int(s["flow_held"])))
    return rows


HEAD = ("video frames mean_ms p50 p95 fps flip% flip_turn% changed% edge_jit status_sw source_sw "
        "corridor% turn% obstacles no_dist flow").split()


def show(name, rows):
    print(f"== {name}")
    print(" ".join(f"{h:>11}" for h in HEAD))
    for row in rows:
        print(" ".join(f"{v:>11}" if isinstance(v, (str, int)) else f"{v:>11.2f}" for v in row))


def differences(a, b):
    key = lambda w: (w["video"], w["start"])
    other = {key(w): w for w in b["windows"]}
    n = same_mask = 0
    turn_diff, poly_diff, mask_diff = [], [], []
    class_changes = Counter()
    for window in a["windows"]:
        match = other.get(key(window))
        if match is None:
            continue
        for ra, rb in zip(window["frames"], match["frames"]):
            n += 1
            if ra["mask"] is not None and rb["mask"] is not None:
                ma = np.unpackbits(ra["mask"], axis=1)
                mb = np.unpackbits(rb["mask"], axis=1)
                d = float(np.count_nonzero(ma != mb)) / max(np.count_nonzero(ma | mb), 1)
                mask_diff.append(d)
                same_mask += d == 0
            if ra["turn_valid"] and rb["turn_valid"]:
                turn_diff.append(abs(ra["turn_deg"] - rb["turn_deg"]))
            elif ra["turn_valid"] != rb["turn_valid"]:
                turn_diff.append(math.inf)
            pa, pb = ra["guidance_px"], rb["guidance_px"]
            if pa is not None and pb is not None and pa.shape == pb.shape:
                poly_diff.append(float(np.abs(pa - pb).max()))
            elif (pa is None) != (pb is None) or (pa is not None and pa.shape != pb.shape):
                poly_diff.append(math.inf)
            ca = Counter(o["cls"] for o in ra["obstacles"])
            cb = Counter(o["cls"] for o in rb["obstacles"])
            for cls in set(ca) | set(cb):
                if ca[cls] != cb[cls]:
                    class_changes[cls] += cb[cls] - ca[cls]
    td = np.asarray(turn_diff) if turn_diff else np.zeros(1)
    pd = np.asarray(poly_diff) if poly_diff else np.zeros(1)
    md = np.asarray(mask_diff) if mask_diff else np.zeros(1)
    print(f"== 逐帧差异（{n} 帧）")
    print(f"路面掩码完全相同 {same_mask}/{len(mask_diff)}；差异占比 中位 {np.median(md):.4f} P95 {np.percentile(md, 95):.4f}")
    finite = td[np.isfinite(td)]
    print(f"建议角：有效性不同 {int(np.sum(~np.isfinite(td)))} 帧；|差| 中位 {np.median(finite) if len(finite) else 0:.3f}° "
          f"P95 {np.percentile(finite, 95) if len(finite) else 0:.3f}° 最大 {finite.max() if len(finite) else 0:.3f}°")
    finite = pd[np.isfinite(pd)]
    print(f"走廊多边形：有无/点数不同 {int(np.sum(~np.isfinite(pd)))} 帧；最大像素差 中位 "
          f"{np.median(finite) if len(finite) else 0:.2f} P95 {np.percentile(finite, 95) if len(finite) else 0:.2f}")
    print(f"障碍物类别计数变化（新−旧）：{dict(class_changes)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    loaded = [load(p) for p in args.runs]
    for path, run in zip(args.runs, loaded):
        by_video, labels = summarize(run)
        show(path.stem, table(by_video))
        print("类别帧次：", {v: dict(c) for v, c in labels.items()})
    if len(loaded) == 2:
        differences(*loaded)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
