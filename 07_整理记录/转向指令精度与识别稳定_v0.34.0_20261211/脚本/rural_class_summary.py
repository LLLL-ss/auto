"""Summary of rural_class_sweep.sh: per recording and over the four, class stability, range stability and the cost.

  python rural_class_summary.py OUT_DIR 0 2 3 4 6

Reads OUT_DIR/rural_hold<N>.txt (the JSON line of replay_class_range.py) and OUT_DIR/rural_hold<N>_csv/*.csv.
Cost columns, from the per-frame rows. A row is compared with the row of the hold-off run (the first N given) that has
the same frame, track id and box, never by row number: the rows of one frame come out in another order once a class
changes, and an extra box shifts every later row.
  held       vehicle / cycle / animal rows shown with the track's class while this frame's detector said a sibling
             class (track_hold), %
  dist diff  matched rows whose displayed distance differs from the hold-off run by more than 5 % and 0.5 m: count
             (share of all rows); median relative change of those rows
  extra      rows without a counterpart in the hold-off run (a box shown in addition) / hold-off rows without one
Range columns of replay_ranging.score (per video, frames-weighted over the four): up / down = upward / downward steps
> 15 % and 2 m per 1000 shown frames; rev = reversals per track-minute; switch = source changes per 100 shown frames;
shown = shown / tracked.

The first version (2026-12-11 08:21) paired rows by row number and reported about 10 % of the rows of 云E29729_1/_2 as
changed in distance; those were different objects compared with each other.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

VIDEOS = ["云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2"]
FAM = {"car", "bus", "truck", "bicycle", "motorcycle", "dog", "horse", "sheep", "cow"}


def load(out, n):
    text = (out / f"rural_hold{n}.txt").read_text("utf8")
    line = next(l for l in text.splitlines() if l.startswith("JSON "))
    return json.loads(line[5:])["results"]


def rows(out, n, video):
    with (out / f"rural_hold{n}_csv" / f"{video}.csv").open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def keyed(table):
    out = defaultdict(list)
    for x in table:
        out[(x["frame"], x["track"], x["x1"], x["y1"], x["x2"], x["y2"])].append(x)
    return out


def compare(base, cur):
    """Rows matched by frame, track id and box: (distance differs, relative changes, extra rows, missing rows)."""
    a, b = keyed(base), keyed(cur)
    diff, changes = 0, []
    for k, ys in b.items():
        for x, y in zip(a.get(k, []), ys):
            if x["distance"] and y["distance"]:
                da, db = float(x["distance"]), float(y["distance"])
                if abs(db - da) > max(.05 * da, .5):
                    diff += 1
                    changes.append((db - da) / da)
    extra = sum(max(len(ys) - len(a.get(k, [])), 0) for k, ys in b.items())
    missing = sum(max(len(xs) - len(b.get(k, [])), 0) for k, xs in a.items())
    return diff, changes, extra, missing


def median_pct(values):
    return 100. * float(np.median(values)) if values else 0.


def main():
    out = Path(sys.argv[1])
    holds = sys.argv[2:]
    res = {n: load(out, n) for n in holds}
    base_rows = {v: rows(out, holds[0], v) for v in VIDEOS}
    print("## 四段录像：类别保持帧数扫描（障碍物缓存重放，2026-12-11 缓存）\n")
    print("| 方案 | 录像 | 类别轨迹 | 类别翻转 / 每轨迹分钟 | 其中 1–3 帧即回 | 跨类族 | 少数类别帧 | 距离 up / down（‰帧） | "
          "rev（/轨迹分） | 来源切换（/100帧） | 显示率 | 保持中的帧 | 距离与关闭时不同（>5%）行数 / 中位变化 | 多出 / 少了的行 |")
    print("|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|")
    for n in holds:
        tot = dict(tracks=0, flips=0, single=0, cross=0, minutes=0., minority=0., frames=0, up=0., down=0., rev=0.,
                   switch=0., shown=0., held=0, famrows=0, rows=0, diff=0, changes=[], extra=0, missing=0)
        for v in VIDEOS:
            r = res[n][v]
            cur = rows(out, n, v)
            fam = [x for x in cur if x["cls"] in FAM]
            held = sum(x.get("classification") == "track_hold" for x in fam)
            diff, changes, extra, missing = compare(base_rows[v], cur)
            minutes = r["class_flips"] / r["class_flips_per_track_min"] if r["class_flips_per_track_min"] else 0.
            print(f"| hold {n} | {v} | {r['class_tracks']} | {r['class_flips']} / {r['class_flips_per_track_min']:.2f} | "
                  f"{r['class_single']} | {r['class_cross']} | {r['class_minority_pct']:.2f}% | "
                  f"{r['up']:.3f} / {r['down']:.3f} | {r['rev']:.2f} | {r['switch']:.2f} | {r['shown']:.3f} | "
                  f"{100. * held / max(len(fam), 1):.2f}% | {diff} / {median_pct(changes):+.1f}% | {extra} / {missing} |")
            w = r["frames"]
            tot["tracks"] += r["class_tracks"]; tot["flips"] += r["class_flips"]; tot["single"] += r["class_single"]
            tot["cross"] += r["class_cross"]; tot["minutes"] += minutes
            tot["up"] += r["up"] * w; tot["down"] += r["down"] * w; tot["switch"] += r["switch"] * w
            tot["shown"] += r["shown"] * w; tot["frames"] += w; tot["rev"] += r["rev"] * w
            tot["held"] += held; tot["famrows"] += len(fam); tot["minority"] += r["class_minority_pct"] * len(fam)
            tot["rows"] += len(base_rows[v]); tot["diff"] += diff; tot["changes"] += changes
            tot["extra"] += extra; tot["missing"] += missing
        f = max(tot["frames"], 1)
        per_min = tot["flips"] / tot["minutes"] if tot["minutes"] else float("nan")
        print(f"| **hold {n}** | **四段** | {tot['tracks']} | **{tot['flips']}** / {per_min:.2f} | {tot['single']} | {tot['cross']} | "
              f"{tot['minority'] / max(tot['famrows'], 1):.2f}% | {tot['up'] / f:.3f} / {tot['down'] / f:.3f} | {tot['rev'] / f:.2f} | "
              f"{tot['switch'] / f:.2f} | {tot['shown'] / f:.3f} | {100. * tot['held'] / max(tot['famrows'], 1):.2f}% | "
              f"{tot['diff']}（{100. * tot['diff'] / max(tot['rows'], 1):.3f}%）/ {median_pct(tot['changes']):+.1f}% | "
              f"{tot['extra']} / {tot['missing']} |")


if __name__ == "__main__":
    main()
