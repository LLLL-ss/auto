"""Contact sheet of raw video frames (no network), picked by frame number or by a category of the cached results.

  python sheet.py --video 29415_1 --frames 100,220,340 --out sheets\\a.jpg
  python sheet.py --video 29415_1 --category low:近处双侧 --count 9 --out sheets\\b.jpg --cache cache_base_slim
  python sheet.py --list --cache cache_base_slim            # categories and their sizes

Category = <road status>:<substring of the road reason>  (empty substring = any), or  measured<0.45  /  adv:<state>:<substring>
Each tile is labelled with the frame number; the legend with status, confidence, measured confidence and advice is printed.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from analyze import load

VIDEOS = Path(r"D:\codex_paper\自动驾驶项目\02_原始数据\行车录像")
WEIGHTS = {"coverage": 1.0, "bilateral": 0.8, "fit": 1.0, "inlier": 0.8, "seg": 0.6, "range": 0.8, "temporal": 1.0}


def measured(parts):
    keys = [k for k in parts if k in WEIGHTS]
    if not keys:
        return 0.
    return math.exp(sum(WEIGHTS[k] * math.log(max(float(parts[k]), 1e-3)) for k in keys) / sum(WEIGHTS[k] for k in keys))


def matches(row, category):
    road = row["road"]
    if category.startswith("measured<"):
        return road["status"] in ("ok", "low") and measured(road["parts"]) < float(category.split("<")[1])
    if category.startswith("adv:"):
        _, state, text = (category.split(":", 2) + [""])[:3]
        return row["adv"][0] == state and text in row["adv"][1]
    status, _, text = category.partition(":")
    return road["status"] == status and text in road["reason"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", default=None)
    a.add_argument("--frames", default="")
    a.add_argument("--category", default="")
    a.add_argument("--count", type=int, default=9)
    a.add_argument("--columns", type=int, default=3)
    a.add_argument("--width", type=int, default=420)
    a.add_argument("--cache", type=Path, default=Path("cache_base_slim"))
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--list", action="store_true")
    a.add_argument("--skip", type=int, default=0, help="ignore frames before this one")
    args = a.parse_args()
    data = load(args.cache, args.video)
    if args.list:
        for name, rows in data.items():
            groups = Counter((r["road"]["status"], r["road"]["reason"].split("；")[0][:22]) for r in rows)
            print(name, len(rows))
            for index, ((status, reason), count) in enumerate(groups.most_common(16)):
                print(f"   #{index:<2d} {count:6d} {status}:{reason}")
            weak = sum(matches(r, "measured<0.45") for r in rows)
            print(f"   {weak:6d} measured<0.45 (status ok/low)")
        return
    rows = data[args.video]
    by_frame = {r["frame"]: r for r in rows}
    if args.frames:
        frames = [int(v) for v in args.frames.split(",") if v]
    else:
        category = args.category
        if category.startswith("#"):       # index printed by --list (command lines cannot carry the Chinese reason)
            groups = Counter((r["road"]["status"], r["road"]["reason"].split("；")[0][:22]) for r in rows)
            status, reason = groups.most_common(16)[int(category[1:])][0]
            pool = [r["frame"] for r in rows if r["frame"] >= args.skip and r["road"]["status"] == status
                    and r["road"]["reason"].split("；")[0][:22] == reason]
            print("group", status, reason)
        else:
            pool = [r["frame"] for r in rows if r["frame"] >= args.skip and matches(r, category)]
        if not pool:
            print("no frame in this category")
            return
        frames = [pool[i] for i in np.unique(np.linspace(0, len(pool) - 1, min(args.count, len(pool))).round().astype(int))]
        print(f"category {args.category}: {len(pool)} frames, showing {len(frames)}")
    capture = cv2.VideoCapture(str(VIDEOS / f"云E{args.video}.mp4"))
    tiles = []
    for frame in frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        if not ok:
            continue
        scale = args.width / image.shape[1]
        tile = cv2.resize(image, (args.width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (118, 26), (0, 0, 0), -1)
        cv2.putText(tile, str(frame), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
        row = by_frame.get(frame)
        if row:
            road = row["road"]
            print(f"  {frame}: {road['status']} {road['confidence']:.2f} measured {measured(road['parts']):.2f} | {road['reason'][:40]} | "
                  f"{row['adv'][0]} {row['adv'][1][:28]} | wiper {int(row['wiper'])} speed {row['speed'] if row['speed'] is not None else float('nan'):.1f}")
    capture.release()
    if not tiles:
        return
    columns = min(args.columns, len(tiles))
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(args.out))
    print("wrote", args.out, sheet.shape)


if __name__ == "__main__":
    main()
