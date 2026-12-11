"""Replay a recorded window (backend_bench.py record) and show how the free road beside a hazard was measured.

  python hazard_debug.py --dir rec_29729_2_4660 [--app tree\\cand] --first 4716 --last 4722 --out sheets\\hz
For every frame in [first, last]: the advice, each assessed hazard with its verdict, and for both sides the
scan (one line per cross-section: forward distance, cells F free / B not road or another object / H hidden
by the object itself / O outside the image). With --out an image per frame: road mask (green tint), the
object box (yellow) and the scanned cells (green free, red blocked, blue hidden).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

import backend_bench as bench

LETTER = "FBOH"
COLOR = {0: (0, 220, 0), 1: (0, 0, 255), 3: (255, 120, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--app", default=None)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true", help="no per-station lines")
    args = ap.parse_args()
    folder = Path(args.dir).resolve()
    out = Path(args.out).resolve() if args.out else None
    meta = json.loads((folder/"meta.json").read_text(encoding="utf-8"))
    video = bench.VIDEOS/("云E"+meta["video"]+".mp4")
    pipe, source = bench.build(Path(args.app).resolve() if args.app else bench.APP, video)
    tape = bench.Tape(folder, False)
    bench.install(pipe, tape)
    from ruralav.perception import passing
    original = passing.side_clearance
    calls = []

    def traced(road, cam, blocker, obstacles, side, size, options=None, offset_m=0., scale=1., debug=None):
        debug = {} if debug is None else debug
        result = original(road, cam, blocker, obstacles, side, size, options, offset_m, scale, debug)
        calls.append(dict(side=side, track=blocker.track_id, box=tuple(blocker.box), result=result, debug=debug,
                          road=road, offset=offset_m, scale=scale, forward=blocker.distance_forward_m))
        return result

    passing.side_clearance = traced
    if out:
        out.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(meta["start"])
    for _ in range(meta["frames"]):
        frame, pixels = source.read()
        if pixels is None or frame > args.last:
            break
        calls.clear()
        tape.begin(frame)
        result = pipe.process(frame, source.time_of(frame), pixels)
        tape.end()
        if frame < args.first:
            continue
        adv = result.advisory
        print(f"--- frame {frame}: {adv.state} {adv.reason[:150]}")
        for ob in result.obstacles:
            if ob.cls in passing.HAZARD_CLASSES:
                print(f"   #{ob.track_id} {ob.cls} score {ob.score:.2f} box ({ob.box[0]:.0f},{ob.box[1]:.0f},{ob.box[2]:.0f},{ob.box[3]:.0f}) "
                      f"zone {ob.zone} in corridor {ob.in_corridor} forward {ob.distance_forward_m:.1f} m lateral {ob.distance_lateral_m:.1f} m "
                      f"verdict {ob.clear_kind!r} w {ob.size_width_m:.2f} h {ob.size_height_m:.2f} {ob.clear_note}")
        canvas = pixels.copy() if out else None
        if out and calls:
            mask = cv2.resize(calls[0]["road"].astype(np.uint8), (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            tint = canvas.copy()
            tint[mask] = (0.6*tint[mask]+0.4*np.array([0, 160, 0])).astype(np.uint8)
            canvas = tint
        for call in calls:
            width, _, reason = call["result"]
            name = "left" if call["side"] > 0 else "right"
            d = call["debug"]
            print(f"   #{call['track']} {name}: free width {width} {reason} | object edge y {d.get('edge', math.nan):.2f} m, scan starts at y {d.get('y0', math.nan):.2f} m, "
                  f"x_block {d.get('x_block', math.nan):.1f} (reported {call['forward']:.1f} m, scale {call['scale']:.2f}, offset {call['offset']:.2f})")
            if "state" not in d:
                continue
            for i, x in enumerate(d["xs"]):
                if not args.quiet:
                    print(f"      x {(x-call['offset'])*call['scale']:5.1f} m  " + "".join(LETTER[int(s)] for s in d["state"][i]))
                if canvas is None:
                    continue
                for j in range(d["state"].shape[1]):
                    state = int(d["state"][i, j])
                    if state in COLOR and np.isfinite(d["u"][i, j]) and np.isfinite(d["v"][i, j]):
                        cv2.circle(canvas, (int(d["u"][i, j]), int(d["v"][i, j])), 2, COLOR[state], -1)
            if canvas is not None:
                x1, y1, x2, y2 = (int(v) for v in call["box"])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if canvas is not None:
            cv2.putText(canvas, f"{frame} {adv.state}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1., (0, 255, 255), 2)
            cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out/f"{meta['video']}_{frame}.jpg"))
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()


if __name__ == "__main__":
    main()
