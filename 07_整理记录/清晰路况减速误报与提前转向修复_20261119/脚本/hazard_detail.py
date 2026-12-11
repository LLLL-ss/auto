"""Advice text and the obstacles behind it for a range of frames.

  python hazard_detail.py --video 29729_2 --first 4716 --last 4729 [--result fsm_cand.pkl] [--cls rock,debris]
"""
import argparse
import dataclasses
import math
import pickle
import sys
from pathlib import Path

import fsm_replay as replay


def brief(value):
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, (tuple, list)) and len(value) <= 6:
        return "("+",".join(brief(v) for v in value)+")"
    if isinstance(value, (tuple, list)):
        return f"<{len(value)} items>"
    text = str(value)
    return text if len(text) <= 60 else text[:57]+"..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache_base_slim")
    ap.add_argument("--result", default="fsm_cand.pkl")
    ap.add_argument("--video", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--cls", default="", help="only obstacles of these classes (comma separated); default: in corridor")
    ap.add_argument("--fields", action="store_true", help="print every field of the first obstacle shown")
    args = ap.parse_args()
    sys.path.insert(0, str(replay.APP))
    results = pickle.loads(Path(args.result).read_bytes())
    wanted = set(filter(None, args.cls.split(",")))
    shown_fields = not args.fields
    for video, (rows, _) in replay.load(Path(args.cache), args.video).items():
        advice = dict(zip(results[video]["frames"], results[video]["result"]))
        for row in rows:
            frame = row["frame"]
            if not args.first <= frame <= args.last:
                continue
            fsm = row["fsm"]
            state, reason = advice.get(frame, ("-", ""))
            speed = fsm.get("speed", math.nan)
            print(f"{frame:6d} v={speed*3.6 if speed is not None and math.isfinite(speed) else math.nan:5.1f} "
                  f"corridor={fsm.get('corridor_available')} {state}: {reason}")
            for ob in fsm.get("obs") or []:
                if wanted and ob.cls not in wanted:
                    continue
                if not wanted and not ob.in_corridor:
                    continue
                if not shown_fields:
                    shown_fields = True
                    for field in dataclasses.fields(ob):
                        print(f"         .{field.name} = {brief(getattr(ob, field.name))}")
                box = ob.box
                print(f"       #{ob.track_id} {ob.cls} score={ob.score:.2f} box=({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f}) "
                      f"zone={ob.zone} in={ob.in_corridor} x={ob.x_m:.1f} y={getattr(ob, 'y_m', math.nan):.1f} "
                      f"dist={getattr(ob, 'distance_m', math.nan):.1f}/{getattr(ob, 'distance_valid', '-')} ttc={ob.ttc_s:.1f}")


if __name__ == "__main__":
    main()
