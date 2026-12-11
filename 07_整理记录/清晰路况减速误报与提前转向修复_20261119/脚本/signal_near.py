"""Where the signal advice treats the junction as reached only because no distance is known.

For each frame with a confirmed red or yellow state while the vehicle moves, the branch of
AdvisoryFSM._signal that decides `near` is reproduced from the cached inputs:
  stop  - a located stop position gives the distance
  light - the distance estimated from the lamp size
  none  - neither is known (the code takes near = True)
Consecutive frames with the same branch and the same advice state are printed as one stretch.
"""
import argparse
import math
import pickle
import sys
from pathlib import Path

import fsm_replay as replay


def km(by_frame, frame):
    speed = by_frame[frame]["fsm"].get("speed", math.nan)
    return speed*3.6 if math.isfinite(speed) else math.nan


def show(stretch, by_frame):
    (color, motion, branch, state, held), first, last = stretch
    if motion != "moving" or branch != "none":
        return
    print(f"   {first:6d}-{last:6d} ({last-first+1:3d} fr) {color:6s} no distance, held={held!s:5s} advice={state:6s} "
          f"speed {km(by_frame, first):4.0f} -> {km(by_frame, last):4.0f} km/h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache_base_slim")
    ap.add_argument("--result", default="fsm_cand.pkl")
    ap.add_argument("--video", default="")
    ap.add_argument("--detail", default="", help="video:first:last - print every frame of this range")
    args = ap.parse_args()
    sys.path.insert(0, str(replay.APP))
    results = pickle.loads(Path(args.result).read_bytes())
    detail = args.detail.split(":") if args.detail else None
    for video, (rows, _) in replay.load(Path(args.cache), args.video).items():
        entry = results[video]
        by_frame = {row["frame"]: row for row in rows}
        print(f"== {video}: {len(entry['frames'])} frames")
        stretch = None
        counts = {}
        for frame, (state, reason) in zip(entry["frames"], entry["result"]):
            row = by_frame.get(frame)
            fsm = row["fsm"] if row else None
            signal = fsm.get("signal") if fsm else None
            key = None
            if signal is not None and getattr(signal, "enabled", False) and signal.state in ("red", "yellow"):
                speed = fsm.get("speed", math.nan)
                moving = math.isfinite(speed) and speed > .8
                stop = signal.stop
                distance = stop.distance_m if stop is not None and stop.kind != "none" else math.nan
                light = signal.light_distance_m
                branch = "stop" if math.isfinite(distance) else "light" if math.isfinite(light) else "none"
                held = signal.observation_age_s > 0
                count_key = (signal.state, "moving" if moving else "still", branch, state)
                counts[count_key] = counts.get(count_key, 0)+1
                if detail and detail[0] == video and int(detail[1]) <= frame <= int(detail[2]):
                    print(f"   {frame:6d} {signal.state:6s} raw={signal.raw_state:7s} age={signal.observation_age_s:4.1f} "
                          f"v={speed*3.6 if math.isfinite(speed) else math.nan:5.1f} stop={getattr(stop, 'kind', '-'):12s} "
                          f"d={distance:6.1f} light={light:6.1f} lamps={len(signal.lamps)} -> {state} {reason[:44]}")
                key = count_key+(held,)
            if stretch is not None and (key != stretch[0] or frame != stretch[2]+1):
                show(stretch, by_frame)
                stretch = None
            if key is not None:
                stretch = (key, frame, frame) if stretch is None else (key, stretch[1], frame)
        if stretch is not None:
            show(stretch, by_frame)
        print("   totals (state, motion, distance from, advice):")
        for key in sorted(counts):
            print(f"     {key}: {counts[key]}")


if __name__ == "__main__":
    main()
