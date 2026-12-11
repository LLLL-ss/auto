"""Every rock / debris / object that the passing assessment judged, per track: when, how long, which verdicts.

  python hazard_tracks.py --cache cache_base_slim [--video 29729_2] [--result fsm_cand10.pkl]
One line per track: first and last assessed frame, number of assessed frames, the verdicts in order with
the number of frames each lasted, time from the first assessed frame to the first `blocked`, whether the
object was in the corridor, distance range, detector score range and the advice states given meanwhile.
"""
import argparse
import math
import pickle
import sys
from pathlib import Path

import fsm_replay as replay

HAZARDS = ("rock", "debris", "object")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache_base_slim")
    ap.add_argument("--result", default="fsm_cand10.pkl")
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(replay.APP))
    results = pickle.loads(Path(args.result).read_bytes())
    for video, (rows, _) in replay.load(Path(args.cache), args.video).items():
        advice = dict(zip(results[video]["frames"], results[video]["result"]))
        tracks = {}
        for row in rows:
            for ob in row["fsm"].get("obs") or []:
                if ob.cls not in HAZARDS or not getattr(ob, "clear_kind", ""):
                    continue
                tracks.setdefault(ob.track_id, []).append((row["frame"], row["t"], ob))
        print(f"== {video}: {len(rows)} frames, {len(tracks)} assessed hazard tracks")
        for track, seen in sorted(tracks.items(), key=lambda item: item[1][0][0]):
            verdicts = []
            for _, _, ob in seen:
                if verdicts and verdicts[-1][0] == ob.clear_kind:
                    verdicts[-1][1] += 1
                else:
                    verdicts.append([ob.clear_kind, 1])
            blocked = next((t for _, t, ob in seen if ob.clear_kind == "blocked"), None)
            wait = f"{blocked-seen[0][1]:.2f} s" if blocked is not None else "-"
            inside = sum(ob.in_corridor for _, _, ob in seen)
            distances = [ob.distance_forward_m for _, _, ob in seen if math.isfinite(ob.distance_forward_m)]
            scores = [ob.score for _, _, ob in seen]
            states = []
            for frame, _, _ in seen:
                state = advice.get(frame, ("-", ""))[0]
                if not states or states[-1] != state:
                    states.append(state)
            print(f"   #{track} {seen[0][2].cls:6s} {seen[0][0]:6d}-{seen[-1][0]:6d} assessed {len(seen):3d} fr "
                  f"span {seen[-1][1]-seen[0][1]:4.2f} s  in corridor {inside:3d}  "
                  f"d {min(distances):4.1f}-{max(distances):4.1f} m  score {min(scores):.2f}-{max(scores):.2f}  "
                  f"w {seen[-1][2].size_width_m:.1f} h {seen[-1][2].size_height_m:.2f}  "
                  f"{' '.join(f'{kind}x{n}' for kind, n in verdicts)}  first blocked after {wait}  advice {'>'.join(states)}")


if __name__ == "__main__":
    main()
