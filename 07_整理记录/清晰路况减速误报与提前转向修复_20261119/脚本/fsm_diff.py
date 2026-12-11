"""Frames whose advice state differs between two replays (fsm_replay.py --save), as stretches.

  python fsm_diff.py fsm_cand.pkl fsm_cand10.pkl [--text]
--text: also count frames where only the reason text differs.
"""
import argparse
import pickle
import re
from pathlib import Path


def plain(reason):
    return re.sub(r"（等待解除 \d+/\d+）$", "", reason)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--text", action="store_true")
    args = ap.parse_args()
    a, b = (pickle.loads(path.read_bytes()) for path in (args.before, args.after))
    total = changed = 0
    for video in a:
        if video not in b:
            continue
        fa, fb = a[video], b[video]
        n = min(len(fa["frames"]), len(fb["frames"]))
        assert fa["frames"][:n] == fb["frames"][:n]
        total += n
        stretch, rows, text_only = None, [], 0
        for frame, x, y in zip(fa["frames"][:n], fa["result"][:n], fb["result"][:n]):
            key = (x[0], y[0]) if x[0] != y[0] else None
            if key is None and plain(x[1]) != plain(y[1]):
                text_only += 1
            if stretch is not None and (key != stretch[0] or frame != stretch[2]+1):
                rows.append(stretch)
                stretch = None
            if key is not None:
                stretch = (key, frame, frame, x[1], y[1]) if stretch is None else (key, stretch[1], frame, stretch[3], stretch[4])
        if stretch is not None:
            rows.append(stretch)
        frames = sum(last-first+1 for _, first, last, _, _ in rows)
        changed += frames
        print(f"== {video}: {n} frames, state differs in {frames} frames, {len(rows)} stretches"
              + (f"; reason text only differs in {text_only}" if args.text else ""))
        for (old, new), first, last, why_old, why_new in rows:
            print(f"   {first:6d}-{last:6d} ({last-first+1:3d} fr) {old:6s} -> {new:6s} | {why_old[:46]} | {why_new[:60]}")
    print(f"ALL: {changed} of {total} frames differ in state")


if __name__ == "__main__":
    main()
