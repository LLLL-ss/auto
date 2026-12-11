"""Joint parameter sweep of the display-corridor stage on all cached videos.

Every candidate is scored on all videos; the table lists the worst video per
metric so a setting that helps one video and hurts another is visible.
Usage: python tools/sweep_anchor.py --cache <dir> --out <csv>
"""
import argparse
import csv
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP/"tools"))
GRID = {
    "tau_s": [.1, .2, .3, .45],
    "blend_m": [6., 8., 10.],
    "length_grow_mps": [10., 20., 40.],
    "coast_s": [.3, .6, 1.],
}
BASE = {"tau_s": .2, "blend_m": 8., "length_grow_mps": 20., "coast_s": .6}
KEYS = ["shown", "turn", "gapmax", "tip99", "dL99", "unver", "cover", "cover_p05", "len50"]


def main():
    from replay_anchor import VIDEOS, replay
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="full grid instead of one-at-a-time")
    args = parser.parse_args()
    videos = [v for v in VIDEOS if (args.cache/v/"meta.pkl").exists()]
    if args.full:
        candidates = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    else:
        candidates = [dict(BASE)]+[{**BASE, k: v} for k, values in GRID.items() for v in values if v != BASE[k]]
    jobs = [(str(args.cache), v, c, False, "", str(APP), {}) for c in candidates for v in videos]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(replay, jobs))
    rows = []
    for i, c in enumerate(candidates):
        scores = [s for _, s in results[i*len(videos):(i+1)*len(videos)]]
        row = dict(c)
        for k in KEYS:
            values = [s[k] for s in scores]
            worst = min(values) if k in ("shown", "turn", "cover", "cover_p05", "len50") else max(values)
            row[k+"_worst"] = round(worst, 3)
            row[k+"_mean"] = round(sum(values)/len(values), 3)
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    show = list(GRID)+[k+"_worst" for k in KEYS]+["tip99_mean", "unver_mean", "len50_mean"]
    print(" ".join(f"{k[:11]:>11}" for k in show))
    for row in rows:
        print(" ".join(f"{row[k]:>11}" for k in show))


if __name__ == "__main__":
    main()
