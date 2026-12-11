"""Which outputs of the app are the false alarms against Virtual KITTI 2? (diagnosis for eval_vkitti.py)

  python diag_vkitti_fp.py --csv DIR [--cache D:/codex_paper/output/vkitti-cache-20261211]

DIR: the replay CSVs eval_vkitti.py wrote (--csv). For every output of a vehicle class that matches no ground-truth
box (evaluated or ignored, IoU >= 0.5): its detection source, best IoU with any ground-truth box, whether a matched
output of the same frame overlaps it (a duplicate), box height and score. Also the same for the hits, for scale.
"""
import argparse
import csv
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "01_软件" / "rural_av_sim"))
import eval_vkitti as ev  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--csv", type=Path, required=True)
    a.add_argument("--cache", type=Path, default=Path(r"D:/codex_paper/output/vkitti-cache-20261211"))
    args = a.parse_args()
    fp_src, hit_src, fp_iou, dup, fp_h, fp_score, fp_age = Counter(), Counter(), [], 0, [], [], Counter()
    track_len = defaultdict(int)
    total_fp = 0
    for path in sorted(args.csv.glob("vkitti2_*.csv")):
        meta = pickle.load((args.cache / path.stem / "meta.pkl").open("rb"))
        gt = ev.load_gt(meta["vkitti"]["scene"], meta["vkitti"]["variant"])
        rows = [r for r in csv.DictReader(path.open(encoding="utf-8-sig")) if r["cls"] in ev.VEHICLE]
        by_frame = defaultdict(list)
        for r in rows:
            by_frame[int(r["frame"])].append(r)
        for frame, outs in sorted(by_frame.items()):
            gts = gt.get(frame, [])
            gb = np.array([g["box"] for g in gts]).reshape(-1, 4)
            preds = [(np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]), float(r["score"]), r) for r in outs]
            m, _, _ = ev.match(gts, preds)
            hit = {k for _, k in m}
            for k, (box, score, r) in enumerate(preds):
                key = (path.stem, r["track"])
                track_len[key] += 1
                best = float(ev.iou(box, gb).max()) if len(gb) else 0.
                if k in hit:
                    hit_src[r["detection"]] += 1
                    continue
                if best >= .5:
                    continue                         # matched an ignored truth box
                total_fp += 1
                fp_src[r["detection"]] += 1
                fp_iou.append(best)
                fp_h.append(box[3] - box[1])
                fp_score.append(score)
                others = np.array([preds[j][0] for j in hit]).reshape(-1, 4)
                if len(others) and ev.iou(box, others).max() >= .3:
                    dup += 1
                fp_age["first 3 frames of its track" if track_len[key] <= 3 else "later"] += 1
    fp_iou, fp_h, fp_score = map(np.array, (fp_iou, fp_h, fp_score))
    print(f"false alarms: {total_fp}")
    print("  by detection source:", dict(fp_src.most_common()))
    print("  hits by detection source:", dict(hit_src.most_common()))
    print(f"  best IoU with a truth box: <0.1 {np.mean(fp_iou < .1):.0%}, 0.1-0.3 {np.mean((fp_iou >= .1) & (fp_iou < .3)):.0%}, "
          f"0.3-0.5 {np.mean(fp_iou >= .3):.0%}")
    print(f"  overlapping a hit of the same frame (IoU >= 0.3, a duplicate): {dup}")
    print(f"  box height px: median {np.median(fp_h):.0f}, 10% {np.quantile(fp_h, .1):.0f}, 90% {np.quantile(fp_h, .9):.0f}")
    print(f"  score: median {np.median(fp_score):.2f}, share below 0.45 {np.mean(fp_score < .45):.0%}")
    print("  track age:", dict(fp_age))


if __name__ == "__main__":
    main()
