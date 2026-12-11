"""Per-frame class of the matched outputs against the Virtual KITTI 2 labels (Car, Van, Truck).

  python class_accuracy_vkitti.py NAME=CSV_DIR [NAME=CSV_DIR ...]

CSV_DIR: per-frame outputs (replay_class_range.py or eval_vkitti.py --csv). Matching as eval_vkitti.py.
Correct: Car -> car; Truck -> truck or bus. Van has no COCO class (car and truck both plausible): its split is listed
but it is not scored. Also per ground-truth track: the share of tracks whose output class changes at least once,
and the first-frame class (the hold keeps it until the evidence for a change is repeated).
"""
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

CACHE = Path(r"D:/codex_paper/output/vkitti-cache-20261211")
OK = {"Car": {"car"}, "Truck": {"truck", "bus"}}


def run(folder):
    conf, tracks = Counter(), defaultdict(list)
    for path in sorted(Path(folder).glob("vkitti2_*.csv")):
        meta = pickle.load((CACHE / path.stem / "meta.pkl").open("rb"))
        gt = ev.load_gt(meta["vkitti"]["scene"], meta["vkitti"]["variant"])
        rows = [r for r in csv.DictReader(path.open(encoding="utf-8-sig")) if r["cls"] in ev.VEHICLE]
        byf = defaultdict(list)
        for r in rows:
            byf[int(r["frame"])].append(r)
        for fr in sorted(byf):
            gts = gt.get(fr, [])
            preds = [(np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]), float(r["score"]), r) for r in byf[fr]]
            m, _, _ = ev.match(gts, preds)
            for j, k in m:
                label, cls = gts[j]["label"], preds[k][2]["cls"]
                conf[(label, cls)] += 1
                tracks[(path.stem, gts[j]["track"])].append((label, cls))
    return conf, tracks


def main():
    print("| 方案 | Car 判为 car | Truck 判为 truck/bus | 两类合计正确 | Van：car / truck / bus | 类别变过的真值轨迹 |")
    print("|---|---:|---:|---:|---|---:|")
    for item in sys.argv[1:]:
        name, folder = item.split("=", 1)
        conf, tracks = run(folder)
        cells = []
        good = total = 0
        for label in ("Car", "Truck"):
            n = sum(v for (l, _), v in conf.items() if l == label)
            k = sum(v for (l, c), v in conf.items() if l == label and c in OK[label])
            good, total = good + k, total + n
            cells.append(f"{100. * k / max(n, 1):.2f}%（{k}/{n}）")
        van = " / ".join(str(conf[("Van", c)]) for c in ("car", "truck", "bus"))
        changed = sum(1 for seq in tracks.values() if len({c for _, c in seq}) > 1)
        print(f"| {name} | {cells[0]} | {cells[1]} | {100. * good / max(total, 1):.2f}% | {van} | "
              f"{changed} / {len(tracks)} |")


if __name__ == "__main__":
    main()
