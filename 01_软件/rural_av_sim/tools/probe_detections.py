"""Raw detector output on the reported problem frames, below the normal threshold.

Prints every detection the model produces at conf 0.05 so a missed person or an
unseen stone can be separated from a threshold/tracker rejection.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from ruralav.config import load_config, resolve_path
from ruralav.video import VideoSource


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--frames", type=int, nargs="+", required=True)
    p.add_argument("--range", action="store_true", help="treat two --frames values as an inclusive range")
    p.add_argument("--cls", default=None, help="only print this class")
    p.add_argument("--weights")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--step", type=int, default=1)
    a = p.parse_args()
    if a.range:
        a.frames = list(range(a.frames[0], a.frames[1] + 1, a.step))
    cfg = load_config(None)
    model = YOLO(str(resolve_path(a.weights or cfg["obstacles"]["weights"])))
    src = VideoSource(a.video)
    for target in a.frames:
        src.seek(target)
        idx, frame = src.read()
        res = model.predict(frame, conf=0.05, imgsz=a.imgsz or cfg["obstacles"]["imgsz"], device=0,
                            max_det=100, verbose=False)[0]
        rows = []
        if res.boxes is not None:
            for row in res.boxes.data.cpu().numpy():
                name = model.names[int(row[5])]
                if a.cls is None or name == a.cls:
                    rows.append((float(row[4]), name, [round(float(v)) for v in row[:4]]))
        rows.sort(reverse=True)
        print(idx, [(round(s, 2), n, b) for s, n, b in rows[:25]])
    src.close()


if __name__ == "__main__":
    main()
