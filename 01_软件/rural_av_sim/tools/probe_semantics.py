"""Measure segmentation evidence inside the problem boxes.

Reads the person and fixture channels the review already uses, plus the raw
class probabilities, so a relabel rule can be checked against real frames.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ruralav.config import load_config
from ruralav.perception.segmentation import build_segmenter
from ruralav.video import VideoSource


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--frame", type=int, required=True)
    p.add_argument("--boxes", type=float, nargs="+", required=True)
    a = p.parse_args()
    cfg = load_config(None)
    src = VideoSource(a.video)
    seg = build_segmenter(cfg, "cuda", src.width, src.height)
    src.seek(a.frame)
    idx, frame = src.read()
    seg.predict(frame)
    context = seg.person_context()
    h, w = frame.shape[:2]
    boxes = np.array(a.boxes, float).reshape(-1, 4)
    for box in boxes:
        x1, y1, x2, y2 = box
        _, hh, ww = context.shape
        xs = np.linspace(x1, x2, 12) * ww / w
        ys = np.linspace(y1, y2, 24) * hh / h
        xx, yy = np.meshgrid(xs.astype(int), ys.astype(int))
        xx, yy = np.clip(xx, 0, ww - 1), np.clip(yy, 0, hh - 1)
        human, fixture = context[0, yy, xx], context[1, yy, xx]
        print(idx, [round(v) for v in box],
              "human", round(float(human.mean()), 3),
              "fixture", round(float(fixture.mean()), 3),
              "fixture_frac", round(float(((fixture > human) & (fixture >= .25)).mean()), 3))
        probs = getattr(seg, "_scene_probabilities", None)
        if probs is not None:
            pr = probs.float().cpu().numpy()
            _, ph, pw = pr.shape
            px = np.clip((np.linspace(x1, x2, 12) * pw / w).astype(int), 0, pw - 1)
            py = np.clip((np.linspace(y1, y2, 24) * ph / h).astype(int), 0, ph - 1)
            gx, gy = np.meshgrid(px, py)
            mean = pr[:, gy, gx].reshape(pr.shape[0], -1).mean(1)
            labels = seg.model.config.id2label
            top = np.argsort(-mean)[:5]
            print("   top", [(labels[int(i)], round(float(mean[i]), 3)) for i in top])
    src.close()


if __name__ == "__main__":
    main()
