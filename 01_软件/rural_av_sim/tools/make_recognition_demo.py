"""Render reproducible before/after clips from the cached comparison inputs."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from compare_recognition import (DEFAULT_OUT, ROOT, CenterlineTracker, RoadExtractor,
                                 VideoSource, old_class, replay)


def draw(img, snapshot, boxes, title, exclude_vehicles=False):
    road, steer, mask = snapshot
    image = cv2.resize(img, (640, 360))
    h, w = mask.shape
    mask = mask.copy()
    if exclude_vehicles:
        for a, b, c, d in boxes:
            x1, x2 = np.clip([int(a * w / img.shape[1]), int(np.ceil(c * w / img.shape[1]))], 0, w)
            y1, y2 = np.clip([int(b * h / img.shape[0]), int(np.ceil(d * h / img.shape[0]))], 0, h)
            mask[y1:y2, x1:x2] = 0
    area = cv2.resize(mask, (640, 360), interpolation=cv2.INTER_NEAREST).astype(bool)
    image[area] = (0.75 * image[area] + 0.25 * np.array([60, 200, 60])).astype(np.uint8)
    scale = [640 / img.shape[1], 360 / img.shape[0]]
    for pts, color in [(road.center_px, (255, 255, 0)), (road.ref_px, (255, 0, 255))]:
        if pts is not None:
            pts = pts[np.isfinite(pts).all(1)] * scale
            pts = np.clip(pts, -10000, 10000).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(image, [pts], False, color, 2, cv2.LINE_AA)
    for a, b, c, d in boxes:
        a, b, c, d = np.array([a, b, c, d]) * np.tile(scale, 2)
        cv2.rectangle(image, (int(a), int(b)), (int(c), int(d)), (30, 80, 255), 1)
    cv2.rectangle(image, (0, 0), (640, 48), (15, 15, 15), -1)
    cv2.putText(image, f"{title} | {road.status} | conf {road.confidence:.2f}", (8, 20), 0, .55, (255, 255, 255), 1)
    cv2.putText(image, f"road heading {steer.road_heading_deg:+.1f} deg", (8, 40), 0, .45, (220, 220, 220), 1)
    return image


def main():
    backup = ROOT / "07_整理记录" / "识别优化" / "20261106_本次修改前"
    old_ex = old_class(backup, "road_extract", "RoadExtractor")
    old_tr = old_class(backup, "centerline", "CenterlineTracker")
    refined = DEFAULT_OUT.parent / "精细模型验证" / "cache"
    target = DEFAULT_OUT.parent / "识别优化_前后对比.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (1280, 360))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write {target}")
    names = ["云E29415_1_hard_8260", "云E29729_1_hard_2500", "云E29729_1_hard_1980",
             "云E29729_2_hard_10000", "云E29729_2_hard_1870"]
    try:
        for name in names:
            with np.load(DEFAULT_OUT / "cache" / f"{name}.npz", allow_pickle=False) as data, \
                    np.load(refined / f"{name}.npz", allow_pickle=False) as secondary:
                _, before = replay(data, old_ex, old_tr, retain=True)
                _, after = replay(data, RoadExtractor, CenterlineTracker, retain=True, secondary=secondary)
                meta, boxes = json.loads(str(data["meta"])), json.loads(str(data["boxes"]))
                src = VideoSource(meta["video"])
                try:
                    src.seek(meta["start"])
                    for k in range(len(before)):
                        idx, img = src.read()
                        if img is None:
                            raise RuntimeError("Unexpected video end")
                        if k % 2:
                            continue
                        a = draw(img, before[k], boxes[k], f"BEFORE / frame {idx}")
                        b = draw(img, after[k], boxes[k], f"AFTER v0.2 / frame {idx}", True)
                        pair = np.hstack([a, b])
                        writer.write(pair)
                        if k == 64:
                            cv2.imencode(".jpg", pair)[1].tofile(str(DEFAULT_OUT.parent / f"对比_{name}.jpg"))
                finally:
                    src.close()
            print(f"Rendered {name}", flush=True)
    finally:
        writer.release()
    print(target, flush=True)


if __name__ == "__main__":
    main()
