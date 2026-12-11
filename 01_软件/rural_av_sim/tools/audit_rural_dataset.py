"""Audit reviewed rural masks and prevent image/video/route leakage before training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def audit_dataset(root: Path):
    root = root.resolve()
    manifest = root / "annotation_manifest.csv"
    if not manifest.is_file():
        raise ValueError("缺少 annotation_manifest.csv；须记录 split、group_id、route_group、source_video、annotation_status")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image", "mask", "split", "group_id", "route_group", "source_video", "annotation_status"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("标注清单缺少必要字段或没有数据")
    assignments, hashes, seen_images, listed = {}, {}, set(), set()
    counts, pixel_counts = {}, {"background": 0, "road": 0, "ignore": 0}
    for row in rows:
        split = row["split"]
        if split not in {"train", "val", "test"} or row["annotation_status"] != "reviewed":
            raise ValueError("所有条目须有 train/val/test 划分和 reviewed 标注状态；候选帧不能直接训练")
        for key in ("group_id", "route_group", "source_video"):
            value = row[key].strip()
            if not value or value.lower() in {"pending", "pending_review", "unknown"}:
                raise ValueError(f"{key} 尚未核实")
            old = assignments.setdefault((key, value), split)
            if old != split:
                raise ValueError(f"数据泄漏：{key}={value} 同时出现在 {old} 和 {split}")
        image, mask = (root / row[k] for k in ("image", "mask"))
        for path, kind in [(image, "images"), (mask, "masks")]:
            if not path.resolve().is_relative_to(root / split / kind) or not path.is_file():
                raise ValueError(f"清单路径须位于 {split}/{kind}/ 且文件存在：{path}")
        if image.resolve() in seen_images:
            raise ValueError(f"图像清单重复：{image}")
        seen_images.add(image.resolve())
        if image.stem != mask.stem:
            raise ValueError("图像与掩膜须同名")
        with Image.open(image) as rgb, Image.open(mask) as label:
            labels = np.asarray(label)
            if label.mode not in {"L", "P"} or labels.ndim != 2 or label.size != rgb.size:
                raise ValueError(f"掩膜须为同尺寸 L/P 单通道标签图：{mask}")
            values = set(np.unique(labels).tolist())
            if not values.issubset({0, 1, 255}) or np.all(labels == 255):
                raise ValueError(f"掩膜标签无效或全忽略：{mask}")
            digest = hashlib.sha256(np.asarray(rgb.convert("RGB")).tobytes()).hexdigest()
            if digest in hashes and hashes[digest] != split:
                raise ValueError(f"数据泄漏：不同集合包含完全相同的图像像素：{image}")
            hashes[digest] = split
            for name, value in [("background", 0), ("road", 1), ("ignore", 255)]:
                pixel_counts[name] += int((labels == value).sum())
        counts[split] = counts.get(split, 0) + 1
        listed.add(image.resolve())
    for split in ("train", "val", "test"):
        folder = root / split / "images"
        actual = {p.resolve() for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        if actual - listed:
            raise ValueError(f"{split} 存在未登记图像")
    if not counts.get("train") or not counts.get("val"):
        raise ValueError("必须包含独立的 train 与 val 集")
    return {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "counts": counts,
            "pixel_counts": pixel_counts, "group_route_video_disjoint": True,
            "identical_pixel_leakage": False, "near_duplicate_review": "人工核查相同路段与近重复场景，哈希只能检测完全相同图像"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit_dataset(args.dataset)
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out: args.out.write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
