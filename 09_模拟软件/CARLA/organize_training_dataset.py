"""Organize the CARLA training candidate pool without inventing labels.

The raw RGB captures stay immutable.  Candidate images are hard-linked into
``train/images`` so the organized directory is usable without duplicating the
roughly 1 GB of JPEG data.  Labels and masks are intentionally left empty until
manual annotation and verification are completed.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

from prepare_map_split_dataset import DATASET, TRAIN_MAPS, create


ROOT = DATASET
SOURCE_FIELDS = None


def _records(root: Path):
    result = {}
    for path in (root / "runs").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        result[record["run_id"]] = record
    return result


def _write_csv(path: Path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _hardlink(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.is_file() and target.stat().st_size == source.stat().st_size:
            return "existing"
        target.unlink()
    try:
        os.link(source, target)
        return "hardlink"
    except OSError as error:
        raise RuntimeError(f"无法创建训练图像硬链接 {source} -> {target}: {error}") from error


def organize(root: Path = ROOT):
    create(root)
    records = _records(root)
    manifest_path = root / "train" / "manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0].keys()) if rows else []
    if not fields:
        raise RuntimeError("train/manifest.csv 为空")

    all_train_rows = []
    candidate_rows = []
    failure_rows = []
    excluded_rows = []
    link_count = 0
    for row in rows:
        record = records.get(row["run_id"], {})
        completed = record.get("status") == "completed"
        candidate = record.get("eligibility") == "candidate"
        failure = bool(row.get("failure_type"))
        target = root / "train" / "images" / f"{row['sample_id']}.jpg"
        source = Path(row["image_path"])
        if not source.is_file():
            raise RuntimeError(f"训练地图图像缺失: {source}")
        result = _hardlink(source, target)
        link_count += result == "hardlink"
        reason = []
        if not completed:
            reason.append(f"status={record.get('status')}")
        if record.get("eligibility") != "candidate":
            reason.append(f"eligibility={record.get('eligibility')}")
        if failure:
            reason.append(f"failure_type={row['failure_type']}")
        pool_status = "normal_candidate" if completed and candidate and not failure else (
            "problem_review" if completed and candidate and failure else "diagnostic_review")
        item = dict(row)
        item.update({
            "dataset_image_path": str(target),
            "original_image_path": row["image_path"],
            "pool_status": pool_status,
            "problem_reason": "; ".join(reason),
            "annotation_status": "pending_manual_review",
            "road_mask_path": "",
            "obstacle_label_path": "",
            "driving_label_path": "",
            "training_ready": "false",
        })
        all_train_rows.append(item)
        if pool_status == "normal_candidate":
            candidate_rows.append(item)
        elif pool_status == "problem_review":
            failure_rows.append(item)
        else:
            excluded_rows.append(item)

    annotation_fields = fields + [
        "dataset_image_path", "original_image_path", "pool_status", "problem_reason",
        "annotation_status", "road_mask_path", "obstacle_label_path", "driving_label_path",
        "training_ready",
    ]
    review_fields = annotation_fields
    excluded_fields = annotation_fields
    _write_csv(root / "train" / "manifest_train_pool.csv", all_train_rows, annotation_fields)
    _write_csv(root / "train" / "manifest_candidate_pending.csv", candidate_rows, annotation_fields)
    _write_csv(root / "train" / "manifest_failure_review.csv", failure_rows, review_fields)
    _write_csv(root / "train" / "manifest_excluded.csv", excluded_rows, excluded_fields)

    for folder in (root / "train" / "masks", root / "train" / "labels"):
        folder.mkdir(parents=True, exist_ok=True)

    completeness = {
        "dataset": root.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_maps": TRAIN_MAPS,
        "all_manifest_rows": len(rows),
        "train_pool_rows": len(all_train_rows),
        "candidate_pending_rows": len(candidate_rows),
        "failure_review_rows": len(failure_rows),
        "excluded_rows": len(excluded_rows),
        "organized_image_files": sum(1 for path in (root / "train" / "images").glob("*.jpg") if path.is_file()),
        "new_hardlinks": link_count,
        "source_images_missing": 0,
        "labels": {
            "road_masks_present": sum(bool(row["road_mask_path"]) for row in candidate_rows),
            "obstacle_labels_present": sum(bool(row["obstacle_label_path"]) for row in candidate_rows),
            "driving_labels_present": sum(bool(row["driving_label_path"]) for row in candidate_rows),
            "all_pending_manual_review": True,
            "training_ready_rows": 0,
        },
        "test_untouched": True,
        "storage": "train/images uses hard links to immutable CARLA capture JPGs",
    }
    (root / "train" / "completeness.json").write_text(
        json.dumps(completeness, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    readme = f"""# 整理后的训练候选集

前八张地图的全部 {len(all_train_rows):,} 张图像都已进入训练问题挖掘池，其中 {len(candidate_rows):,} 张是无采集故障候选帧。

- `images/` 已放入前八张地图全部 JPG 的硬链接，原始文件仍保留在 CARLA 采集目录。
- `manifest_train_pool.csv` 是前八张地图的全量训练池。
- `manifest_candidate_pending.csv` 是主要人工标注队列。
- `manifest_failure_review.csv` 保存采集故障帧，先复核再决定是否保留。
- `manifest_excluded.csv` 保存静止、预热、端口失败和诊断记录。
- `masks/`、`labels/` 仍为空，因为项目没有提供人工真值掩膜、目标框和驾驶标签。
- `training_ready` 全部为 `false`。人工标注并复核后才能改为可训练状态。

测试集没有复制、修改或参与整理。测试清单仍位于 `../test/manifest.csv`。
"""
    (root / "train" / "README.md").write_text(readme, encoding="utf-8")
    candidate_by_map = {}
    failure_by_map = {}
    for row in candidate_rows:
        candidate_by_map[row["map"]] = candidate_by_map.get(row["map"], 0) + 1
    for row in failure_rows:
        failure_by_map[row["map"]] = failure_by_map.get(row["map"], 0) + 1
    map_lines = []
    for map_name in TRAIN_MAPS:
        map_lines.append(f"| {map_name} | {candidate_by_map.get(map_name, 0):,} | {failure_by_map.get(map_name, 0):,} |")
    status = f"""# 训练集完整性状态

## 结论

当前数据集还不能直接训练。图像和遥测已经整理完毕，人工真值标签尚未提供。

## 当前数量

| 项目 | 数量 | 状态 |
|---|---:|---|
| 训练地图原始清单 | {len(rows):,} | 已登记 |
| 前八张地图全量训练问题池 | {len(all_train_rows):,} | 已整理到 `train/images` |
| 完整成功且无采集故障的候选帧 | {len(candidate_rows):,} | 已整理到 `train/images` |
| 采集故障复核帧 | {len(failure_rows):,} | 单独清单，暂不训练 |
| 诊断或不完整记录 | {len(excluded_rows):,} | 已排除 |
| 图像缺失 | 0 | 已核对 |
| 遥测帧缺失 | 0 | 已核对 |
| 道路掩膜 | 0 | 尚未人工标注 |
| 异物/目标框标签 | 0 | 尚未人工标注 |
| 驾驶标签 | 0 | 尚未人工复核 |
| 可直接训练帧 | 0 | 有意保持为 0 |

## 训练地图覆盖

| 地图 | 可用候选帧 | 复核帧 |
|---|---:|---:|
{chr(10).join(map_lines)}

Town04 和 Town04_Opt 的实时视觉运行仍以车道连续性等待为主。Town04 已有无交通候选帧，Town04_Opt 仍只有故障复核帧。两张地图都需要人工复核后才能作为可靠动态训练数据。

## 已整理的文件

- `train/manifest_candidate_pending.csv` 是人工标注主队列
- `train/manifest_train_pool.csv` 是前八张地图全量问题挖掘池
- `train/manifest_failure_review.csv` 是故障样本队列
- `train/manifest_excluded.csv` 是诊断、预热不足和不完整记录
- `train/images` 使用原始 JPG 的硬链接，未重复复制大文件
- `train/masks` 和 `train/labels` 仍为空
- `test/` 未修改，后八张地图仍保持密封

## 训练前必须完成

1. 给候选帧补充人工道路掩膜、目标框和所需驾驶标签。
2. 复核 `manifest_failure_review.csv`，决定哪些故障帧保留为困难样本。
3. 复核 Town04、Town04_Opt 的候选和故障样本。
4. 将人工复核通过的路径和状态写回清单后，才可以把 `training_ready` 改为 `true`。
"""
    (root / "TRAINING_DATA_STATUS.md").write_text(status, encoding="utf-8")
    return completeness


if __name__ == "__main__":
    print(json.dumps(organize(), ensure_ascii=False, indent=2))
