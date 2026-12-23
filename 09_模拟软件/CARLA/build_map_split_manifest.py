"""Build train/test manifests from immutable CARLA run records.

The builder is intentionally conservative.  A run may be registered as a
candidate only when its map is in the declared partition.  It records health
flags and leaves labels pending manual review.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from prepare_map_split_dataset import DATASET, TRAIN_MAPS, TEST_MAPS, create


FIELDS = [
    "sample_id", "run_id", "map", "partition", "seed", "vehicles", "walkers",
    "traffic_profile", "mode", "capture_path", "image_path", "frame",
    "telemetry_frame", "speed_kmh", "brake", "steer", "collision_count",
    "on_road", "failure_type", "label_status", "eligible_for_training",
]


def _float(value, default=""):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _telemetry(capture: Path):
    path = capture / "telemetry.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _nearest(rows, frame):
    if not rows:
        return {}
    return min(rows, key=lambda row: abs(int(float(row.get("frame", 0))) - frame))


def _run_rows(record):
    capture_value = record.get("capture_path", "")
    if not capture_value:
        return []
    capture = Path(capture_value)
    if not capture.is_dir():
        return []
    rows = _telemetry(capture)
    by_frame = {int(float(row["frame"])): row for row in rows if row.get("frame") not in (None, "")}
    images = sorted(capture.glob("*.jpg"), key=lambda path: int(path.stem) if path.stem.isdigit() else path.name)
    partition = record["partition"]
    run_failure = record.get("failure_type", "") or ""
    sample_rows = []
    for image in images:
        try:
            frame = int(image.stem)
        except ValueError:
            continue
        telemetry = by_frame.get(frame) or _nearest(rows, frame)
        telemetry_frame = telemetry.get("frame", "")
        failure = run_failure
        if telemetry.get("collision_count", "0") not in ("", "0", "0.0"):
            failure = "collision"
        elif str(telemetry.get("on_road", "True")).lower() in ("false", "0"):
            failure = "off_road"
        # No sample is training-ready until a human has verified its labels.
        # This keeps the prepared candidate pool separate from the eventual
        # training subset and prevents model predictions from becoming labels.
        eligible = (partition == "train" and record.get("eligibility", "candidate") == "candidate"
                    and record.get("label_status") == "verified")
        sample_rows.append({
            "sample_id": f"{record['run_id']}_{frame:010d}",
            "run_id": record["run_id"],
            "map": record["map"],
            "partition": partition,
            "seed": record.get("seed", ""),
            "vehicles": record.get("vehicles", ""),
            "walkers": record.get("walkers", ""),
            "traffic_profile": record.get("traffic_profile", ""),
            "mode": record.get("mode", "live-vision"),
            "capture_path": str(capture),
            "image_path": str(image),
            "frame": frame,
            "telemetry_frame": telemetry_frame,
            "speed_kmh": _float(telemetry.get("speed_kmh")),
            "brake": _float(telemetry.get("brake")),
            "steer": _float(telemetry.get("steer")),
            "collision_count": telemetry.get("collision_count", ""),
            "on_road": telemetry.get("on_road", ""),
            "failure_type": failure,
            "label_status": record.get("label_status", "pending_manual_review"),
            "eligible_for_training": str(bool(eligible)).lower(),
        })
    return sample_rows


def build(root: Path = DATASET):
    create(root)
    records = []
    for path in sorted((root / "runs").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        expected = "train" if record.get("map") in TRAIN_MAPS else "test" if record.get("map") in TEST_MAPS else None
        if expected is None or record.get("partition") != expected:
            raise ValueError(f"run record map/partition mismatch: {path}")
        records.append(record)
    grouped = {"train": [], "test": []}
    for record in records:
        grouped[record["partition"]].extend(_run_rows(record))
    for split in grouped:
        grouped[split].sort(key=lambda row: (row["map"], row["run_id"], int(row["frame"])))
        path = root / split / "manifest.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(grouped[split])
    summary = {
        "dataset": root.name,
        "runs": len(records),
        "samples": {split: len(rows) for split, rows in grouped.items()},
        "maps": {split: sorted({row["map"] for row in rows}) for split, rows in grouped.items()},
        "pending_manual_review": sum(row["label_status"] == "pending_manual_review" for rows in grouped.values() for row in rows),
        "train_eligible": sum(row["eligible_for_training"] == "true" for row in grouped["train"]),
        "test_train_eligible_rows": sum(row["eligible_for_training"] == "true" for row in grouped["test"]),
    }
    (root / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
