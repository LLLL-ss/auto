"""Validate CARLA training inputs before reading any RGB frame or using Magpie."""
from pathlib import Path
import csv
import hashlib
import json
import os
import re

ROOT = Path(__file__).resolve().parents[2] / "datasets" / "carla_map_split_v1"
TRAIN_MAPS = {f"Town0{i}{suffix}" for i in (1, 2, 3, 4) for suffix in ("", "_Opt")}
OUT = "aws_quick_advanced_annotations_v3_16"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pool(root=ROOT):
    train = root / "train"
    rows = read_csv(train / "manifest_train_pool.csv")
    original = read_csv(train / "manifest.csv")
    if not rows or len(rows) != len(original) or train.resolve() != train or (train/"images").resolve() != train/"images":
        raise ValueError("Training directory or row count mismatch")
    captures, seen = {}, set()
    for row, ref in zip(rows, original):
        run, sid, town = row["run_id"], row["sample_id"], row["map"]
        if (any(row.get(k) != v for k, v in ref.items()) or sid in seen or
                not re.fullmatch(r"[\w-]+", run) or town not in TRAIN_MAPS or row["partition"] != "train"
                or row["mode"] != "live-vision" or sid != f"{run}_{int(row['frame']):010d}"
                or not run.removeprefix('diagnostic-').startswith(town.lower()+"-")):
            raise ValueError(f"Bad training record {sid}")
        if run not in captures:
            captures[run] = json.loads((root / "runs" / (run + ".json")).read_text(encoding="utf-8"))
        rec = captures[run]
        if any(row[k] != rec[k] for k in ("map", "partition", "run_id", "capture_path")):
            raise ValueError(f"Capture mismatch {sid}")
        path = Path(row["dataset_image_path"])
        source = Path(row["capture_path"]) / f"{int(row['frame']):010d}.jpg"
        if (path != train/"images"/(sid+".jpg") or source != Path(row["image_path"])
                or source != Path(row["original_image_path"]) or "test" in source.parts
                or not re.fullmatch(r"traffic-\d{8}_\d{6}", source.parent.name)
                or source.parent.parent.name != "rgb"):
            raise ValueError(f"Image path mismatch {sid}")
        seen.add(sid)
    return rows


def rgb_bytes(row):
    path = Path(row["dataset_image_path"])
    if path.is_symlink() or not os.path.samefile(path, row["original_image_path"]):
        raise ValueError("Training image no longer matches original")
    return path.read_bytes()
