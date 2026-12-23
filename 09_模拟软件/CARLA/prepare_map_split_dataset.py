"""Create the strict CARLA map-split dataset contract.

This module only prepares directories and metadata.  It never creates labels and
it never copies a test-map sample into the training split.  RGB captures remain
in their immutable CARLA capture directories and manifests refer to them by
absolute path until a human review supplies masks/boxes and driving labels.
"""
from __future__ import annotations

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
DATASET = PROJECT / "datasets" / "carla_map_split_v1"
TRAIN_MAPS = [
    "Town01", "Town01_Opt", "Town02", "Town02_Opt",
    "Town03", "Town03_Opt", "Town04", "Town04_Opt",
]
TEST_MAPS = [
    "Town05", "Town05_Opt", "Town06", "Town06_Opt",
    "Town07", "Town07_Opt", "Town10HD", "Town10HD_Opt",
]


def create(root: Path = DATASET) -> Path:
    for split in ("train", "test"):
        for leaf in ("images", "masks", "labels", "failures"):
            (root / split / leaf).mkdir(parents=True, exist_ok=True)
        (root / split / "manifest.csv").touch(exist_ok=True)
    (root / "failures" / "train").mkdir(parents=True, exist_ok=True)
    (root / "failures" / "test").mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "train_maps.txt").write_text("\n".join(TRAIN_MAPS) + "\n", encoding="utf-8")
    (root / "test_maps.txt").write_text("\n".join(TEST_MAPS) + "\n", encoding="utf-8")
    policy = {
        "dataset_version": "carla_map_split_v1",
        "train_maps": TRAIN_MAPS,
        "test_maps": TEST_MAPS,
        "test_isolation": {
            "test_images_may_not_be_used_for_training": True,
            "test_labels_may_not_be_used_for_threshold_selection": True,
            "test_failures_may_not_be_used_for_tuning": True,
            "test_results_are_append_only": True,
        },
        "label_policy": {
            "rgb_only_until_human_review": True,
            "carla_semantic_truth_is_not_visual_training_truth": True,
            "model_predictions_are_not_ground_truth": True,
            "allowed_label_status": ["pending_manual_review", "verified", "rejected"],
        },
        "capture_policy": {
            "primary_mode": "live-vision",
            "diagnostic_modes_are_separate": ["route", "local-lane"],
            "required_metadata": [
                "map", "partition", "seed", "vehicles", "walkers", "traffic_profile",
                "capture_path", "frame", "telemetry_frame", "failure_type",
            ],
        },
    }
    (root / "dataset_policy.json").write_text(
        json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (root / "README.md").write_text(
        """# CARLA map-split candidate dataset

The first eight maps are the training candidate pool. The last eight maps
are a sealed evaluation pool. Raw RGB and telemetry stay in their CARLA
capture directories. `train/manifest.csv` and `test/manifest.csv` are
references until a human verifies the labels. Empty `masks/` and
`labels/` directories are intentional. Do not train from `pending_manual_review`
or from model-generated labels.

The organized training queue is described in `TRAINING_DATA_STATUS.md` and
`train/README.md`. `train/manifest_candidate_pending.csv` contains only
completed, non-failure candidate frames. `train/manifest_failure_review.csv`
keeps failure samples separate until review.

`runs/` contains one immutable JSON record per capture, including the
command, source path, traffic seed/density and health summary.
""",
        encoding="utf-8",
    )
    return root


if __name__ == "__main__":
    print(create())
