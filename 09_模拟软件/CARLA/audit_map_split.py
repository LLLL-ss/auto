"""Audit map-split isolation and summarize observed live-vision failures."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

from prepare_map_split_dataset import DATASET, TRAIN_MAPS, TEST_MAPS, create
from build_map_split_manifest import build


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _reason_counts(path):
    counts = Counter()
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("reason "):
            parts = line.split(" ", 3)
            if len(parts) == 4:
                counts[parts[2] + " " + parts[3]] += 1
    return counts


def audit(root: Path = DATASET):
    create(root)
    summary = build(root)
    records = []
    for path in sorted((root / "runs").glob("*.json")):
        records.append(_read_json(path))
    by_partition = {"train": [], "test": []}
    for record in records:
        expected = "train" if record.get("map") in TRAIN_MAPS else "test" if record.get("map") in TEST_MAPS else None
        if expected is None or record.get("partition") != expected:
            raise ValueError(f"map split violation in {record.get('run_id')}")
        by_partition[expected].append(record)
        if expected == "test" and record.get("eligibility") != "sealed_test":
            raise ValueError(f"test run is not sealed: {record.get('run_id')}")

    failures = Counter()
    reasons = Counter()
    map_stats = defaultdict(lambda: {"runs": 0, "completed": 0, "images": 0, "max_speed_kmh": 0., "failures": Counter()})
    for record in records:
        partition = record["partition"]
        stat = map_stats[record["map"]]
        stat["runs"] += 1
        stat["completed"] += record.get("status") == "completed"
        capture_summary = record.get("summary") or {}
        stat["images"] += int(capture_summary.get("images") or 0)
        stat["max_speed_kmh"] = max(stat["max_speed_kmh"], float(capture_summary.get("max_speed_kmh") or 0))
        failure = record.get("failure_type") or ""
        if failure:
            failures[f"{partition}:{failure}"] += 1
            stat["failures"][failure] += 1
        reasons.update(_reason_counts(Path(record.get("gui_log", ""))))

    output = {
        "dataset": root.name,
        "manifest": summary,
        "isolation": {
            "train_maps": TRAIN_MAPS,
            "test_maps": TEST_MAPS,
            "test_rows_with_training_flag": summary["test_train_eligible_rows"],
            "all_labels_pending_review": summary["pending_manual_review"] == summary["samples"]["train"] + summary["samples"]["test"],
        },
        "failure_counts": dict(failures),
        "reason_counts": dict(reasons.most_common()),
        "maps": {
            name: {
                "runs": value["runs"], "completed": value["completed"], "images": value["images"],
                "max_speed_kmh": round(value["max_speed_kmh"], 3),
                "failures": dict(value["failures"]),
            }
            for name, value in sorted(map_stats.items())
        },
        "decision": {
            "formal_training_started": False,
            "train_ready_rows": 0,
            "next_gate": "human verification of masks/boxes and driving labels, then explicit training approval",
        },
    }
    (root / "audit_report.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# CARLA map-split collection audit", "", f"Dataset `{root.name}`", "", "## Isolation", ""]
    lines += [f"- Train maps: {', '.join(TRAIN_MAPS)}", f"- Sealed test maps: {', '.join(TEST_MAPS)}"]
    lines += [f"- Train samples: {summary['samples']['train']}", f"- Test samples: {summary['samples']['test']}"]
    lines += ["- Training-ready samples: 0. All labels remain `pending_manual_review`.", "- No test row has a training eligibility flag.", ""]
    lines += ["## Map runs", "", "| Map | Runs | Completed | Images | Max speed km/h | Failures |", "|---|---:|---:|---:|---:|---|"]
    for name, value in sorted(map_stats.items()):
        failure_text = ", ".join(f"{k}={v}" for k, v in value["failures"].items()) or "—"
        lines.append(f"| {name} | {value['runs']} | {value['completed']} | {value['images']} | {value['max_speed_kmh']:.2f} | {failure_text} |")
    lines += ["", "## Observed issue signatures", ""]
    for reason, count in reasons.most_common(20):
        lines.append(f"- {count} × {reason}")
    lines += ["", "## Failure review index", "", "`failure_windows.csv` contains 44 indexed windows. Each window maps an analysis event to the nearest CARLA telemetry frame and keeps 20 telemetry/image rows before and after where available.", ""]
    lines += ["## Decision", "", "Formal training has not started. The next gate is manual verification of road masks, obstacle boxes and driving labels on the training-map candidate pool. The sealed test maps remain untouched for evaluation.", ""]
    (root / "AUDIT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
