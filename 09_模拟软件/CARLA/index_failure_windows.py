"""Index failure windows with ±20 camera frames for human review."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from bisect import bisect_left

from prepare_map_split_dataset import DATASET, TRAIN_MAPS, TEST_MAPS, create


FIELDS = ["run_id", "map", "partition", "state", "reason", "analysis_frame",
          "center_camera_frame", "camera_start_frame", "camera_end_frame", "frames_before_after",
          "capture_path", "gui_path"]


def _base_reason(value):
    value = str(value or "").strip()
    value = re.sub(r"（等待解除\s*\d+/\d+）$", "", value)
    value = re.sub(r"\s*\(等待解除\s*\d+/\d+\)$", "", value)
    return value


def _events(record):
    path = Path(record.get("gui_path", "")) / "frames.jsonl"
    if not path.is_file():
        return []
    values = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
            if row.get("state") in {"WAIT", "STOP", "LOST", "ESTOP"} and row.get("frame") is not None:
                values.append((int(row["frame"]), float(row.get("wall", 0)), row.get("state", ""),
                               _base_reason(row.get("reason", ""))))
        except (ValueError, TypeError, json.JSONDecodeError):
            continue
    return values


def build(root: Path = DATASET):
    create(root)
    output = []
    for path in sorted((root / "runs").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        events = _events(record)
        if not events:
            continue
        groups = []
        for event in events:
            if groups and event[2:] == groups[-1]["key"] and event[0] - groups[-1]["last"] <= 50:
                groups[-1]["frames"].append(event[0])
                groups[-1]["walls"].append(event[1])
                groups[-1]["last"] = event[0]
            else:
                groups.append({"key": event[2:], "frames": [event[0]], "walls": [event[1]], "last": event[0]})
        capture = Path(record.get("capture_path", ""))
        telemetry = []
        if capture.is_dir() and (capture / "telemetry.csv").is_file():
            with (capture / "telemetry.csv").open(encoding="utf-8-sig", newline="") as stream:
                telemetry = list(csv.DictReader(stream))
        telemetry_times = [float(row["wall_time"]) for row in telemetry if row.get("wall_time")]
        for group in groups:
            center = group["frames"][len(group["frames"]) // 2]
            wall = group["walls"][len(group["walls"]) // 2]
            if telemetry_times:
                index = min(range(len(telemetry_times)), key=lambda i: abs(telemetry_times[i] - wall))
                selected = telemetry[max(0, index - 20):min(len(telemetry), index + 21)]
            else:
                index, selected = 0, []
            camera_frames = [int(float(row["frame"])) for row in selected if row.get("frame") not in (None, "")]
            output.append({
                "run_id": record["run_id"], "map": record["map"], "partition": record["partition"],
                "state": group["key"][0], "reason": group["key"][1], "analysis_frame": center,
                "center_camera_frame": int(float(telemetry[index]["frame"])) if telemetry else "",
                "camera_start_frame": camera_frames[0] if camera_frames else "",
                "camera_end_frame": camera_frames[-1] if camera_frames else "",
                "frames_before_after": f"{min(20, index)}/{min(20, len(telemetry)-index-1)}" if telemetry else "0/0",
                "capture_path": record.get("capture_path", ""), "gui_path": record.get("gui_path", ""),
            })
    output.sort(key=lambda row: (row["partition"], row["map"], row["run_id"], int(row["analysis_frame"])))
    path = root / "failure_windows.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)
    return {"windows": len(output), "train": sum(row["partition"] == "train" for row in output),
            "test": sum(row["partition"] == "test" for row in output)}


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
