"""Check final CSV alignment, independent validity and encoded frame count."""
import csv
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ruralav.config import load_config
from ruralav.export import export_session
from ruralav.video import VideoSource
import cv2

RECORD = PROJECT.parents[1]/"07_整理记录/转向响应与实时性_v0.9.0"


def main():
    video = PROJECT.parents[1]/"02_原始数据/行车录像/云E29729_2.mp4"
    source = VideoSource(video)
    fps = source.fps
    source.close()
    dest, summary = export_session(load_config(), video, RECORD/"导出验证", 4000/fps, 4024/fps, True)
    data = {}
    for name in ["frames.csv", "steering.csv", "steering_reference.csv", "obstacles.csv"]:
        with (dest/name).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert all(None not in r and all(v is not None for v in r.values()) for r in rows), name
        data[name] = rows
    assert summary["frames"] == 24
    for name in ["frames.csv", "steering.csv", "steering_reference.csv"]:
        assert [int(r["frame"]) for r in data[name]] == list(range(4000, 4024))
        assert all(r["front_wheel_reference_valid"] == "0" for r in data[name])
    for row in data["steering.csv"]:
        assert row["front_wheel_reference_deg"] == ""
        assert {"yaw_rate_deg_s", "raw_yaw_rate_deg_s", "yaw_rate_sd_deg_s", "state_reason"} <= row.keys()
    for row in data["steering_reference.csv"]:
        assert (row["path_reference_deg"] != "") == (row["path_reference_valid"] == "1")
    cap = cv2.VideoCapture(str(dest/"annotated.mp4"))
    decoded = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        assert image.shape[:2] == (720, 1280)
        decoded += 1
        if decoded == 24:
            cv2.imencode(".jpg", image)[1].tofile(str(RECORD/"导出画面检查.jpg"))
    cap.release()
    assert decoded == 24
    meta = json.loads((dest/"meta.json").read_text(encoding="utf-8"))
    assert meta["app"] == "ruralav 0.9.0"
    report = {"success": True, "version": "0.9.0", "folder": str(dest), "csv_columns_aligned": True,
              "video_decoded_frames": decoded, "frames": 24, "front_wheel_output_requires_calibration": True,
              "new_yaw_audit_columns_present": True,
              "valid_path_reference_frames": sum(r["path_reference_valid"] == "1" for r in data["steering_reference.csv"])}
    (RECORD/"导出检查.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
