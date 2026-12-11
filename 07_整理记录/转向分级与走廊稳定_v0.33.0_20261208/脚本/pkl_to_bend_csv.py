"""Write replay_full.py pickles as the per-video CSVs that tools/bend_steering_report.py reads.

  python pkl_to_bend_csv.py OUT_DIR FULL_PKL

Columns as tools/replay_anchor.py: steer_deg (shown suggestion where valid), steer_raw (unfiltered target),
kin_deg = ratio * atan(wheelbase * yaw / v) for v > 2 m/s (wheelbase 2.7 m, ratio of the record, default 15).
"""
from __future__ import annotations

import csv
import math
import pickle
import sys
from pathlib import Path

WHEELBASE = 2.7


def rows(records):
    for r in records:
        yaw, v = r.get("yaw"), r.get("speed")
        ratio = r.get("ratio") or 15.
        kin = ""
        if yaw is not None and v is not None and math.isfinite(yaw) and math.isfinite(v) and v > 2.:
            kin = round(ratio * math.degrees(math.atan(WHEELBASE * math.radians(yaw) / v)), 2)
        steer = r["angle_deg"] if r["valid"] and r["angle_deg"] is not None else None
        raw = r.get("raw")
        yield dict(frame=r["frame"], yaw="" if yaw is None else round(yaw, 2), speed="" if v is None else round(v, 2),
                   steer_deg="" if steer is None else round(steer, 2),
                   steer_raw="" if raw is None or not math.isfinite(raw) else round(raw, 2), kin_deg=kin)


def main():
    out, path = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with open(path, "rb") as stream:
        videos = pickle.load(stream)["videos"]
    for name, data in videos.items():
        with open(out / f"云E{name}.csv", "w", newline="", encoding="utf-8-sig") as stream:
            w = csv.DictWriter(stream, fieldnames=["frame", "yaw", "speed", "steer_deg", "steer_raw", "kin_deg"])
            w.writeheader()
            w.writerows(rows(data["records"]))
    print(f"{path.name}: {len(videos)} videos -> {out}")


if __name__ == "__main__":
    main()
