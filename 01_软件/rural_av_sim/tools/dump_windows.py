"""Dump per-frame pipeline decisions for the reported problem windows.

Read-only: writes JSON next to the video windows so the failure frames can be
picked from real output rather than guessed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--starts", type=int, nargs="+", required=True)
    p.add_argument("--frames", type=int, default=32)
    a = p.parse_args()
    src = VideoSource(a.video)
    pipe = Pipeline(load_config(None), a.video, src.width, src.height)
    rows = []
    for start in a.starts:
        pipe.reset()
        src.seek(start)
        for _ in range(a.frames):
            idx, frame = src.read()
            if frame is None:
                break
            r = pipe.process(idx, src.time_of(idx), frame)
            rows.append({
                "frame": idx, "t": round(src.time_of(idx), 3),
                "road": r.road.status, "conf": round(float(r.road.confidence), 3),
                "reason": r.road.reason,
                "turn": r.vehicle_turn.angle_deg if r.vehicle_turn.valid else None,
                "turn_note": r.vehicle_turn.note, "turn_status": r.vehicle_turn.status,
                "obstacles": [{"id": o.track_id, "cls": o.cls, "score": round(o.score, 2),
                               "zone": o.zone, "in_corridor": o.in_corridor,
                               "dist": o.distance_m if o.distance_valid else None,
                               "status": o.distance_status} for o in r.obstacles],
                "ms": round(r.timing_ms.get("pipeline", 0.), 1),
            })
    src.close()
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"frames={len(rows)}")


if __name__ == "__main__":
    main()
