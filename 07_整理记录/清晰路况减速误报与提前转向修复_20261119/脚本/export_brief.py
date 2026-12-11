# -*- coding: utf-8 -*-
"""Brief summary of every export in a folder (frames.csv of main.py process / the GUI export).

    python export_brief.py full_test

Per export: frames, advice states, frames with a steering suggestion, shown directions, frames whose steering
confidence is below 0.50 among those with a suggestion, speed range from the overlay (if the column exists).
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def main():
    root = Path(sys.argv[1])
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and (p / "frames.csv").is_file()):
        with open(folder / "frames.csv", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        valid = [r for r in rows if r.get("vehicle_turn_valid") == "1"]
        low = sum(1 for r in valid if (number(r.get("vehicle_turn_confidence")) or 0.) < .5)
        print(f"{folder.name}: {len(rows)} frames")
        print(f"  advice: {dict(Counter(r['advisory'] for r in rows))}")
        print(f"  steering suggestion in {len(valid)} frames; directions {dict(Counter(r['vehicle_turn_direction'] for r in valid))}; "
              f"confidence below 0.50 in {low}")
        for column in ("osd_speed_kmh", "speed_kmh", "vehicle_speed_kmh"):
            if rows and column in rows[0]:
                speeds = [v for v in (number(r[column]) for r in rows) if v is not None]
                if speeds:
                    print(f"  {column}: {min(speeds):.0f}..{max(speeds):.0f} ({len(speeds)} frames with a value)")
                break


if __name__ == "__main__":
    main()
