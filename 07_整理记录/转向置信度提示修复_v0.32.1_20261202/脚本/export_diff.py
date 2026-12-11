"""Which exported columns differ between two runs of the software's export on the same stretch?

  python export_diff.py e2e_before_29415_1 e2e_after_29415_1

Compares every CSV of the two export folders column by column. Timing columns (t_*_ms, fps) are expected to differ
between any two runs and are listed separately.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

TIMING = ("_ms", "fps", "throughput", "latency")


def folder_of(path):
    return next(p for p in sorted(Path(path).iterdir()) if p.is_dir())


def main():
    a, b = folder_of(sys.argv[1]), folder_of(sys.argv[2])
    print(f"{a.name}  vs  {b.name}")
    for file in sorted(p.name for p in a.glob("*.csv")):
        with (a / file).open(encoding="utf-8-sig", newline="") as f:
            rows_a = list(csv.DictReader(f))
        with (b / file).open(encoding="utf-8-sig", newline="") as f:
            rows_b = list(csv.DictReader(f))
        if len(rows_a) != len(rows_b) or (rows_a and rows_a[0].keys() != rows_b[0].keys()):
            print(f"  {file}: {len(rows_a)} / {len(rows_b)} rows, columns equal: {bool(rows_a) and rows_a[0].keys() == rows_b[0].keys()}")
            continue
        differing = {}
        for x, y in zip(rows_a, rows_b):
            for key in x:
                if x[key] != y[key]:
                    differing[key] = differing.get(key, 0) + 1
        timing = {k: v for k, v in differing.items() if any(word in k for word in TIMING)}
        other = {k: v for k, v in differing.items() if k not in timing}
        print(f"  {file}: {len(rows_a)} rows, {len(rows_a[0]) if rows_a else 0} columns; differing columns (rows): "
              f"{other if other else 'none'}" + (f"; timing columns differ: {len(timing)}" if timing else ""))


if __name__ == "__main__":
    main()
