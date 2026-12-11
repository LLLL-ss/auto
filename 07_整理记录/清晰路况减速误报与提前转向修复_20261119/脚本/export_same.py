# -*- coding: utf-8 -*-
"""Compares two exports of the software (the folders written by e2e_export.py) column by column.

    python export_same.py e2e_jump_after e2e_jump_after2

For every CSV of the export it prints the number of rows and, per column, in how many rows the two differ.
Timing columns (t_*_ms and the like) are listed separately: they differ from run to run by nature.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path


def export_folder(path: Path) -> Path:
    folders = [p for p in sorted(path.iterdir()) if p.is_dir() and (p / "frames.csv").is_file()]
    if len(folders) != 1:
        raise SystemExit(f"{path}: expected one export folder, found {len(folders)}")
    return folders[0]


def rows(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def timing(column: str) -> bool:
    return column.startswith("t_") or column.endswith("_ms") or "fps" in column


def main():
    a, b = (export_folder(Path(p)) for p in sys.argv[1:3])
    print(f"A {a}\nB {b}")
    total = 0
    for name in sorted(p.name for p in a.glob("*.csv")):
        if not (b / name).is_file():
            print(f"{name}: missing in B")
            total += 1
            continue
        ra, rb = rows(a / name), rows(b / name)
        columns_a, columns_b = list(ra[0]) if ra else [], list(rb[0]) if rb else []
        if len(ra) != len(rb) or columns_a != columns_b:
            print(f"{name}: rows {len(ra)} / {len(rb)}, columns {len(columns_a)} / {len(columns_b)} -> not comparable")
            total += 1
            continue
        differ = {c: sum(x[c] != y[c] for x, y in zip(ra, rb)) for c in columns_a}
        timed = {c: n for c, n in differ.items() if n and timing(c)}
        other = {c: n for c, n in differ.items() if n and not timing(c)}
        total += len(other)
        print(f"{name}: {len(ra)} rows, {len(columns_a)} columns | timing columns that differ: {len(timed)} | "
              f"other columns that differ: {len(other)}")
        for c, n in other.items():
            print(f"    {c}: {n} rows")
    print("RESULT: " + ("the same apart from timing columns" if total == 0 else f"{total} differences"))


if __name__ == "__main__":
    main()
