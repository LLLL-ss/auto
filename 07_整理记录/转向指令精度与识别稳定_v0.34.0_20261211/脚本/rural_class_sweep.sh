#!/usr/bin/env bash
# Four recordings, class hold off / 2 / 3 / 4 / 6 frames, replayed on the 2026-12-11 obstacle caches; then the summary.
# Git Bash, from this folder:  bash rural_class_sweep.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=E:/Python/python.exe
CACHE=D:/codex_paper/output/obstacle-cache-20261211
OUT="$HERE/../复现输出/B"
for n in 0 2 3 4 6; do
  "$PY" -I -X utf8 -W ignore "$HERE/replay_class_range.py" --cache $CACHE --cls hold_frames=$n --csv "$OUT/rural_hold${n}_csv" \
      --tag hold$n > "$OUT/rural_hold${n}.txt" 2>&1 || echo "FAILED hold$n"
done
"$PY" -I -X utf8 -W ignore "$HERE/rural_class_summary.py" "$OUT" 0 2 3 4 6 > "$OUT/rural_class_summary.txt" 2>&1
echo done
