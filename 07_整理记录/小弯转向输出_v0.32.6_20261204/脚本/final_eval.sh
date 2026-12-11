#!/usr/bin/env bash
# Vehicle steering before/after on the four recordings (CPU only, a few minutes). Run in this folder:
#   bash final_eval.sh [out_dir]
# tree/base/01_软件/rural_av_sim : the source before the change (extract ../v0.32.5_修改前.zip into tree/base)
# the project itself             : the changed source
# Needs the per-frame cache D:\codex_paper\output\clear-road-20261119\cache_base and the advice replay
# ...\final\fsm_cand.pkl of 2026-11-19 (see docs/clear_road_advice_v0280.md, "复现" step 1).
set -e
OUT=${1:-../复现输出/final}
mkdir -p "$OUT"
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
PY="E:/Python/python.exe -X utf8"
BASE=tree/base/01_软件/rural_av_sim
OLD=../../转向输出提速_v0.32.5_20261204/脚本
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/progress.log"; }
log start
$PY replay_full.py --out "$OUT/full.pkl" > "$OUT/replay_full.txt" 2>&1;                                   log replay_full
$PY simulate_v0326.py "$OUT/full.pkl" --out "$OUT/before.pkl" --app $BASE > "$OUT/sim_before.txt" 2>&1;    log sim_before
$PY simulate_v0326.py "$OUT/full.pkl" --out "$OUT/after.pkl" > "$OUT/sim_after.txt" 2>&1;                  log sim_after
$PY simulate_v0326.py "$OUT/full.pkl" --out "$OUT/filtered_only.pkl" --set steering.center_band_units=null \
    > "$OUT/sim_filtered_only.txt" 2>&1;                                                                     log sim_filtered_only
$PY simulate_v0326.py "$OUT/full.pkl" --out "$OUT/band_only.pkl" --set steering.angle=shown \
    > "$OUT/sim_band_only.txt" 2>&1;                                                                         log sim_band_only
$PY simulate_v0326.py "$OUT/full.pkl" --out "$OUT/after_off.pkl" --set steering.angle=shown steering.center_band_units=null \
    > "$OUT/sim_after_off.txt" 2>&1;                                                                         log sim_after_off
$PY $OLD/compare_output.py --same "$OUT/before.pkl" "$OUT/after_off.pkl" > "$OUT/same_off.txt" 2>&1;       log same_off
$PY final_compare.py "$OUT/full.pkl" before="$OUT/before.pkl" after="$OUT/after.pkl" \
    filtered_only="$OUT/filtered_only.pkl" band_only="$OUT/band_only.pkl" --per-video > "$OUT/compare.txt" 2>&1; log compare
$PY turn_onset.py "$OUT/full.pkl" before="$OUT/before.pkl" after="$OUT/after.pkl" \
    --events "$OUT/onsets.csv" > "$OUT/onsets.txt" 2>&1;                                                     log onsets
$PY explore_lag.py "$OUT/full.pkl" "$OUT/after.pkl" > "$OUT/stages_after.txt" 2>&1;                          log stages
$PY $OLD/brake_check.py "$OUT/before.pkl" "$OUT/after.pkl" > "$OUT/brake_check.txt" 2>&1;                  log brake_check
$PY start_check.py "$OUT/before.pkl" "$OUT/after.pkl" > "$OUT/start_check.txt" 2>&1;                       log start_check
# compare_output.py of v0.32.5 ("how fast the command follows the suggestion") is not run: it needs the same
# suggestion series in both runs, and v0.32.6 changes which angle the vehicle follows.
log DONE
