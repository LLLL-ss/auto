#!/usr/bin/env bash
# Four-recording replay of a few steering variants (corridor_control), then display_eval on all of them.
# Git Bash:  bash steer_sweep.sh   (CPU only; results in ../复现输出/sweep)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=E:/Python/python.exe
REPLAY="$HERE/../../小弯转向输出_v0.32.6_20261204/脚本/replay_full.py"
OUT="$HERE/../复现输出/sweep"
mkdir -p "$OUT"
run() {
  name=$1; shift
  if [ ! -f "$OUT/$name.pkl" ]; then
    "$PY" -X utf8 -W ignore "$REPLAY" --out "$OUT/$name.pkl" --set "$@" > "$OUT/$name.log" 2>&1 || echo "FAILED $name"
  fi
}
run base tracking_tau_s=0.30
run tau020 tracking_tau_s=0.20
run rate60 turn_rate_limit_deg_s=60 turn_acceleration_limit_deg_s2=240
run med040 target_median_window_s=0.4
run tau020_rate60 tracking_tau_s=0.20 turn_rate_limit_deg_s=60 turn_acceleration_limit_deg_s2=240
run zero7 straight_enter_deg=8 straight_exit_deg=6
# round 2: does the clean median gain stack with the others?
run med030 target_median_window_s=0.3
run med040_rate60 target_median_window_s=0.4 turn_rate_limit_deg_s=60 turn_acceleration_limit_deg_s2=240
run med040_tau020_rate60 target_median_window_s=0.4 tracking_tau_s=0.20 turn_rate_limit_deg_s=60 turn_acceleration_limit_deg_s2=240
run med040_zero7 target_median_window_s=0.4 straight_enter_deg=8 straight_exit_deg=6
# round 3: where does the shorter median stop helping?
run med025 target_median_window_s=0.25
run med020 target_median_window_s=0.2
run med030_rate60 target_median_window_s=0.3 turn_rate_limit_deg_s=60 turn_acceleration_limit_deg_s2=240
# round 4: does a slower first-order filter take back the in-bend wobble a shorter median adds?
run med025_tau035 target_median_window_s=0.25 tracking_tau_s=0.35
run med025_tau040 target_median_window_s=0.25 tracking_tau_s=0.40
run med030_tau040 target_median_window_s=0.3 tracking_tau_s=0.40
args=()
for f in "$OUT"/*.pkl; do n=$(basename "$f" .pkl); args+=("$n=$f"); done
"$PY" -X utf8 -W ignore "$HERE/display_eval.py" "${args[@]}" --per-video > "$OUT/display_sweep.txt" 2>&1
echo done
