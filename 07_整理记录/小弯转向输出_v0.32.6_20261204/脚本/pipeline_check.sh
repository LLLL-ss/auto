#!/usr/bin/env bash
# 真实识别流程里的短段核对（需要显卡；每次运行约 2 分钟，识别慢于实时）。在本目录执行：
#   bash pipeline_check.sh [out_dir]
# 修改后用本项目的源码，修改前用 tree/base/01_软件/rural_av_sim（把 ../v0.32.5_修改前.zip 解压到 tree/base）。
# 都在云E29415_2 第 220–268 秒（两处轻弯）运行 vehicle run，演练模式，不向网络发送。对比要用 final_eval.sh 生成的
# ../复现输出/final/full.pkl 与 onsets.csv。退出码 0 = 两次运行的核对都通过。
set -e
OUT=${1:-../复现输出/pipeline_check}
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
PY="E:/Python/python.exe -X utf8"
rm -rf "$OUT/after" "$OUT/before"
mkdir -p "$OUT/after" "$OUT/before"
status=0
$PY pipeline_check.py --out "$OUT/after" > "$OUT/after/run.txt" 2>&1 </dev/null || status=1
echo "after: $(tail -1 "$OUT/after/check.txt")"
$PY pipeline_check.py --app tree/base/01_软件/rural_av_sim --out "$OUT/before" > "$OUT/before/run.txt" 2>&1 </dev/null \
    || status=$((status + 2))
echo "before: $(tail -1 "$OUT/before/check.txt")"
$PY pipeline_compare.py ../复现输出/final/full.pkl ../复现输出/final/onsets.csv --video 29415_2 \
    after="$OUT/after" before="$OUT/before" > "$OUT/compare.txt" 2>&1
echo "compare: $OUT/compare.txt"
exit $status
