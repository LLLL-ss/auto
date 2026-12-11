#!/usr/bin/env bash
# v0.32.5 原有的车辆测试（tests/test_vehicle_*.py）原样放在本版代码上跑。在本目录执行：bash old_tests.sh
# tree/v0326_oldtests = tree/base（../v0.32.5_修改前.zip 解压）+ 本项目的 ruralav/ 与 configs/default.yaml（本版代码），
# 测试仍是 v0.32.5 的。日志：../测试日志/原有车辆测试_在v0.32.6代码上.log
set -e
P="D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim"
T=tree/v0326_oldtests/01_软件/rural_av_sim
LOG="$(cd .. && pwd)/测试日志/原有车辆测试_在v0.32.6代码上.log"
rm -rf tree/v0326_oldtests
cp -r tree/base tree/v0326_oldtests
cp -r "$P/ruralav/." "$T/ruralav/"
cp "$P/configs/default.yaml" "$T/configs/default.yaml"
find tree/v0326_oldtests -name __pycache__ -type d -prune -exec rm -rf {} +
diff -rq --exclude=__pycache__ "$P/ruralav" "$T/ruralav"                      # the code is this version's
diff -q "$P/configs/default.yaml" "$T/configs/default.yaml"
diff -rq --exclude=__pycache__ tree/base/01_软件/rural_av_sim/tests "$T/tests"  # the tests are v0.32.5's
cd "$T"
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
E:/Python/python.exe -X utf8 -m pytest -q -p no:cacheprovider tests/test_vehicle_*.py > "$LOG" 2>&1 || true
tail -6 "$LOG"
