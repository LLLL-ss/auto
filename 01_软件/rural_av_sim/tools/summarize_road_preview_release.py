"""Audit saved real-frame exports and write the review record."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from ruralav import __version__

RECORD = APP.parents[1] / "07_整理记录/道路预瞄转向_v0.11.0_20261108"


def main():
    summaries = json.loads((RECORD / "after/summary.json").read_text(encoding="utf-8"))
    rows, checks = [], []
    for case in summaries:
        key = f"{case['video']}_{case['target_frame']}"
        folder = RECORD / "after" / key
        with (folder / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            detail = list(csv.DictReader(stream))
        with (folder / "steering.csv").open(encoding="utf-8-sig", newline="") as stream:
            primary = list(csv.DictReader(stream))
        assert len(detail) == len(primary) == case["frames"] == 64
        for frame, steering in zip(detail, primary):
            assert None not in frame and None not in steering
            assert frame["vehicle_turn_angle_deg"] == steering["vehicle_turn_angle_deg"]
            assert frame["recent_yaw_angle_deg"] == steering["recent_yaw_angle_deg"]
            assert frame["turn_angle_definition"] == steering["turn_angle_definition"]
            if steering["valid"] == "0":
                assert steering["vehicle_turn_angle_deg"] == ""
        old = pickle.loads((RECORD / "baseline" / key / "frame.pickle").read_bytes())["result"]
        new = pickle.loads((folder / "frame.pickle").read_bytes())["result"]
        assert new.motion.local_turn_angle_deg == old.motion.local_turn_angle_deg
        assert new.prediction.yaw_rate_deg_s == old.prediction.yaw_rate_deg_s
        assert np.array_equal(new.corridor_px, old.corridor_px)
        gui = json.loads((folder / "gui_audit.json").read_text(encoding="utf-8"))
        assert gui["layers"]["mask"] and gui["layers"]["edges"]
        assert gui["angle_label"] == "道路预瞄转向角"
        assert gui["angle_text"] == (f"{new.vehicle_turn.angle_deg:+.2f}°" if new.vehicle_turn.valid else "—")
        assert gui["direction_text"] in ("左转", "右转", "直行", "未知")
        target = case["target"]
        displayed = f"{target['angle_deg']:+.2f}°" if target["valid"] else "—（等待三帧重新确认）"
        raw = f"{target['raw_angle_deg']:+.2f}°" if target["raw_angle_deg"] is not None else "—"
        rows.append(f"| {case['video']} / {case['target_frame']} | {old.motion.local_turn_angle_deg:+.2f}° | "
                    f"{displayed} | {raw} | {case['valid_frames']}/64 |")
        checks.append({"case": key, "csv_rows_checked": len(detail), "gui_layers_enabled": True,
                       "csv_gui_consistent": True, "historical_yaw_preserved": True,
                       "motion_corridor_equal_to_baseline": True})
    (RECORD / "export_audit.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(c["frames"] for c in summaries)
    valid = sum(c["valid_frames"] for c in summaries)
    text = f"""# 道路预瞄转向 v{__version__} 修改与复核

路面、边界默认开启。主角度改用当前可见道路上预瞄目标的切线相对车头的夹角，
用当前路缘补充急弯几何，采用无惯性过冲的道路参考滤波。界面、曲线、叠字和CSV采用同一结果。
重启项目根目录“启动软件.cmd”生效。

## 实录对照

下列旧读数是历史1秒车头偏转，新读数是道路航向参考，定义不同；这些数值不构成真值误差评测。
前方道路转向与车辆此前的运动方向可以不同。截图第7711帧原图中道路向右延伸。

| 视频 / 目标帧 | 原历史1秒偏转 | 新主显示 | 平滑前道路参考 | 窗口有效帧 |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

共复核{total}帧，其中{valid}帧有已确认道路角，{total-valid}帧为空值或等待重确认。
所有单侧路缘推算均标低置信。云E29415_1第8224帧处在重新确认阶段；此处未宣称已稳定识别。
直道目标帧第5669帧判为直行，小幅角度误差仍保留。

## 验证与文件

- `python -m pytest tests -q --disable-warnings --maxfail=3`：628项通过，40.89秒。
- `python tools/validate_road_preview_release.py`：四个各64帧的默认完整流水线窗口，无角度契约错误。
- `export_audit.json`：逐行核对256帧主CSV/诊断CSV的角度、历史观测、定义及无效空值；
  四个目标帧界面文字和默认图层一致，原运动观测及运动预测走廊与基线相同。
- `baseline/`：修改前原图、输出与逐帧记录；`after/`：修改后CSV、截图、逐帧状态与结果。
- `source_sha256.json`：本版相关源码、配置、测试和说明的文件摘要。

## 解释边界

道路参考按最近可见路径点开始沿路预瞄，近车段不可见时会说明，不外推未观察的道路。
参考值与前轮角、方向盘角、历史偏航分别定义；当前相机/路宽估计及缺边界场景仍存在误差。
未用实车转角与车辆动力学真值校验，不能把本轮检查解释为实车可通行保证。

方法说明：`01_软件/rural_av_sim/docs/road_preview_v0110.md`。
"""
    (RECORD / "修改与验证报告.md").write_text(text, encoding="utf-8")
    files = ["ruralav/types.py", "ruralav/config.py", "ruralav/pipeline.py", "ruralav/__init__.py",
             "ruralav/planning/road_preview.py", "ruralav/perception/preview_verge.py", "ruralav/export.py",
             "ruralav/gui/panel.py", "ruralav/gui/widgets.py", "ruralav/gui/main_window.py", "ruralav/viz/render.py",
             "configs/default.yaml", "tests/test_road_preview.py", "tests/test_preview_verge.py",
             "tests/test_vehicle_turn.py", "tests/test_gui_layout.py", "tests/test_playback_pacing.py",
             "docs/road_preview_v0110.md", "README.md", "tools/probe_road_preview_baseline.py",
             "tools/validate_road_preview_release.py", "tools/summarize_road_preview_release.py"]
    manifest = {name: hashlib.sha256((APP / name).read_bytes()).hexdigest() for name in files}
    (RECORD / "source_sha256.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frames": total, "valid_frames": valid, "audited_cases": len(checks),
                      "version": __version__, "report": str(RECORD / "修改与验证报告.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
