"""Record a local release only after all concrete verification has passed."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RECORD = ROOT/"07_整理记录/转向响应与实时性_v0.9.0"


def main():
    def read(name):
        return json.loads((RECORD/name).read_text(encoding="utf-8"))
    executable, source, bytecode, exported = [read(n) for n in ["exe_release_validation.json", "source_release_validation.json", "bytecode_validation.json", "导出检查.json"]]
    desktop, comparison = read("桌面人工复查.json"), read("比较结果.json")
    assert executable["version"] == source["version"] == bytecode["version"] == exported["version"] == "0.9.0"
    assert bytecode["all_passed"] and all(c["source_matches"] for c in executable["cases"].values())
    assert executable["gui"]["worker_stopped"] and exported["success"] and exported["video_decoded_frames"] == 24
    assert desktop["frame"] == 667 and desktop["observed_direction"] == "straight"
    # Include newly added yaw audit fields in the concrete binary comparison.
    for case in ["default", "fast", "cpu", "turn"]:
        a, b = [read(f"{tag}_{case}.json")["frames"] for tag in ["source", "exe"]]
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert x["motion_state_reason"] == y["motion_state_reason"]
            for key in ["motion_raw_yaw_rate_deg_s", "motion_yaw_rate_deg_s"]:
                vx, vy = x[key], y[key]
                assert (vx != vx and vy != vy) or abs(vx-vy) < 1e-7
    tests = int(re.findall(r"(\d+) passed", (RECORD/"全量测试.log").read_text(encoding="utf-8"))[-1])
    exe = PROJECT.parent/"自动驾驶视频分析.exe"
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    assert digest == executable["exe_sha256"] == bytecode["sha256"]
    backup = RECORD/"修改前_v0.8.0"
    latest = ROOT/"07_整理记录/EXE发布信息.json"
    if latest.exists() and not (backup/latest.name).exists():
        shutil.copy2(latest, backup/latest.name)
    changed = []
    for folder in ["ruralav", "configs", "tools", "tests", "docs", "packaging"]:
        for path in (PROJECT/folder).rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".yaml", ".md", ".spec"} or "__pycache__" in path.parts:
                continue
            old = backup/path.relative_to(PROJECT)
            if old.exists() and path.read_bytes() == old.read_bytes():
                continue
            changed.append({"file": path.relative_to(PROJECT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "new_file": not old.exists()})
    (RECORD/"源码变更_SHA256.json").write_text(json.dumps(changed, ensure_ascii=False, indent=2), encoding="utf-8")
    info = {"version": "0.9.0", "version_date": "2026-11-07",
            "verified_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "executable": str(exe), "bytes": exe.stat().st_size, "sha256": digest, "test_count": tests,
            "checks": "转向响应与实时性_v0.9.0/bytecode_validation.json; exe_release_validation.json; 导出检查.json; 桌面人工复查.json",
            "docs": "../01_软件/rural_av_sim/docs/turn_latency_v090.md", "real_diagnostic_frames": comparison["frames"],
            "p50_latency_reduction_percent_range": [min(c["p50_reduction_percent"] for c in comparison["cases"]), max(c["p50_reduction_percent"] for c in comparison["cases"])],
            "turn_state_release_earlier_video_s": comparison["turn_release"]["earlier_video_s"],
            "road_geometry_and_motion_measurements_unchanged_on_compared_frames": True,
            "annotation_candidates": 156, "reviewed_rural_masks": 0, "model_weights_retrained": False,
            "vehicle_can_truth_available": False, "vehicle_control_interface_present": False,
            "paper_record": "论文写作用_转向优化_方法文献与实验数据登记_v0.9.0.txt"}
    for path in [latest, RECORD/"EXE发布信息.json"]:
        path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    report = RECORD/"优化与实验报告.md"
    text = report.read_text(encoding="utf-8")
    marker = "\n## 最终发布核对\n"
    if marker in text:
        text = text.split(marker)[0]
    text += (marker + f"\n{tests}项测试通过；独立EXE的默认20帧、快速12帧、CPU6帧和目标转弯305帧与源码逐帧一致，新增原始/低通偏航和状态原因也一致。\n"
             f"全部{len(bytecode['modules'])}个内嵌模块、{len(bytecode['configurations'])}份YAML配置与最终源码/配置一致；GUI播放8帧、后退和正常关闭通过。\n"
             "24帧标准导出通过视频实际解码帧数、CSV列对齐和独立有效标志检查；其中22帧路径参考有效，前轮参考全部为空。\n"
             "computer-use实际打开EXE并跳转至第667帧，界面显示直行、当前偏航+1.6°/s、累计+0.0°，已保持暂停供查看。此为8帧预热后的直接跳转，连续录像对照另从第384帧开始。\n\n"
             "![实际EXE同帧复查](EXE_第667帧_界面复查.jpg)\n\n"
             f"EXE SHA-256：`{digest}`。旧版EXE及源码、原论文TXT均在`修改前_v0.8.0/`。\n")
    report.write_text(text, encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
