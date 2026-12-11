"""Finalize version metadata only after source, EXE, bytecode and export checks pass."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RECORD = ROOT/"07_整理记录/转向稳定与论文依据_v0.8.0"


def main():
    def load(name): return json.loads((RECORD/name).read_text(encoding="utf-8"))
    bytecode = load("bytecode_validation.json")
    executable = load("exe_release_validation.json")
    source = load("source_release_validation.json")
    exports = load("导出检查.json")
    assert bytecode["all_passed"] and executable["version"]==source["version"]=="0.8.0"
    assert all(c["source_matches"] for c in executable["cases"].values())
    assert executable["gui"]["worker_stopped"] and exports["csv_columns_aligned"]
    test_count = int(re.findall(r"(\d+) passed", (RECORD/"全量测试.log").read_text(encoding="utf-8"))[-1])
    exe = PROJECT.parent/"自动驾驶视频分析.exe"
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    assert digest == executable["exe_sha256"] == bytecode["sha256"]
    info = {"version":"0.8.0","version_date":"2026-11-07",
        "verified_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "executable":str(exe),"bytes":exe.stat().st_size,"sha256":digest,"test_count":test_count,
        "checks":"转向稳定与论文依据_v0.8.0/bytecode_validation.json; exe_release_validation.json; 导出检查.json",
        "docs":"../01_软件/rural_av_sim/docs/steering_stability_v080.md",
        "real_diagnostic_frames":816,"synthetic_development_frames":640,"synthetic_holdout_scenarios":45,
        "annotation_candidates":156,"reviewed_rural_masks":0,"model_weights_retrained":False,
        "vehicle_can_truth_available":False,"vehicle_control_interface_present":False}
    for path in [ROOT/"07_整理记录/EXE发布信息.json",RECORD/"EXE发布信息.json"]:
        path.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    backup = RECORD/"修改前_v0.7.1"
    changed = []
    for folder in ["ruralav","configs","tools","tests","docs","packaging"]:
        for p in (PROJECT/folder).rglob("*"):
            if not p.is_file() or p.suffix not in {".py",".yaml",".md"} or "__pycache__" in p.parts: continue
            old = backup/p.relative_to(PROJECT)
            if old.exists() and p.read_bytes()==old.read_bytes(): continue
            changed.append({"file":p.relative_to(PROJECT).as_posix(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                            "new_file":not old.exists()})
    (RECORD/"源码变更_SHA256.json").write_text(json.dumps(changed,ensure_ascii=False,indent=2),encoding="utf-8")
    with (RECORD/"优化与实验报告.md").open("a",encoding="utf-8") as handle:
        handle.write("\n## 发布一致性\n\n独立EXE的默认20帧、快速12帧和CPU6帧与源码逐帧一致；GUI播放8帧、后退跳转与正常关闭通过。\n"
            f"全部{len(bytecode['modules'])}个内嵌模块与7份YAML配置通过源码一致性核对。24帧标准导出的视频帧数、CSV列与独立有效标志检查通过。\n"
            f"EXE SHA-256：`{digest}`。对应原始检查见exe_release_validation.json、bytecode_validation.json和导出检查.json。\n")
    print(json.dumps(info,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
