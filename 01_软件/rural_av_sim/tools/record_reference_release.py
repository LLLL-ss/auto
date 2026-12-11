"""Write the manifest of the tested manual-reference release."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT.parents[1] / "07_整理记录"
RECORD = RECORDS / "参考距离校正_v0.5.3"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = json.loads((RECORD / "发布验证.json").read_text(encoding="utf-8"))
    exe = Path(checks["exe"])
    assert checks["version"] == "0.5.3" and checks["test_count"] == 151
    assert digest(exe) == checks["exe_sha256"]
    files = ["ruralav/__init__.py", "ruralav/config.py", "ruralav/perception/ranging.py", "ruralav/types.py",
             "ruralav/export.py", "ruralav/gui/main_window.py", "ruralav/gui/worker.py", "ruralav/gui/panel.py",
             "ruralav/gui/export_dialog.py", "configs/default.yaml", "packaging/desktop_entry.py",
             "tests/test_reference_distance.py", "tests/test_hybrid_ranging.py", "tests/test_near_ranging.py",
             "tools/probe_near_ranging.py", "tools/compare_reference_distance.py",
             "tools/validate_reference_release.py", "tools/record_reference_release.py",
             "docs/reference_distance_adjustment.md", "README.md"]
    source = {name: digest(ROOT / name) for name in files}
    source.update({"../使用说明.md": digest(ROOT.parent / "使用说明.md"),
                   "../../README_项目总览.md": digest(ROOT.parents[1] / "README_项目总览.md")})
    (RECORD / "源码校验.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"version": checks["version"], "version_date": "2026-11-06",
                "verified_at": datetime.now().astimezone().isoformat(), "executable": str(exe),
                "bytes": exe.stat().st_size, "sha256": checks["exe_sha256"],
                "checks": "参考距离校正_v0.5.3/发布验证.json", "build_log": "参考距离校正_v0.5.3/构建日志.txt",
                "docs": "../01_软件/rural_av_sim/docs/reference_distance_adjustment.md",
                "backup": "参考距离校正_v0.5.3/修改前_v0.5.2", "test_count": checks["test_count"],
                "reference_scale": .55, "reference_scale_reason": "User requested 7.8 m -> about 4.3 m; manual preference, not measured calibration.",
                "runtime_note": "v0.5.2 near-body/partial safeguards and v0.5.1 CUDA Graph/SDPA/overlap retained.",
                "independent_distance_accuracy_measured": False}
    text = json.dumps(manifest, ensure_ascii=False, indent=2)
    for path in (RECORD / "EXE发布信息.json", RECORDS / "EXE发布信息.json"):
        path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
