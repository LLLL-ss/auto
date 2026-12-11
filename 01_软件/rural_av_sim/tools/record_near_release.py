"""Save the verified release manifest without replacing its previous record."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT.parents[1] / "07_整理记录"
RECORD = RECORDS / "近车测距优化_v0.5.2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = json.loads((RECORD / "发布验证.json").read_text(encoding="utf-8"))
    exe = Path(checks["exe"])
    assert checks["version"] == "0.5.2" and checks["test_count"] == 136
    assert digest(exe) == checks["exe_sha256"]
    previous = RECORDS / "EXE发布信息.json"
    backup = RECORD / "修改前_v0.5.1/EXE发布信息.json"
    if previous.exists() and not backup.exists():
        shutil.copy2(previous, backup)
    files = ["ruralav/__init__.py", "ruralav/perception/ranging.py", "ruralav/types.py",
             "ruralav/export.py", "ruralav/gui/panel.py", "configs/default.yaml",
             "packaging/desktop_entry.py", "packaging/build_release.py",
             "tests/test_near_ranging.py", "tools/probe_near_ranging.py",
             "tools/compare_near_ranging.py", "tools/regress_near_ranging.py",
             "tools/validate_near_release.py", "tools/record_near_release.py",
             "docs/near_vehicle_ranging.md", "README.md"]
    source = {name: digest(ROOT / name) for name in files}
    source.update({"../使用说明.md": digest(ROOT.parent / "使用说明.md"),
                   "../../README_项目总览.md": digest(ROOT.parents[1] / "README_项目总览.md")})
    (RECORD / "源码校验.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"version": checks["version"], "version_date": "2026-11-06",
                "verified_at": datetime.now().astimezone().isoformat(), "executable": str(exe),
                "bytes": exe.stat().st_size, "sha256": checks["exe_sha256"],
                "checks": "近车测距优化_v0.5.2/发布验证.json",
                "build_log": "近车测距优化_v0.5.2/构建最终日志.txt",
                "docs": "../01_软件/rural_av_sim/docs/near_vehicle_ranging.md",
                "backup": "近车测距优化_v0.5.2/修改前_v0.5.1",
                "runtime_note": "Connected near-body sampling, partial-side-vehicle warning, target-aware temporal smoothing; v0.5.1 CUDA Graph/SDPA/depth-only/overlap retained.",
                "test_count": checks["test_count"], "independent_distance_accuracy_measured": False}
    text = json.dumps(manifest, ensure_ascii=False, indent=2)
    (RECORD / "EXE发布信息.json").write_text(text, encoding="utf-8")
    previous.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
