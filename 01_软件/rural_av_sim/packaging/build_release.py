"""Rebuild and assemble the onedir executable beside the source project."""
from __future__ import annotations

import os
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SOFTWARE = PROJECT.parent
RECORDS = SOFTWARE.parent / "07_整理记录"
BUILD = RECORDS / "exe_build"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def copy_changed(source, target):
    source, target = Path(source), Path(target)
    if target.is_file() and target.stat().st_size == source.stat().st_size and digest(target) == digest(source):
        return target
    return shutil.copy2(source, target)


def assemble():
    bundle = BUILD / "dist" / "AutoDrive"
    if not (bundle / "自动驾驶视频分析.exe").is_file():
        raise FileNotFoundError(bundle)
    for name in ("自动驾驶视频分析.exe", "运行依赖"):
        source, target = bundle / name, SOFTWARE / name
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True, copy_function=copy_changed)
        else:
            shutil.copy2(source, target)
    resources = SOFTWARE / "运行资源"
    for name in ("models", "configs", "calib", "third_party"):
        shutil.copytree(PROJECT / name, resources / name, dirs_exist_ok=True, copy_function=copy_changed,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("导出结果", "运行日志"):
        (SOFTWARE / name).mkdir(exist_ok=True)
    shutil.copy2(PROJECT / "docs" / "opensource_survey.md", SOFTWARE / "依赖与模型许可说明.md")
    print(f"Release assembled: {SOFTWARE}", flush=True)


if __name__ == "__main__":
    if "--assemble-only" not in sys.argv:
        env = {**os.environ, "USE_TF": "0", "USE_FLAX": "0", "TRANSFORMERS_NO_TF": "1"}
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(BUILD / "dist"),
                        "--workpath", str(BUILD / "work"), str(PROJECT / "packaging" / "AutoDrive.spec")],
                       cwd=PROJECT, env=env, check=True)
    if "--build-only" not in sys.argv:
        assemble()
