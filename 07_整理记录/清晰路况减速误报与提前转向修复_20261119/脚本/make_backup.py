"""Zip the software source and configuration into a record folder (same file scope as earlier records).

  python make_backup.py --stage before|after --record <record folder name under 07_整理记录>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
RECORDS = PROJECT / "07_整理记录"
PREVIOUS = RECORDS / "直行误报复核_20261118" / "修复后源码与配置.zip"
TREES = ("ruralav", "configs", "tests", "tools", "docs")
SKIP_SUFFIX = {".pyc", ".pyo"}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--stage", choices=("before", "after"), required=True)
    a.add_argument("--record", default="清晰路况减速误报与提前转向修复_20261119")
    args = a.parse_args()
    record = RECORDS / args.record
    record.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(PREVIOUS) as z:
        previous = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if not n.endswith("/")}
    names = set(previous)
    for tree in TREES:
        for path in (APP / tree).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in SKIP_SUFFIX:
                names.add(path.relative_to(APP).as_posix())
    target = record / ("修复前源码与配置.zip" if args.stage == "before" else "修复后源码与配置.zip")
    if target.exists() and args.stage == "before":
        sys.exit(f"refusing to overwrite {target}")
    current, missing, big = {}, [], []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(names):
            path = APP / name
            if not path.is_file():
                missing.append(name)
                continue
            data = path.read_bytes()
            if len(data) > 3_000_000:
                big.append((name, len(data)))
            current[name] = hashlib.sha256(data).hexdigest()
            z.write(path, name)
    changed = sorted(n for n in current if n in previous and previous[n] != current[n])
    added = sorted(n for n in current if n not in previous)
    report = dict(stage=args.stage, zip=target.name, files=len(current), zip_bytes=target.stat().st_size,
                  zip_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  compared_with=str(PREVIOUS.relative_to(PROJECT)).replace("\\", "/"),
                  changed_since_previous_record=changed, not_in_previous_record=added, missing_now=missing, large=big)
    (record / f"源码打包_{args.stage}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) <= 12 else v[:12] + [f"... {len(v)} items"]) for k, v in report.items()},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
