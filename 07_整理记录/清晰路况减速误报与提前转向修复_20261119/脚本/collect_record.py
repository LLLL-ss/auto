"""Collects the scripts, evaluation outputs, the patch and checksums of this work into the project's record folder.

  python collect_record.py --diary-backup      # only: keep a copy of the diary as it is now (before adding to it)
  python collect_record.py                     # everything else; run after make_backup.py --stage after

Record folder: 07_整理记录/清晰路况减速误报与提前转向修复_20261119/
  脚本/            every *.py, *.ps1 of the working folder (not tmp_*), and edits/
  评估输出/<name>/  text, tables and pictures of the result folders (no .pkl, no video, nothing above 5 MB)
  测试日志/         test logs, the logs of the exports, the comparison of the short trial of full_run_after.ps1
  说明.md          a copy of the scheme document of the project (docs/clear_road_advice_v0280.md)
  修复补丁.diff     unified diff of the text files between the two source archives
  改动逐文件_SHA256.json, 文件清单_SHA256.json
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
RECORD = PROJECT / "07_整理记录" / "清晰路况减速误报与提前转向修复_20261119"
DIARY = PROJECT / "07_整理记录" / "整理日记.md"
RESULTS = ("final", "fps", "fps2", "fps3", "anchor", "try12", "seek", "seek_real", "e2e_before", "e2e_after",
           "seek_e2e_before", "seek_e2e_after", "e2e_jump_before", "e2e_jump_after", "e2e_jump_after2", "shots", "sheets",
           "docs_draft")
LOGS = ("config_diff.txt", "chain.log", "after_merge.log", "jump_export.log", "e2e_before.txt", "e2e_after.txt",
        "e2e_jump_before.txt", "e2e_jump_after.txt", "e2e_jump_after2.txt", "export_same_jump_after.txt")
# the short trial of full_run_after.ps1: only its comparison and progress (the CSV exports are large)
TRIAL = ("full_test", ("check.txt", "progress.log"))
DOCUMENT = PROJECT / "01_软件" / "rural_av_sim" / "docs" / "clear_road_advice_v0280.md"
KEEP = {".txt", ".md", ".json", ".log", ".png", ".jpg", ".csv"}
LIMIT = 5*1024*1024


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def archive(path):
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}


def patch():
    before, after = archive(RECORD / "修复前源码与配置.zip"), archive(RECORD / "修复后源码与配置.zip")
    lines, changed = [], {}
    for name in sorted(set(before) | set(after)):
        a, b = before.get(name), after.get(name)
        if a == b:
            continue
        changed[name] = dict(before=hashlib.sha256(a).hexdigest() if a is not None else None,
                             after=hashlib.sha256(b).hexdigest() if b is not None else None)
        try:
            old = a.decode("utf-8-sig").splitlines() if a is not None else []
            new = b.decode("utf-8-sig").splitlines() if b is not None else []
        except UnicodeDecodeError:
            lines.append(f"Binary file {name} differs")
            continue
        lines += list(difflib.unified_diff(old, new, f"a/{name}" if a is not None else "/dev/null",
                                           f"b/{name}" if b is not None else "/dev/null", lineterm=""))
    (RECORD / "修复补丁.diff").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (RECORD / "改动逐文件_SHA256.json").write_text(json.dumps(changed, ensure_ascii=False, indent=1), encoding="utf-8")
    return changed


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--diary-backup", action="store_true")
    args = a.parse_args()
    RECORD.mkdir(parents=True, exist_ok=True)
    if args.diary_backup:
        target = RECORD / "日记追加前原文.md"
        if target.exists():
            print("diary copy exists already, left as it is")
        else:
            copy(DIARY, target)
            print(f"diary copied ({target.stat().st_size} bytes)")
        return
    scripts = 0
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.suffix in (".py", ".ps1", ".bat") and not path.name.startswith("tmp_"):
            copy(path, RECORD / "脚本" / path.name)
            scripts += 1
    for path in sorted((HERE / "edits").rglob("*.json")):
        copy(path, RECORD / "脚本" / "edits" / path.relative_to(HERE / "edits"))
        scripts += 1
    for folder in ("edits", "withdrawn"):
        for path in sorted((HERE / folder).rglob("*.py")):
            copy(path, RECORD / "脚本" / folder / path.relative_to(HERE / folder))
            scripts += 1
    outputs = skipped = 0
    for name in RESULTS:
        folder = HERE / name
        if not folder.is_dir():
            print(f"  (no folder {name})")
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() in KEEP and path.stat().st_size <= LIMIT:
                copy(path, RECORD / "评估输出" / name / path.relative_to(folder))
                outputs += 1
            else:
                skipped += 1
    for path in sorted(HERE.glob("pytest_*.txt")) + sorted(HERE.glob("port_*.txt")) + [HERE / name for name in LOGS]:
        if path.is_file():
            copy(path, RECORD / "测试日志" / path.name)
            outputs += 1
    for name in TRIAL[1]:
        path = HERE / TRIAL[0] / name
        if path.is_file():
            copy(path, RECORD / "测试日志" / f"{TRIAL[0]}_{name}")
            outputs += 1
    if not DOCUMENT.is_file():
        raise SystemExit(f"the scheme document is not in the project yet: {DOCUMENT}")
    copy(DOCUMENT, RECORD / "说明.md")
    changed = patch()
    listing = {str(p.relative_to(RECORD)).replace("\\", "/"): dict(bytes=p.stat().st_size, sha256=sha(p))
               for p in sorted(RECORD.rglob("*")) if p.is_file() and p.name != "文件清单_SHA256.json"}
    (RECORD / "文件清单_SHA256.json").write_text(json.dumps(listing, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"scripts {scripts}, outputs {outputs} (left out {skipped}: .pkl, video or above 5 MB), "
          f"files changed between the archives {len(changed)}, files listed {len(listing)}")
    for name in sorted(changed):
        print("  " + name + ("  (new)" if changed[name]["before"] is None else ""))


if __name__ == "__main__":
    main()
