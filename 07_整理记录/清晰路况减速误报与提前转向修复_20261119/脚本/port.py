"""Bring the candidate changes into the project, after proving that the edit files reproduce the candidate.

  python port.py            # check only: nothing in the project is written
  python port.py --apply    # write the project files

Check:
  1. the files named in edits\\03..11 are copied from the PROJECT into tree\\verify and the edit files are
     applied there in order; every result must equal the candidate file byte for byte;
  2. every other file under ruralav, configs and tests is compared between project and candidate: the only
     differences allowed are the new test files listed in NEW_TESTS.
--apply writes the verified files and the new tests into the project; nothing is written if a check fails.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = Path(r"D:\codex_paper\自动驾驶项目") / "01_软件" / "rural_av_sim"
CAND, VERIFY = HERE / "tree" / "cand", HERE / "tree" / "verify"
NEW_TESTS = ["tests/test_road_evidence_advice.py", "tests/test_corridor_line_and_start_confirm.py",
             "tests/test_frontend_motion.py",
             "tests/test_signal_distance_memory.py", "tests/test_hazard_block_confirm.py"]


def listing(root: Path, folder: str) -> dict:
    base = root / folder
    return {p.relative_to(root).as_posix(): p for p in base.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--first", type=int, default=3)
    args = ap.parse_args()
    specs = sorted(p for p in (HERE / "edits").glob("[0-9][0-9]_*.json") if int(p.name[:2]) >= args.first)
    files = []
    for spec in specs:
        jobs = json.loads(spec.read_text(encoding="utf-8"))
        for job in jobs if isinstance(jobs, list) else [jobs]:
            if job["file"] not in files:
                files.append(job["file"])
    if VERIFY.exists():
        shutil.rmtree(VERIFY)
    for name in files:
        target = VERIFY / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(APP / name, target)
    for spec in specs:
        done = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "edit.py"), str(spec), "--root", str(VERIFY)],
                              capture_output=True, text=True, encoding="utf-8")
        print(f"{spec.name}: {(done.stdout + done.stderr).strip()}".replace("\n", "; "))
        if done.returncode:
            sys.exit("stopped: an edit file does not apply to the project files")
    ok = True
    for name in files:
        equal = (VERIFY / name).read_bytes() == (CAND / name).read_bytes()
        ok = ok and equal
        print(f"  {name}: {'project + edits = candidate' if equal else 'DIFFERS from the candidate'}")
    others = []
    for folder in ("ruralav", "configs", "tests"):
        project, candidate = listing(APP, folder), listing(CAND, folder)
        for name in sorted(set(project) | set(candidate)):
            if name in files:
                continue
            if name not in project:
                others.append((name, "only in the candidate"))
            elif name not in candidate:
                others.append((name, "only in the project"))
            elif project[name].read_bytes() != candidate[name].read_bytes():
                others.append((name, "differs"))
    unexpected = [(name, what) for name, what in others if not (name in NEW_TESTS and what == "only in the candidate")]
    missing = [name for name in NEW_TESTS if (name, "only in the candidate") not in others]
    print(f"files outside the edit files that differ: {len(others)}")
    for name, what in others:
        print(f"  {name}: {what}{'' if (name, what) not in unexpected else '   <-- unexpected'}")
    if missing:
        print("new tests not found as 'only in the candidate':", missing)
    if not ok or unexpected:
        sys.exit("check failed: nothing written")
    print("check passed")
    if not args.apply:
        return
    for name in files:
        shutil.copyfile(VERIFY / name, APP / name)
    for name in NEW_TESTS:
        if (CAND / name).exists():
            shutil.copyfile(CAND / name, APP / name)
    print(f"written to the project: {len(files)} changed files, {sum((CAND / n).exists() for n in NEW_TESTS)} new tests")


if __name__ == "__main__":
    main()
