"""Rebuild the files touched by edit files from the reference tree and compare them with the candidate tree.

  python rebuild_cand.py edits\\08_x.json edits\\09_y.json ... [--install]
The files named in the edit files are copied from tree\\ref into tree\\verify, the edit files are applied
there in the given order, and each result is compared byte for byte with tree\\cand.
--install: copy the rebuilt files into tree\\cand (the candidate is then exactly reference + these edits).
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF, CAND, VERIFY = HERE/"tree"/"ref", HERE/"tree"/"cand", HERE/"tree"/"verify"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edits", nargs="+", type=Path)
    ap.add_argument("--install", action="store_true")
    args = ap.parse_args()
    files = []
    for spec in args.edits:
        jobs = json.loads(spec.read_text(encoding="utf-8"))
        for job in jobs if isinstance(jobs, list) else [jobs]:
            if job["file"] not in files:
                files.append(job["file"])
    if VERIFY.exists():
        shutil.rmtree(VERIFY)
    for name in files:
        target = VERIFY/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REF/name, target)
    for spec in args.edits:
        done = subprocess.run([sys.executable, "-X", "utf8", str(HERE/"edit.py"), str(spec), "--root", str(VERIFY)],
                              capture_output=True, text=True, encoding="utf-8")
        print(f"{spec.name}: {(done.stdout+done.stderr).strip()}")
        if done.returncode:
            sys.exit("stopped: an edit file did not apply")
    same = True
    for name in files:
        equal = (VERIFY/name).read_bytes() == (CAND/name).read_bytes()
        same = same and equal
        print(f"  {name}: {'identical to candidate' if equal else 'DIFFERS from candidate'}")
    if args.install:
        for name in files:
            shutil.copyfile(VERIFY/name, CAND/name)
        print("installed into the candidate tree")
    elif not same:
        print("candidate not changed (use --install)")


if __name__ == "__main__":
    main()
