"""Apply exact string replacements to source files, keeping their encoding (UTF-8) and line endings.

  python edit.py <edits.json> [--root DIR] [--check]
edits.json: {"file": "<path relative to the app>", "edits": [{"old": "...", "new": "...", "count": 1}]}  (or a list)
The old/new texts use \n; they are matched against the file with its line endings normalised and the
original line ending style (CRLF or LF) is restored on write. Every edit must match exactly `count` times.
--root: the source tree to edit (default: the project application). The same edit file is applied to the
        candidate copy first and to the project afterwards.
--check: only report whether every edit would apply.
Nothing is written unless every edit of every file in the edit file matches.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

APP = Path(r"D:\codex_paper\自动驾驶项目") / "01_软件" / "rural_av_sim"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("spec", type=Path)
    a.add_argument("--root", type=Path, default=APP)
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    jobs = spec if isinstance(spec, list) else [spec]
    pending = []
    for job in jobs:
        path = (args.root / job["file"]) if not Path(job["file"]).is_absolute() else Path(job["file"])
        raw = path.read_bytes()
        bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        crlf = "\r\n" in text
        text = text.replace("\r\n", "\n")
        for number, edit in enumerate(job["edits"], 1):
            found = text.count(edit["old"])
            if found != int(edit.get("count", 1)):
                sys.exit(f"{job['file']}: edit {number} matched {found} times, expected {edit.get('count', 1)}; nothing written")
            text = text.replace(edit["old"], edit["new"])
        if crlf:
            text = text.replace("\n", "\r\n")
        pending.append((path, (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"), job))
    for path, data, job in pending:
        if not args.check:
            path.write_bytes(data)
        print(f"{job['file']}: {len(job['edits'])} edit(s) {'would apply' if args.check else 'applied'}")


if __name__ == "__main__":
    main()
