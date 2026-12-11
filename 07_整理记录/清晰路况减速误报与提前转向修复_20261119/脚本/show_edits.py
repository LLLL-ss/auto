"""Print an edit file as a readable diff: per file and edit, the removed and the added lines.

  python show_edits.py edits\\03_road_evidence.json [--width 170] [--file advisory]
"""
import argparse
import difflib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    ap.add_argument("--width", type=int, default=170)
    ap.add_argument("--file", default="")
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    for job in spec if isinstance(spec, list) else [spec]:
        if args.file and args.file not in job["file"]:
            continue
        print(f"##### {job['file']}")
        for number, edit in enumerate(job["edits"], 1):
            print(f"--- edit {number}")
            for line in difflib.ndiff(edit["old"].splitlines(), edit["new"].splitlines()):
                if line[:1] in "+-":
                    print(line[:args.width])


if __name__ == "__main__":
    main()
