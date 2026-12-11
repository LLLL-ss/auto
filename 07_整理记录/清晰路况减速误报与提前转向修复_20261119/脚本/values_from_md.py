r"""Collect the hand-written sections of the scheme document into one values file for fill_doc.py.

Every docs_draft\values\NAME.md becomes the value of {{NAME}} (surrounding blank lines removed).
    python values_from_md.py [--dir docs_draft\values] [--out docs_draft\values.json]
"""
import argparse
import json
import pathlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"docs_draft\values")
    ap.add_argument("--out", default=r"docs_draft\values.json")
    args = ap.parse_args()
    values = {}
    for path in sorted(pathlib.Path(args.dir).glob("*.md")):
        text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip("\n")
        if not text.strip():
            raise SystemExit(f"{path.name} is empty")
        values[path.stem] = text
        print(f"{path.stem:14s} {len(text):5d} characters, {text.count(chr(10))+1:3d} lines")
    pathlib.Path(args.out).write_text(json.dumps(values, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    print("written:", args.out, len(values), "values")


if __name__ == "__main__":
    main()
