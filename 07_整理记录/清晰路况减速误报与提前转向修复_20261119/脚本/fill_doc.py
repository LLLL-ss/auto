r"""Fills the {{NAME}} placeholders of a document template.

  python fill_doc.py --template docs_draft\x.template.md --out docs_draft\x.md --values final\tables.json values.json

Every placeholder must have a value and every value must be used (OPPOSITE_FRAMES etc. included), otherwise
nothing is written. Later value files override earlier ones. The output keeps the template's line endings (CRLF).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--template", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--values", type=Path, nargs="+", required=True)
    a.add_argument("--allow-unused", nargs="*", default=[])
    args = a.parse_args()
    values = {}
    for path in args.values:
        values.update(json.loads(path.read_text(encoding="utf-8-sig")))
    raw = args.template.read_bytes().decode("utf-8-sig")
    crlf = "\r\n" in raw
    template = raw.replace("\r\n", "\n")
    names = set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", template))
    missing = sorted(names-set(values))
    unused = sorted(set(values)-names-set(args.allow_unused))
    if missing or unused:
        raise SystemExit(f"nothing written. missing values: {missing}; unused values: {unused}")
    result = re.sub(r"\{\{([A-Z0-9_]+)\}\}", lambda m: str(values[m.group(1)]).replace("\r\n", "\n").strip("\n"), template)
    if "{{" in result or "}}" in result:
        raise SystemExit("nothing written. braces left in the result")
    args.out.write_bytes((result.replace("\n", "\r\n") if crlf else result).encode("utf-8"))
    print(f"{args.out}: {len(names)} placeholders filled, {len(result.splitlines())} lines")


if __name__ == "__main__":
    main()
