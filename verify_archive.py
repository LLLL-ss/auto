"""Check every imported file against the recorded SHA-256 digest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "07_整理记录/文件清单_SHA256.json").read_text(encoding="utf-8"))
    failures = []
    for item in manifest["files"]:
        path = root / item["destination"]
        if not path.is_file():
            failures.append({"path": item["destination"], "reason": "missing"})
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != item["bytes"] or digest.hexdigest() != item["sha256"]:
            failures.append({"path": item["destination"], "reason": "content changed"})
    result = {"checked": len(manifest["files"]), "passed": not failures, "failures": failures}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
