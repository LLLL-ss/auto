"""Compare every embedded ruralav module and resource config with final source."""
from __future__ import annotations

import hashlib
import json
import marshal
from pathlib import Path
import types

from PyInstaller.archive.readers import CArchiveReader

PROJECT = Path(__file__).resolve().parents[1]
RECORD = PROJECT.parents[1]/"07_整理记录/转向稳定与论文依据_v0.8.0"


def normalize(code):
    return code.replace(co_filename="<verified>", co_consts=tuple(
        normalize(c) if isinstance(c,types.CodeType) else c for c in code.co_consts))


def main():
    exe = PROJECT.parent/"自动驾驶视频分析.exe"
    archive = CArchiveReader(str(exe)); pyz = archive.open_embedded_archive("PYZ.pyz")
    matches = {}
    for name in sorted(n for n in pyz.toc if n=="ruralav" or n.startswith("ruralav.")):
        base = PROJECT/name.replace(".","/")
        path = base.with_suffix(".py") if base.with_suffix(".py").is_file() else base/"__init__.py"
        source = compile(path.read_bytes(),str(path),"exec",dont_inherit=True)
        matches[name] = normalize(source)==normalize(pyz.extract(name))
    entry = compile((PROJECT/"packaging/desktop_entry.py").read_bytes(),"desktop_entry.py","exec",dont_inherit=True)
    matches["desktop_entry"] = normalize(entry)==normalize(marshal.loads(archive.extract("desktop_entry")))
    configs = {p.name:p.read_bytes()==(PROJECT.parent/"运行资源/configs"/p.name).read_bytes()
               for p in (PROJECT/"configs").glob("*.yaml")}
    report = {"version":"0.8.0","sha256":hashlib.sha256(exe.read_bytes()).hexdigest(),
              "bytes":exe.stat().st_size,"modules":matches,"configurations":configs,
              "all_passed":all(matches.values()) and all(configs.values())}
    (RECORD/"bytecode_validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    assert report["all_passed"],report
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
