"""Is the working tree still the v0.32.1 release? Compare every file of the release manifest with the tree,
and list source files that the manifest does not know."""
import hashlib
import json
from pathlib import Path

P = Path(r"D:\codex_paper\自动驾驶项目")
APP = P / "01_软件" / "rural_av_sim"
RECORD = P / "07_整理记录" / "转向置信度提示修复_v0.32.1_20261202"
ROOTS = ("ruralav", "tools", "tests", "configs", "calib", "docs", "packaging", "third_party")
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_files() -> set:
    files = {p for d in ROOTS for p in (APP / d).rglob("*")
             if p.is_file() and not set(p.parts) & SKIP_DIRS and p.suffix not in {".pyc", ".pyo"}}
    files.update(APP / x for x in (".gitignore", "main.py", "README.md", "requirements.txt"))
    files.update(P.glob("*.cmd"))
    files.update(APP.parent.glob("*.md"))
    files.update(P / x for x in ("launch.py", "README_项目总览.md", "verify_archive.py"))
    return {p for p in files if p.is_file()}


manifest = json.loads((RECORD / "0.32.1-manifest.json").read_text("utf8"))
zip_ok = hashlib.sha256((RECORD / manifest["zip"]).read_bytes()).hexdigest() == manifest["sha256"]
print("release zip matches its manifest:", zip_ok)
released = {name: h for name, h in manifest["files"].items() if not name.startswith("07_整理记录/")}
now = {p.relative_to(P).as_posix(): sha(p) for p in project_files()}
changed = sorted(n for n in released if n in now and now[n] != released[n])
missing = sorted(n for n in released if n not in now)
added = sorted(n for n in now if n not in released)
print(f"release source files: {len(released)}; tree source files: {len(now)}")
print("changed since the release:", changed)
print("missing from the tree:", missing)
print("not in the release:", added)
