"""Source-only versioned backups for the link-outage detection and the continued audit.

  python backup.py pre     snapshot of the tree before any edit (compared with the v0.32.2 release)
  python backup.py post    release archive of the edited tree, verified from a clean extract
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parent
P = R.parents[1]
APP = P / "01_软件" / "rural_av_sim"
ROOTS = ("ruralav", "tools", "tests", "configs", "calib", "docs", "packaging", "third_party")
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache"}
PREVIOUS = R.parent / "代码审核与稳健性修复_v0.32.2_20261202" / "0.32.2-manifest.json"
PRE_ZIP, PRE_MANIFEST = R / "v0.32.2_修改前.zip", R / "v0.32.2_修改前-manifest.json"
RECORD_DIRS = ("脚本", "复现输出", "测试日志", "联调")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def project_files() -> set:
    files = {p for d in ROOTS for p in (APP / d).rglob("*")
             if p.is_file() and not set(p.parts) & SKIP_DIRS and p.suffix not in {".pyc", ".pyo"}}
    files.update(APP / x for x in (".gitignore", "main.py", "README.md", "requirements.txt"))
    files.update(P.glob("*.cmd"))
    files.update(APP.parent.glob("*.md"))
    files.update(P / x for x in ("launch.py", "README_项目总览.md", "verify_archive.py"))
    return {p for p in files if p.is_file()}


def record_files() -> set:
    files = set()
    for pattern in ("*.py", "*.md", "*.log", "*.json", "*.csv", "*.txt"):
        files.update(p for p in R.glob(pattern) if not p.name.endswith("-manifest.json"))
    for folder in RECORD_DIRS:
        files.update(p for p in (R / folder).rglob("*") if p.is_file() and not set(p.parts) & SKIP_DIRS)
    return files


def write_verified_zip(files, dest: Path, smoke: str | None, expected: str | None) -> tuple[dict, str]:
    """Write to a temporary name, extract into an empty folder and compare every file before publishing."""
    digests = {}
    with tempfile.TemporaryDirectory(dir=R) as temp:
        tmp = Path(temp)
        candidate, restore = tmp / "candidate.zip", tmp / "restore"
        with zipfile.ZipFile(candidate, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in sorted(files):
                name, data = p.relative_to(P).as_posix(), p.read_bytes()
                digests[name] = sha(data)
                z.writestr(name, data)
        with zipfile.ZipFile(candidate) as z:
            assert z.testzip() is None
            z.extractall(restore)
        restored = {p.relative_to(restore).as_posix(): sha(p.read_bytes()) for p in restore.rglob("*") if p.is_file()}
        assert restored == digests, "restored files differ from the source tree"
        if smoke:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
            env.pop("RURALAV_RESOURCE_DIR", None)
            out = subprocess.check_output([sys.executable, "-c", smoke], cwd=restore / APP.relative_to(P),
                                          env=env, text=True).strip()
            assert out == expected, f"restore smoke test printed {out!r}, expected {expected!r}"
        digest = sha(candidate.read_bytes())
        candidate.rename(dest)
    return digests, digest


def previous_release() -> dict:
    manifest = json.loads(PREVIOUS.read_text("utf8"))
    assert sha((PREVIOUS.parent / manifest["zip"]).read_bytes()) == manifest["sha256"], "v0.32.2 archive changed"
    return manifest


def pre() -> None:
    if PRE_ZIP.exists() or PRE_MANIFEST.exists():
        raise FileExistsError("The pre-change snapshot already exists")
    previous = previous_release()
    smoke = "from ruralav import __version__; print(__version__)"
    digests, digest = write_verified_zip(project_files(), PRE_ZIP, smoke, "0.32.2")
    released = {name: h for name, h in previous["files"].items() if not name.startswith("07_整理记录/")}
    differing = sorted(name for name in digests.keys() | released.keys() if digests.get(name) != released.get(name))
    PRE_MANIFEST.write_text(json.dumps(dict(
        version="0.32.2", purpose="snapshot before the link-outage detection and the continued audit", zip=PRE_ZIP.name,
        sha256=digest, file_count=len(digests), identical_to_v0_32_2_release=not differing,
        files_differing_from_v0_32_2_release=differing, v0_32_2_release_zip_sha256=previous["sha256"],
        restore_test="clean extract; all file SHA-256; import version", files=digests),
        indent=2, ensure_ascii=False), "utf8")
    print(f"pre 0.32.2: {len(digests)} files; {PRE_ZIP.stat().st_size} bytes; SHA-256 {digest}; "
          f"identical to the v0.32.2 release: {not differing}")
    for name in differing:
        print("  differs from the v0.32.2 release:", name)


def post() -> None:
    sys.path.insert(0, str(APP))
    from ruralav import __version__ as version
    dest, manifest = R / f"rural-av-v{version}-source.zip", R / f"{version}-manifest.json"
    if dest.exists() or manifest.exists():
        raise FileExistsError("A release with this version already exists")
    pre_manifest = json.loads(PRE_MANIFEST.read_text("utf8"))
    assert sha(PRE_ZIP.read_bytes()) == pre_manifest["sha256"], "pre-change snapshot changed"
    # The shipped default still sends nothing by itself (no vehicle output, dry run); once connected it checks
    # the link once a second. The restored controller issues that query when idle, not while a start sequence
    # waits between gear changes, and an emergency stop is not held up by it.
    smoke = ("import yaml; from ruralav import __version__; from ruralav.vehicle import protocol; "
             "from ruralav.vehicle.controller import DriveTarget, VehicleController; "
             "default = yaml.safe_load(open('configs/default.yaml', encoding='utf-8'))['vehicle']; "
             "assert not default['enabled'] and default['transport']['dry_run']; "
             "assert default['timing']['status_interval_s'] == 1.0; "
             "c = VehicleController(default); assert c.poll(0.) is protocol.STATUS_POLL; c.sent(0.); "
             "assert c.poll(.5) is None and c.poll(1.) is protocol.STATUS_POLL; c.sent(1.); "
             "c.emergency_stop(1.01); assert c.poll(1.01) is protocol.EMERGENCY_STOP; print(__version__)")
    digests, digest = write_verified_zip(project_files() | record_files(), dest, smoke, version)
    changed = sorted(name for name, h in digests.items()
                     if name in pre_manifest["files"] and pre_manifest["files"][name] != h)
    added = sorted(name for name in digests if name not in pre_manifest["files"])
    removed = sorted(name for name in pre_manifest["files"] if name not in digests)
    manifest.write_text(json.dumps(dict(
        version=version, zip=dest.name, sha256=digest, file_count=len(digests),
        restore_test="clean extract; all file SHA-256; import version, default configuration (vehicle output "
                     "off, dry run, link check every second), periodic status query when idle, emergency stop "
                     "not held up by it",
        previous_zip=PRE_ZIP.name, previous_zip_sha256=pre_manifest["sha256"],
        changed_since_previous=changed, added_since_previous=added, removed_since_previous=removed,
        files=digests), indent=2, ensure_ascii=False), "utf8")
    print(f"post {version}: {len(digests)} files; {dest.stat().st_size} bytes; SHA-256 {digest}; "
          f"changed {len(changed)}, added {len(added)}, removed {len(removed)}")
    for name in changed + added:
        if not name.startswith("07_整理记录/"):
            print("  ", "changed" if name in changed else "added  ", name)


if __name__ == "__main__":
    {"pre": pre, "post": post}[sys.argv[1]]()
