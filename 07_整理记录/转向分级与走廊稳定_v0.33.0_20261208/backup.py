"""Source-only versioned backups for the display wording, straight-road stability and GUI changes of v0.33.0.

  python backup.py pre     snapshot of the tree before any edit (v0.32.6 as found on 2026-12-08), checked against
                           the release archive of v0.32.6
  python backup.py post    release archive of the edited tree, verified from a clean extract

Same layout and checks as the backup.py of 转向输出提速_v0.32.5_20261204.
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
PRE_ZIP, PRE_MANIFEST = R / "v0.32.6_修改前.zip", R / "v0.32.6_修改前-manifest.json"
PREVIOUS_MANIFEST = P / "07_整理记录" / "小弯转向输出_v0.32.6_20261204" / "0.32.6-manifest.json"
RECORD_DIRS = ("脚本", "复现输出", "测试日志")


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
    for pattern in ("*.py", "*.md", "*.log", "*.json", "*.csv", "*.txt", "*.ps1"):
        files.update(p for p in R.glob(pattern) if not p.name.endswith("-manifest.json"))
    for folder in RECORD_DIRS:
        files.update(p for p in (R / folder).rglob("*") if p.is_file() and not set(p.parts) & SKIP_DIRS
                     and "tree" not in p.relative_to(R / folder).parts[:1] and p.suffix != ".pkl")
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


def pre() -> None:
    if PRE_ZIP.exists() or PRE_MANIFEST.exists():
        raise FileExistsError("The pre-change snapshot already exists")
    # The tree must still be the v0.32.6 release: every source file of that archive unchanged.
    previous = json.loads(PREVIOUS_MANIFEST.read_text("utf8"))["files"]
    current = {p.relative_to(P).as_posix(): sha(p.read_bytes()) for p in project_files()}
    differ = sorted(n for n, h in previous.items() if not n.startswith("07_整理记录/") and current.get(n) != h)
    extra = sorted(n for n in current if n not in previous)
    print(f"against the v0.32.6 release: {len(differ)} source files differ, {len(extra)} not in it")
    for name in differ + extra:
        print("  ", "differs" if name in differ else "extra  ", name)
    smoke = "from ruralav import __version__; print(__version__)"
    digests, digest = write_verified_zip(project_files(), PRE_ZIP, smoke, "0.32.6")
    PRE_MANIFEST.write_text(json.dumps(dict(
        version="0.32.6", purpose="snapshot before the display wording, straight-road stability and GUI changes of v0.33.0", zip=PRE_ZIP.name,
        sha256=digest, file_count=len(digests), differs_from_v0326_release=differ, not_in_v0326_release=extra,
        restore_test="clean extract; all file SHA-256; import version", files=digests),
        indent=2, ensure_ascii=False), "utf8")
    print(f"pre 0.32.6: {len(digests)} files; {PRE_ZIP.stat().st_size} bytes; SHA-256 {digest}")


def post() -> None:
    sys.path.insert(0, str(APP))
    from ruralav import __version__ as version
    dest, manifest = R / f"rural-av-v{version}-source.zip", R / f"{version}-manifest.json"
    if dest.exists() or manifest.exists():
        raise FileExistsError("A release with this version already exists")
    pre_manifest = json.loads(PRE_MANIFEST.read_text("utf8"))
    assert sha(PRE_ZIP.read_bytes()) == pre_manifest["sha256"], "pre-change snapshot changed"
    # In the restored tree: the shipped default still sends nothing by itself (no vehicle output, dry run); the
    # vehicle follows the filtered target and the centre band is 0.45 / 0.25; after driving straight a
    # suggestion of 0.47 units gives AT+TL1 (v0.32.5 waited for more than 0.5), and AT+TL1 holds at 0.3.
    smoke = ("import yaml; from ruralav import __version__; "
             "from ruralav.vehicle.controller import DriveTarget, VehicleController; "
             "default = yaml.safe_load(open('configs/default.yaml', encoding='utf-8'))['vehicle']; "
             "assert not default['enabled'] and default['transport']['dry_run']; "
             "assert default['steering']['angle'] == 'filtered'; "
             "assert default['steering']['center_band_units'] == [0.45, 0.25]; "
             "\ndef run(phases):\n"
             "    c = VehicleController(default); c.engage(0.); sent = []; t = 0.\n"
             "    for units, until in phases:\n"
             "        while t < until:\n"
             "            c.set_target(DriveTarget('cruise', units, 'x'), t); command = c.poll(t)\n"
             "            if command is not None:\n"
             "                sent.append(command.text); c.sent(t)\n"
             "            t = round(t + .01, 6)\n"
             "    return sent\n"
             "sent = run([(0., 3.), (.47, 4.), (.3, 6.)])\n"
             "i = sent.index('AT+TL1'); assert sent.count('AT+TL1') == 1 and 'AT+TM' not in sent[i:], sent\n"
             "print(__version__)\n")
    digests, digest = write_verified_zip(project_files() | record_files(), dest, smoke, version)
    changed = sorted(name for name, h in digests.items()
                     if name in pre_manifest["files"] and pre_manifest["files"][name] != h)
    added = sorted(name for name in digests if name not in pre_manifest["files"])
    removed = sorted(name for name in pre_manifest["files"] if name not in digests)
    manifest.write_text(json.dumps(dict(
        version=version, zip=dest.name, sha256=digest, file_count=len(digests),
        restore_test="clean extract; all file SHA-256; import version, default configuration (vehicle output off, dry "
                     "run, angle filtered, centre band 0.45/0.25), after driving straight a 0.47-unit suggestion is "
                     "sent as AT+TL1 and held at 0.3",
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
