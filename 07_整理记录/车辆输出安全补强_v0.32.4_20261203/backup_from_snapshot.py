"""2026-12-04 补做的 v0.32.4 发布备份（v0.32.4 那一轮没有运行 backup.py post）。

    python backup_from_snapshot.py --check    只在临时目录里打包并核对，不留下任何文件
    python backup_from_snapshot.py            生成 rural-av-v0.32.4-source.zip 和 0.32.4-manifest.json

现在的工作目录已经是 v0.32.5，不能像 backup.py post 那样从工作目录打包。这里：
- 源码部分逐字节取自 ../转向输出提速_v0.32.5_20261204/v0.32.4_修改前.zip（v0.32.5 动手之前打包的 496 个文件），
  先核对这份快照与它的清单一致；
- 记录部分是本目录的记录，取法与 backup.py 的 record_files() 相同，另加 补存自工作目录_20261204/；
- 归档先写到临时文件名，解压到空目录逐文件核对 SHA-256，再在解压出来的源码里运行 backup.py post 原定的冒烟检查
  （版本号、默认配置、没有转向建议不起步、有建议起步、越界的人工指令被拒），另加这一版其余几项默认值和 Y15 被拒；
  全部通过才改为正式文件名。清单的格式与 backup.py post 相同，另记来源快照和说明。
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
APP = "01_软件/rural_av_sim"
SNAPSHOT = R.parent / "转向输出提速_v0.32.5_20261204" / "v0.32.4_修改前.zip"
SNAPSHOT_MANIFEST = SNAPSHOT.with_name("v0.32.4_修改前-manifest.json")
PRE_ZIP, PRE_MANIFEST = R / "v0.32.3_修改前.zip", R / "v0.32.3_修改前-manifest.json"
DEST, MANIFEST = R / "rural-av-v0.32.4-source.zip", R / "0.32.4-manifest.json"
RECORD_DIRS = ("脚本", "复现输出", "测试日志", "补存自工作目录_20261204")
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache"}
# backup.py post 原定的冒烟检查，另加这一版其余几项默认值、Y15 被拒、!Y15 照发。
SMOKE = ("import yaml; from ruralav import __version__; from ruralav.vehicle import protocol; "
         "from ruralav.vehicle.controller import DriveTarget, VehicleController; "
         "default = yaml.safe_load(open('configs/default.yaml', encoding='utf-8'))['vehicle']; "
         "timing = default['timing']; "
         "assert not default['enabled'] and default['transport']['dry_run']; "
         "assert timing['steer_timeout_s'] == 1.0 and timing['park_on_link_restore'] is True and timing['estop_repeat'] == 3; "
         "assert default['hold_at_zero_speed'] is True and default['advisory_map']['PASS'] == 'hold'; "
         "\ndef run(target):\n"
         "    c = VehicleController(default); c.engage(0.); sent = []; t = 0.\n"
         "    while t < 4.:\n"
         "        c.set_target(target, t); command = c.poll(t)\n"
         "        if command is not None:\n"
         "            sent.append(command.text); c.sent(t)\n"
         "        t = round(t + .01, 6)\n"
         "    return sent\n"
         "assert 'AT+C200' not in run(DriveTarget('cruise', None, 'x'))\n"
         "assert 'AT+C200' in run(DriveTarget('cruise', 0., 'x'))\n"
         "for typed in ('TL45', 'Y15'):\n"
         "    try:\n"
         "        protocol.raw(typed)\n"
         "    except ValueError:\n"
         "        continue\n"
         "    raise AssertionError(typed + ' was not refused')\n"
         "assert protocol.raw('!Y15').text == 'AT+Y15'\n"
         "print(__version__)\n")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_files() -> list:
    """Same selection as record_files() in backup.py, plus the folder of files copied from the working directories."""
    files = set()
    for pattern in ("*.py", "*.md", "*.log", "*.json", "*.csv", "*.txt"):
        files.update(p for p in R.glob(pattern) if not p.name.endswith("-manifest.json"))
    for folder in RECORD_DIRS:
        files.update(p for p in (R / folder).rglob("*") if p.is_file() and not set(p.parts) & SKIP_DIRS)
    return sorted(files)


def main(check: bool) -> None:
    if not check and (DEST.exists() or MANIFEST.exists()):
        raise FileExistsError("A release with this version already exists")
    snap = json.loads(SNAPSHOT_MANIFEST.read_text("utf8"))
    assert sha(SNAPSHOT.read_bytes()) == snap["sha256"], "v0.32.4 快照与它的清单不符"
    pre = json.loads(PRE_MANIFEST.read_text("utf8"))
    assert sha(PRE_ZIP.read_bytes()) == pre["sha256"], "v0.32.3 修改前备份与它的清单不符"
    entries = {}
    with zipfile.ZipFile(SNAPSHOT) as z:
        for info in z.infolist():
            if not info.is_dir():
                data = z.read(info)
                assert sha(data) == snap["files"][info.filename], info.filename
                entries[info.filename] = data
    assert len(entries) == len(snap["files"]) == snap["file_count"] == 496
    source_count = len(entries)
    for p in record_files():
        name = p.relative_to(P).as_posix()
        assert name.startswith("07_整理记录/") and name not in entries, name
        entries[name] = p.read_bytes()
    digests = {name: sha(data) for name, data in entries.items()}
    with tempfile.TemporaryDirectory(dir=R) as temp:
        tmp = Path(temp)
        candidate, restore = tmp / "candidate.zip", tmp / "restore"
        with zipfile.ZipFile(candidate, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name in sorted(entries):
                z.writestr(name, entries[name])
        with zipfile.ZipFile(candidate) as z:
            assert z.testzip() is None
            z.extractall(restore)
        restored = {p.relative_to(restore).as_posix(): sha(p.read_bytes()) for p in restore.rglob("*") if p.is_file()}
        assert restored == digests, "解压出来的文件与打包的不同"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        env.pop("RURALAV_RESOURCE_DIR", None)
        out = subprocess.check_output([sys.executable, "-c", SMOKE], cwd=restore / APP, env=env, text=True).strip()
        assert out == "0.32.4", f"冒烟检查输出 {out!r}"
        digest, size = sha(candidate.read_bytes()), candidate.stat().st_size
        if check:
            print(f"check only: {len(digests)} files ({source_count} source + {len(digests) - source_count} record), "
                  f"{size} bytes, smoke test printed {out}; nothing written")
            return
        candidate.rename(DEST)
    files3 = pre["files"]
    changed = sorted(n for n, h in digests.items() if n in files3 and files3[n] != h)
    added = sorted(n for n in digests if n not in files3)
    removed = sorted(n for n in files3 if n not in digests)
    MANIFEST.write_text(json.dumps(dict(
        version="0.32.4", zip=DEST.name, sha256=digest, file_count=len(digests),
        built="2026-12-04，v0.32.5 发布之后补做；v0.32.4 那一轮没有运行 backup.py post",
        source_snapshot="07_整理记录/转向输出提速_v0.32.5_20261204/v0.32.4_修改前.zip",
        source_snapshot_sha256=snap["sha256"], source_file_count=source_count,
        record_file_count=len(digests) - source_count,
        restore_test="解压到空目录，逐文件核对 SHA-256；在解压出来的源码里核对版本号 0.32.4、默认配置（车辆输出关闭、演练模式、"
                     "转向超时 1 秒、链路恢复后停车、UDP 急刹连发 3 条、画面车速为 0 时刹车等待、“可绕行”为刹车等待），"
                     "没有转向建议不起步、有建议起步，人工指令 TL45 和 Y15 被拒、!Y15 照发",
        notes=["源码部分是 2026-12-04 11:01（v0.32.5 动手之前）打包的 v0.32.4，不是 v0.32.4 做完时（2026-12-03 08:55）打包的。",
               "其中 configs/vehicle_adjustment.json 是 2026-12-03 12:24 保存的车辆接入设置（transport.kind 为 tcp，"
               "并有 timing.status_interval_s）；v0.32.4 第二轮开始时（2026-12-03 08:00）它的 transport.kind 还是 udp。",
               "README_项目总览.md 是 v0.32.5 动手之前的样子，当前版本还写着 v0.32.3：v0.32.4 当时没有更新它。"],
        previous_zip=PRE_ZIP.name, previous_zip_sha256=pre["sha256"],
        changed_since_previous=changed, added_since_previous=added, removed_since_previous=removed,
        files=digests), indent=2, ensure_ascii=False), "utf8")
    print(f"post 0.32.4 from the snapshot: {len(digests)} files ({source_count} source + {len(digests) - source_count} "
          f"record); {DEST.stat().st_size} bytes; SHA-256 {digest}; changed {len(changed)}, added {len(added)}, "
          f"removed {len(removed)}")
    for name in changed + added:
        if not name.startswith("07_整理记录/"):
            print("  ", "changed" if name in changed else "added  ", name)


if __name__ == "__main__":
    main("--check" in sys.argv[1:])
