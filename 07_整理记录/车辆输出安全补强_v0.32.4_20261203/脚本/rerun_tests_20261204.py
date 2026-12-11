"""2026-12-04 补写 v0.32.4 记录时补跑的测试。只读项目：不改任何源码、测试和配置。

两份源码都解压到系统临时目录里新建的空目录，跑完整个删除：

  A. v0.32.4：../../转向输出提速_v0.32.5_20261204/v0.32.4_修改前.zip（v0.32.5 动手之前打包的 v0.32.4 源码）。
     跑车辆相关的测试文件（tests/test_vehicle_*.py）和这一版新增的 test_startup_errors.py、test_video_source.py。
  B. v0.32.3：本目录的 v0.32.3_修改前.zip。先收集它自己的同名测试文件（得到 v0.32.3 的项数），再把 A 的这些
     测试文件原样放进去，在 v0.32.3 的代码上跑：看 v0.32.4 的测试在修改前的代码上哪些失败。

    python rerun_tests_20261204.py          A 和 B 都跑
    python rerun_tests_20261204.py B        只跑 B（12-04 第一次运行时 A 跑完、B 中途因会话结束被终止，B 单独重跑）

本机没有 pytest-timeout：每次 pytest 整体限 1800 秒，单项超过 300 秒时 faulthandler 打出各线程的调用栈。

日志写到本目录的 测试日志/：补跑_v0.32.4快照_20261204.log、补跑_v0.32.4测试在v0.32.3代码上_20261204.log。
"""
from __future__ import annotations

import collections
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
SNAPSHOT = R.parent / "转向输出提速_v0.32.5_20261204" / "v0.32.4_修改前.zip"
V0323 = R / "v0.32.3_修改前.zip"
APP = "01_软件/rural_av_sim"
LOGS = R / "测试日志"
EXTRA = ("test_startup_errors.py", "test_video_source.py")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_files(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.startswith(f"{APP}/tests/") and n.count("/") == 3]
    return sorted(n for n in names if n.rsplit("/", 1)[1].startswith("test_vehicle_") or n.rsplit("/", 1)[1] in EXTRA)


def environment(temp: Path) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               QT_QPA_PLATFORM="offscreen", YOLO_CONFIG_DIR=str(temp / "ultralytics"))
    for name in ("RURALAV_RESOURCE_DIR", "RURALAV_TREE"):
        env.pop(name, None)
    return env


def pytest(cwd: Path, args: list[str], env: dict, timeout: float = 1800.) -> tuple[int | str, str, float]:
    """pytest-timeout is not installed here: a whole-run limit, plus faulthandler dumping the stacks of a test
    that runs longer than 300 s (a window that never closes on the old code would otherwise hang the run)."""
    start = time.monotonic()
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=300", *args]
    try:
        p = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        code, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        decode = lambda b: (b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or ""))
        code, stdout, stderr = f"超时（{timeout:.0f} 秒）被结束", decode(e.stdout), decode(e.stderr)
    out = stdout + ("\n--- stderr ---\n" + stderr if stderr.strip() else "")
    return code, out, time.monotonic() - start


def counts(collect_output: str) -> str:
    """Per-file numbers of collected tests, from the output of pytest --collect-only -q."""
    per_file = collections.Counter(line.split("::", 1)[0] for line in collect_output.splitlines() if "::" in line)
    total = [line for line in collect_output.splitlines() if "collected" in line or "error" in line.lower()]
    lines = [f"  {n:4d}  {name}" for name, n in sorted(per_file.items())]
    return "\n".join(lines + [f"  合计 {sum(per_file.values())} 项；pytest：{' / '.join(total[-2:])}"])


def header(title: str, source: Path, files: list[str], code: int, seconds: float, extra: str = "") -> str:
    return (f"# {title}\n"
            f"# 生成：{time.strftime('%Y-%m-%d %H:%M:%S')}，脚本 脚本/{Path(__file__).name}\n"
            f"# 源码：{source.relative_to(R.parent).as_posix()}（SHA-256 {sha(source)}），解压到临时空目录\n"
            f"# Python：{sys.version.split()[0]}；命令：python -m pytest -p no:cacheprovider -q -rfE --tb=short "
            f"[--continue-on-collection-errors] <下列文件>\n"
            f"# 测试文件：{', '.join(f.rsplit('/', 1)[1] for f in files)}\n"
            f"# 退出码 {code}，用时 {seconds:.0f} 秒\n" + extra + "\n")


def main(parts: set[str]) -> None:
    files = test_files(SNAPSHOT)
    rel = [f.split(f"{APP}/", 1)[1] for f in files]
    with tempfile.TemporaryDirectory(prefix="v0324_rerun_", ignore_cleanup_errors=True) as temp_name:
        temp = Path(temp_name)
        env = environment(temp)
        if "A" in parts:
            run_a(temp, env, files, rel)
        if "B" in parts:
            run_b(temp, env, files, rel)


def run_a(temp: Path, env: dict, files: list[str], rel: list[str]) -> None:
    if True:
        a = temp / "v0.32.4"
        with zipfile.ZipFile(SNAPSHOT) as z:
            z.extractall(a)
        _, collected_a, _ = pytest(a / APP, ["-q", "--collect-only", *rel], env)
        code_a, out_a, sec_a = pytest(a / APP, ["-q", "-rfE", "--tb=short", *rel], env)
        (LOGS / "补跑_v0.32.4快照_20261204.log").write_text(
            header("v0.32.4 快照上的车辆、启动出错和录像读取测试", SNAPSHOT, files, code_a, sec_a,
                   "# 各文件收集到的项数：\n" + counts(collected_a) + "\n") + out_a, "utf-8")
        print(f"A v0.32.4 snapshot: exit {code_a}, {sec_a:.0f} s")


def run_b(temp: Path, env: dict, files: list[str], rel: list[str]) -> None:
    if True:
        b = temp / "v0.32.3"
        with zipfile.ZipFile(V0323) as z:
            z.extractall(b)
        own = [r for r in rel if (b / APP / r).exists()]
        _, collected_own, _ = pytest(b / APP, ["-q", "--collect-only", *own], env)
        with zipfile.ZipFile(SNAPSHOT) as z:
            for f in files:
                (b / f).write_bytes(z.read(f))
        _, collected_b, _ = pytest(b / APP, ["-q", "--collect-only", "--continue-on-collection-errors", *rel], env)
        code_b, out_b, sec_b = pytest(b / APP, ["-q", "-rfE", "--tb=short", "--continue-on-collection-errors", *rel], env)
        (LOGS / "补跑_v0.32.4测试在v0.32.3代码上_20261204.log").write_text(
            header("v0.32.4 的这些测试文件放在 v0.32.3 的代码上", V0323, files, code_b, sec_b,
                   "# v0.32.3 自己的同名测试文件收集到的项数（换成 v0.32.4 的测试之前）：\n" + counts(collected_own)
                   + "\n# 换成 v0.32.4 的测试文件后收集到的项数：\n" + counts(collected_b) + "\n") + out_b, "utf-8")
        print(f"B v0.32.4 tests on v0.32.3 code: exit {code_b}, {sec_b:.0f} s")


if __name__ == "__main__":
    main(set(sys.argv[1:]) or {"A", "B"})
