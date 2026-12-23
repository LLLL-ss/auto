"""Start CARLA and the loopback AT-protocol adapter as one managed session."""
from __future__ import annotations

import json
import os
import signal
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent


def carla_root() -> Path:
    return Path(os.environ.get('RURALAV_CARLA_ROOT') or ROOT.parent / 'CARLA_0.9.16').expanduser().resolve()


CARLA_ROOT = carla_root()
RUNTIME = CARLA_ROOT / "runtime"
SERVER_DIR = PROJECT / "车载服务端"
CAPTURE_ROOT = PROJECT / "测试&运行缓存" / "测试结果" / "carla_check"
RPC_PORT = 2000
STREAM_PORT = 18080
COMMAND_PORT = 28002


def find_carla_executable() -> Path | None:
    shipping = sorted(RUNTIME.rglob("Carla*-Win64-Shipping.exe"))
    if shipping:
        return shipping[0]
    for name in ("CarlaUnreal.exe", "CarlaUE5.exe", "CarlaUE4.exe"):
        matches = sorted(RUNTIME.rglob(name))
        if matches:
            return matches[0]
    return None


def find_client_python() -> Path:
    candidates = []
    python_home = os.environ.get("PYTHON_HOME")
    if python_home:
        candidates.append(Path(python_home) / "python.exe")
    candidates.extend((Path(r"E:\Python\python.exe"), Path(shutil.which("python.exe") or "")))
    return next((path for path in candidates if path.is_file()), Path(sys.executable))


def port_ready(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def stream_ready() -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{STREAM_PORT}/healthz", timeout=2.0) as response:
            data = json.loads(response.read().decode("utf-8"))
            return bool(data.get("ok") and data.get("frames", 0) > 0), str(data)
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError):
        return False, ""


def latest_carla_crash(started_at: float) -> str:
    crash_root = Path(os.environ.get("LOCALAPPDATA", "")) / "CarlaUE4" / "Saved" / "Crashes"
    if not crash_root.is_dir():
        return ""
    crashes = sorted(crash_root.glob("*/CrashContext.runtime-xml"),
                     key=lambda path: path.stat().st_mtime, reverse=True)
    for context in crashes:
        try:
            if context.stat().st_mtime < started_at:
                return ""
            error = ET.parse(context).findtext(".//ErrorMessage", "").strip()
            return " ".join(error.split())
        except (OSError, ET.ParseError):
            continue
    return ""


def stop_process(process: subprocess.Popen | None, graceful: bool = False) -> None:
    if process is None or process.poll() is not None:
        return
    if graceful and os.name == "nt":
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            process.wait(timeout=8)
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main() -> int:
    """Run the standalone simulator through the same launcher as the desktop app."""
    from traffic import start

    args = sys.argv[1:]
    # Keep the old entry's quiet road and optional client. Use the normal
    # camera-only mode unless the operator explicitly selects the route UI.
    defaults = ['--vehicles', '0', '--walkers', '0']
    if '--with-client' not in args:
        defaults.append('--no-client')
    if not {'--route', '--local-lane', '--live-vision'}.intersection(args):
        defaults.append('--live-vision')
    return start.main([*defaults, *args])


if __name__ == '__main__':
    api_python = CARLA_ROOT / 'venv' / 'Scripts' / 'python.exe'
    if api_python.is_file() and Path(sys.executable).resolve() != api_python.resolve():
        raise SystemExit(subprocess.call([str(api_python), '-B', __file__, *sys.argv[1:]]))
    raise SystemExit(main())
