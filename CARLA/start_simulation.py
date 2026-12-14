"""Start CARLA and the loopback AT-protocol adapter as one managed session."""
from __future__ import annotations

import argparse
import json
import os
import signal
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
CARLA_ROOT = Path(os.environ.get("RURALAV_CARLA_ROOT", str(ROOT))).expanduser().resolve()
RUNTIME = CARLA_ROOT / "runtime"
SERVER_DIR = PROJECT / "车载服务端"
CAPTURE_ROOT = PROJECT / "01_软件" / "rural_av_sim" / "outputs" / "carla_check"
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-client", action="store_true", help="相机首帧就绪后启动本地识别客户端")
    parser.add_argument("--local-lane", action="store_true", help="仅用相机识别本车道进行局部巡航")
    parser.add_argument("--offscreen", action="store_true",
                        help="隐藏 CARLA 窗口并降低分辨率，保留相机传感器渲染")
    parser.add_argument("--capture", action="store_true", help="保存仿真测试图像和逐帧行驶数据")
    parser.add_argument("--carla-spawn-index", type=int, default=83,
                        help="Town10HD_Opt 道路生成点编号；默认选远离路口的直路")
    args = parser.parse_args()

    if struct.calcsize("P") != 8:
        print("CARLA Python API requires 64-bit Python; select E:\\Python\\python.exe.")
        return 2

    executable = find_carla_executable()
    if executable is None:
        print(f"CARLA executable was not found under {RUNTIME}. Install this CARLA runtime first.")
        return 2
    if not (CARLA_ROOT / "PythonAPI" / "site-packages").is_dir():
        print(f"The local CARLA Python API is missing under {CARLA_ROOT}.")
        return 2
    if not (SERVER_DIR / "run.py").is_file():
        print(f"Vehicle server entry point is missing: {SERVER_DIR / 'run.py'}")
        return 2

    occupied = [port for port in (RPC_PORT, STREAM_PORT, COMMAND_PORT, 28090) if port_ready(port)]
    if occupied:
        print(f"Ports already in use: {', '.join(map(str, occupied))}. Close the other service and retry.")
        return 2

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    carla = server = client = None
    try:
        print(f"Starting CARLA: {executable}")
        carla_args = [str(executable), "-d3d12", "-windowed", "-quality-level=Low",
                      "-ResX=320", "-ResY=240", "-fps=5", "-nosound",
                      "-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1600"]
        startupinfo = None
        if args.offscreen and os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE
        display_mode = "hidden 320x240 window; 640x480 camera sensor rendering" if args.offscreen else \
            "320x240 window; 640x480 camera sensor rendering"
        print(f"CARLA mode: {display_mode}, Direct3D 12, low quality, 5 FPS, 1.6 GB texture pool, no sound. "
              "Vehicle controls bind to loopback only.")
        carla_started_at = time.time()
        carla = subprocess.Popen(
            carla_args,
            cwd=executable.parent, env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            startupinfo=startupinfo,
        )
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and carla.poll() is None:
            if port_ready(RPC_PORT):
                break
            time.sleep(0.5)
        else:
            crash = latest_carla_crash(carla_started_at)
            print("CARLA RPC did not become ready within 180 seconds; check its window and logs.")
            if crash:
                print(f"CARLA crash report: {crash}")
            return 1

        capture_dir = CAPTURE_ROOT / "rgb" / time.strftime("%Y%m%d_%H%M%S") if args.capture else None
        server = subprocess.Popen(
            [sys.executable, "run.py", "--carla", "--carla-rpc-port", str(RPC_PORT),
             "--carla-map", "Town10HD_Opt", "--carla-spawn-index", str(args.carla_spawn_index),
             *(["--carla-local-lane"] if args.local_lane else []),
             *(["--carla-capture-dir", str(capture_dir)] if capture_dir else []),
             "--carla-stream-port", str(STREAM_PORT), "--port", str(COMMAND_PORT),
             "--web-port", "28090", "--no-browser"],
            cwd=SERVER_DIR, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        print("Waiting for the CARLA camera to publish its first frame...")
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if server.poll() is not None:
                print(f"Vehicle server exited with code {server.returncode}.")
                return int(server.returncode or 1)
            ready, detail = stream_ready()
            if ready:
                print(f"Camera ready: http://127.0.0.1:{STREAM_PORT}/video ({detail})")
                if capture_dir:
                    print(f"CARLA route RGB capture: {capture_dir}")
                print(f"AT TCP endpoint: 127.0.0.1:{COMMAND_PORT}; server console: http://127.0.0.1:28090/")
                try:
                    webbrowser.open_new_tab("http://127.0.0.1:28090/")
                except OSError as exc:
                    print(f"Could not open the vehicle server page automatically: {exc}")
                if args.with_client:
                    client_dir = PROJECT / "01_软件" / "rural_av_sim"
                    client_script = client_dir / "main.py"
                    client_python = find_client_python()
                    client_args = [str(client_python), str(client_script), "live",
                                   f"http://127.0.0.1:{STREAM_PORT}/video", "--speed", "10",
                                   "--no-record", "--connect-vehicle", "--autoplay", "--config",
                                   str(ROOT / ("client_lane.yaml" if args.local_lane else "client_carla.yaml"))]
                    print("Starting the local client with the CARLA camera and automatic status connection...")
                    client = subprocess.Popen(
                        client_args, cwd=client_dir, env=env,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                    )
                    print("Live analysis uses CARLA speed feedback. Enable automatic output in the vehicle panel to start driving.")
                else:
                    print("Next, run 启动识别客户端.cmd. Connect in its vehicle panel; enable automatic output manually.")
                print("Press Ctrl+C here to park, close the client and server, and then close CARLA.")
                while carla.poll() is None and server.poll() is None and (client is None or client.poll() is None):
                    time.sleep(0.25)
                if carla.poll() is not None:
                    print(f"CARLA exited with code {carla.returncode}.")
                if server.poll() is not None:
                    print(f"Vehicle server exited with code {server.returncode}.")
                if client is not None and client.poll() is not None:
                    print(f"Client exited with code {client.returncode}.")
                return int(server.returncode or carla.returncode or (client.returncode if client else 0) or 0)
            time.sleep(0.5)
        print("The camera stream did not produce a frame within 90 seconds.")
        return 1
    except KeyboardInterrupt:
        print("Stopping the simulation session...")
        return 0
    finally:
        stop_process(client)
        stop_process(server, graceful=True)
        stop_process(carla)


if __name__ == "__main__":
    raise SystemExit(main())
