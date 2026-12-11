"""Start the collected project using paths relative to this folder."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "01_软件" / "rural_av_sim"
VIDEOS = ROOT / "02_原始数据" / "行车录像"
LOGS = ROOT / "07_整理记录" / "运行日志"


def main() -> int:
    parser = argparse.ArgumentParser(description="启动整理后的行车视频分析项目")
    parser.add_argument("video", nargs="?", help="可选：要打开的视频路径")
    performance = parser.add_mutually_exclusive_group()
    performance.add_argument("--cpu", action="store_true", help="使用 CPU 降级配置")
    performance.add_argument("--fast", action="store_true", help="使用 B0 模型的 GPU 快速模式")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--info", action="store_true", help="在终端核实录像、模型和相机配置")
    modes.add_argument("--empty", action="store_true", help="只打开软件，不预选录像")
    modes.add_argument("--reproduce", action="store_true", help="用整理后的四段录像运行原项目全部实验脚本")
    modes.add_argument("--sim-vehicle", action="store_true",
                       help="启动联调用的模拟车辆：注册到本机 yunweb 中继（127.0.0.1:8080），并监听 UDP 8002")
    args = parser.parse_args()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["YOLO_CONFIG_DIR"] = str(LOGS / "ultralytics")
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.reproduce:
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(APP / "tools" / "run_all.ps1"), "-VideoDir", str(VIDEOS)]
        return subprocess.run(command, cwd=APP, env=env).returncode
    if args.sim_vehicle:
        interpreter = Path(sys.executable)
        if interpreter.name.lower() == "pythonw.exe":
            interpreter = interpreter.with_name("python.exe")
        command = [str(interpreter), str(APP / "tools" / "sim_vehicle.py"), "--relay", "127.0.0.1:8080", "--udp", "8002"]
        return subprocess.run(command, cwd=APP, env=env).returncode
    available = sorted(VIDEOS.glob("*.mp4"))
    video = Path(args.video).expanduser().resolve() if args.video else (available[0] if available else None)
    if not args.empty and (video is None or not video.is_file()):
        parser.error("找不到录像；请检查 02_原始数据/行车录像，或提供视频路径。")
    interpreter = Path(sys.executable)
    if args.info and interpreter.name.lower() == "pythonw.exe":
        interpreter = interpreter.with_name("python.exe")
    command = [str(interpreter), str(APP / "main.py"), "info" if args.info else "gui"]
    if not args.empty:
        command.append(str(video))
    if args.cpu:
        command.extend(["--config", "configs/cpu.yaml"])
    elif args.fast:
        command.extend(["--config", "configs/fast.yaml"])
    if args.info:
        print(f"Project: {APP}", flush=True)
        print(f"Video: {video}", flush=True)
        return subprocess.run(command, cwd=APP, env=env).returncode
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with (LOGS / f"gui_{stamp}.log").open("w", encoding="utf-8") as log:
        subprocess.Popen(command, cwd=APP, env=env, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
