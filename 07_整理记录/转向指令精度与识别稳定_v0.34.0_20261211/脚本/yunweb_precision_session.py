"""Real yunweb.exe + the project's simulated vehicle, with the v0.34.0 precision columns (run from 01_软件/rural_av_sim).

  python yunweb_precision_session.py [--video 云E29415_1] [--start 55] [--end 95]

Same set-up as session A of 链路中断检测与算法审核_v0.32.3_20261202/脚本/yunweb_session.py: 模拟软件/yunweb.exe is started
(minimised; nothing of its window is read or stored), the simulated vehicle (tools/sim_vehicle.py) registers on its
relay as AutoID:255, `main.py vehicle check` and `main.py vehicle run <video> --start --end` go through the relay to
127.0.0.1:8080 (never to the vehicle address of the protocol). yunweb is stopped at the end and its files restored
if it rewrote them.

Checked afterwards and written to 联调/yunweb精度联调_汇总.txt:
  - the steering commands the software logged as sent == the steering commands the simulated vehicle received;
  - protocol violations / warnings of the simulated vehicle;
  - from the software's FRAME rows: continuous goal vs the integer sent (steer_track_err) and vs the integer goal
    (steer_round_err), mean |.|, 90 %, max; and the steering the vehicle had at each frame (from its own record)
    against steer_sent_units.
"""
import argparse
import csv
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

APP = Path.cwd()
PROJECT = APP.parents[1]
RECORD = Path(__file__).resolve().parents[1] / "联调"
YUNWEB = PROJECT / "模拟软件" / "yunweb.exe"
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
sys.path.insert(0, str(APP))

from tools import sim_vehicle  # noqa: E402

lines = []


def say(text=""):
    stamp = time.strftime("%H:%M:%S")
    lines.append(f"{stamp}  {text}" if text else "")
    print(lines[-1], flush=True)


def port_open(port, timeout=.3):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def steer_value(text):
    return 0 if text == "AT+TM" else int(text[5:]) * (1 if text[4] == "L" else -1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", default="云E29415_1")
    a.add_argument("--start", default="55")
    a.add_argument("--end", default="95")
    args = a.parse_args()
    video = PROJECT / "02_原始数据" / "行车录像" / f"{args.video}.mp4"
    RECORD.mkdir(parents=True, exist_ok=True)
    if port_open(8080):
        raise SystemExit("port 8080 is already in use: close the other program first")
    kept = {name: (YUNWEB.parent / name).read_bytes() for name in ("yunweb.ini", "qrcode.html")}
    info = subprocess.STARTUPINFO()
    info.dwFlags, info.wShowWindow = subprocess.STARTF_USESHOWWINDOW, 7
    # yunweb.exe asks for elevation (WinError 740 from a normal shell). It is started as the invoking user instead
    # (RunAsInvoker: fewer rights, never more); the relay only needs a local TCP port.
    yunweb = subprocess.Popen([str(YUNWEB)], cwd=YUNWEB.parent, startupinfo=info,
                              env=dict(os.environ, __COMPAT_LAYER="RunAsInvoker"))
    started = time.monotonic()
    station = None
    try:
        deadline = time.monotonic() + 15
        while not port_open(8080) and time.monotonic() < deadline:
            time.sleep(.2)
        say(f"yunweb.exe started (pid {yunweb.pid}); TCP 8080 accepting: {port_open(8080)}")
        station = sim_vehicle.Station(RECORD / "模拟车辆_指令记录.csv")
        said = []
        station.say = lambda text: said.append(f"{time.strftime('%H:%M:%S')}  {text}")
        thread = threading.Thread(target=sim_vehicle.serve_relay, args=(station, "127.0.0.1", 8080, "255"), daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not any("注册为" in text for text in said) and time.monotonic() < deadline:
            time.sleep(.1)
        say(f"simulated vehicle registered on the relay: {any('注册为' in text for text in said)}")
        relay = ("--transport", "http_relay", "--host", "127.0.0.1", "--port", "8080", "--auto-id", "255", "--live")
        out = {}
        for name, cmd in (("链路检查", ["check", *relay]),
                          ("录像联调", ["run", str(video), "--start", args.start, "--end", args.end, *relay])):
            path = RECORD / f"{name}_软件输出.log"
            with path.open("w", encoding="utf-8") as stream:
                code = subprocess.call([sys.executable, "main.py", "vehicle", *cmd], cwd=APP, env=ENV, stdout=stream,
                                       stderr=subprocess.STDOUT, timeout=1800)
            out[name] = path.read_text("utf8", "replace")
            say(f"vehicle {cmd[0]}: exit code {code}")
        record = None
        for line in out["录像联调"].splitlines():
            if "记录：" in line:
                source = Path(line.split("记录：", 1)[1].strip())
                if source.is_file():
                    record = RECORD / "软件指令记录.csv"
                    shutil.copyfile(source, record)
        station.stop.set()
        thread.join(5)
        vehicle = station.vehicle
        received = list(vehicle.received)
        station.close()
        (RECORD / "模拟车辆_终端输出.log").write_text("\n".join(said) + "\n", "utf8")
        say(f"simulated vehicle: {len(received)} commands received (AT+STA {sum(t == 'AT+STA' for _, t in received)}); "
            f"protocol violations {len(vehicle.violations)}, warnings {len(vehicle.warnings)}; final {vehicle.status()}")
        for problem in vehicle.violations + vehicle.warnings:
            say("    ! " + problem)
        if record is None:
            say("no command record of the software found")
            return
        rows = list(csv.DictReader(record.open(encoding="utf-8-sig")))
        sent = [row["command"] for row in rows if row["event"] == "TX" and row["ok"] == "1"]
        got = [text for _, text in received]
        steer_sent = [x for x in sent if x.startswith("AT+T")]
        steer_got = [x for x in got if x.startswith("AT+T")]
        say(f"software logged {len(sent)} commands sent ({len(steer_sent)} steering); vehicle received {len(got)} "
            f"({len(steer_got)} steering); steering identical in order: {steer_sent == steer_got}; "
            f"all commands identical in order: {sent == got}")
        frames = [row for row in rows if row["event"] == "FRAME" and row["steer_units_exact"] != ""]
        say(f"FRAME rows with a steering goal: {len(frames)}")
        if frames:
            for key, text in (("steer_round_err", "连续期望（限幅后）− 取整目标"), ("steer_track_err", "连续期望（限幅后）− 已发出")):
                v = np.abs([float(row[key]) for row in frames if row[key] != ""])
                if len(v):
                    say(f"    {text}: mean |.| {v.mean():.3f}, 90% {np.quantile(v, .9):.2f}, max {v.max():.2f} units "
                        f"({len(v)} frames)")
            moving = [row for row in frames if row["steer_sent_units"] != ""]
            value = 0
            at, k, agree = [(t, steer_value(x)) for t, x in received if x.startswith("AT+T")], 0, 0
            # The vehicle's own steering at the moment of each frame row, matched by order of the software's TX rows.
            for row in rows:
                if row["event"] == "TX" and row["command"].startswith("AT+T"):
                    value = steer_value(row["command"])
                if row in moving and str(value) == row["steer_sent_units"]:
                    agree += 1
            say(f"    steer_sent_units equal to the last steering command logged before the row: {agree} / {len(moving)}")
            largest = max(frames, key=lambda row: abs(float(row["steer_units_exact"])))
            say(f"    largest goal: {largest['steer_units_exact']} units ({largest['steer_wheel_deg']} deg steering wheel) "
                f"→ goal {largest['steer_goal_units']}, sent {largest['steer_sent_units']}")
    finally:
        if station is not None:
            station.stop.set()
        if yunweb.poll() is None:
            yunweb.kill()
            yunweb.wait(10)
        for name, data in kept.items():
            if (YUNWEB.parent / name).read_bytes() != data:
                (YUNWEB.parent / name).write_bytes(data)
                say(f"模拟软件/{name} had been rewritten by yunweb: restored")
        say(f"yunweb.exe ran for {time.monotonic() - started:.0f} s and is stopped: {not port_open(8080)}")
        (RECORD / "yunweb精度联调_汇总.txt").write_text("\n".join(lines) + "\n", "utf8")


if __name__ == "__main__":
    main()
