"""Re-test against the real yunweb.exe with the periodic status query (v0.32.3).

  python yunweb_session.py            run from 01_软件/rural_av_sim

Starts 模拟软件/yunweb.exe, runs the sessions below and stops it again. Nothing of yunweb's own window is
read or stored (it shows every key pressed on this computer).

  A. Relay, uninterrupted. The simulated vehicle registers on yunweb as AutoID:255; `main.py vehicle check`,
     then `main.py vehicle run` on 25 s of a recording, by HTTP through the relay.
  B. Relay, the vehicle disappears: the simulated vehicle is closed while the run is cruising.
  C. The operator's saved set-up: UDP straight to yunweb's own port 8080, which only displays what arrives.
     C1 with the link alone and synthetic cruising frames: yunweb is killed, then started again.
     C2 `main.py vehicle run` on a recording; yunweb is killed while the run is cruising.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

APP = Path.cwd()
PROJECT = APP.parents[1]
RECORD = Path(__file__).resolve().parents[1] / "联调"
YUNWEB = PROJECT / "模拟软件" / "yunweb.exe"
VIDEO = PROJECT / "02_原始数据" / "行车录像" / "云E29415_1.mp4"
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


class Yunweb:
    def __init__(self):
        self.process, self.ran = None, 0.

    def start(self):
        info = subprocess.STARTUPINFO()
        info.dwFlags, info.wShowWindow = subprocess.STARTF_USESHOWWINDOW, 7      # minimised, not activated
        self.process, self.since = subprocess.Popen([str(YUNWEB)], cwd=YUNWEB.parent, startupinfo=info), time.monotonic()
        deadline = time.monotonic() + 15
        while not port_open(8080) and time.monotonic() < deadline:
            time.sleep(.2)
        say(f"yunweb.exe started (pid {self.process.pid}); TCP 8080 accepting: {port_open(8080)}")

    def kill(self):
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait(10)
            self.ran += time.monotonic() - self.since
        self.process = None


class Vehicle:
    """The project's simulated vehicle, in this process, registered on the relay."""

    def __init__(self, name):
        self.station = sim_vehicle.Station(RECORD / f"{name}_模拟车辆_指令记录.csv")
        self.said, self.name = [], name
        self.station.say = lambda text: self.said.append(f"{time.strftime('%H:%M:%S')}  {text}")
        self.thread = threading.Thread(target=sim_vehicle.serve_relay, args=(self.station, "127.0.0.1", 8080, "255"), daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 10
        while not any("注册为" in text for text in self.said) and time.monotonic() < deadline:
            time.sleep(.1)
        say(f"simulated vehicle registered on the relay: {any('注册为' in text for text in self.said)}")

    def close(self):
        self.station.stop.set()
        self.thread.join(5)
        vehicle = self.station.vehicle
        received = [text for _, text in vehicle.received]
        self.station.close()
        (RECORD / f"{self.name}_模拟车辆_终端输出.log").write_text("\n".join(self.said) + "\n", "utf8")
        say(f"simulated vehicle: {len(received)} commands received, of which AT+STA {received.count('AT+STA')}; "
            f"protocol violations {len(vehicle.violations)}, warnings {len(vehicle.warnings)}; final {vehicle.status()}")
        for problem in vehicle.violations + vehicle.warnings:
            say("    ! " + problem)
        return received


def cli(name, *arguments, wait=True):
    path = RECORD / f"{name}_软件输出.log"
    stream = path.open("w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "main.py", "vehicle", *arguments], cwd=APP, env=ENV, stdout=stream,
                               stderr=subprocess.STDOUT)
    if wait:
        code = process.wait(600)
        stream.close()
        return code, path.read_text("utf8", "replace")
    return process, stream, path


def keep_record(text, name):
    """Copy the software's own command record (its path is printed at the end of a run) next to the logs."""
    for line in text.splitlines():
        if "记录：" in line:
            source = Path(line.split("记录：", 1)[1].strip())
            if source.is_file():
                shutil.copyfile(source, RECORD / f"{name}_软件指令记录.csv")


def run_until_cruising_then(name, link_arguments, cut, what):
    process, stream, path = cli(name, "run", str(VIDEO), "--start", "900", "--end", "990", *link_arguments, "--live", wait=False)
    deadline = time.monotonic() + 180
    while "AT+C200" not in path.read_text("utf8", "replace") and time.monotonic() < deadline and process.poll() is None:
        time.sleep(.5)
    started = "AT+C200" in path.read_text("utf8", "replace")
    time.sleep(6.)                                             # cruising for a while
    still_running = process.poll() is None
    cut()
    at = time.monotonic()
    say(f"{what} (vehicle had started: {started}; run still going: {still_running})")
    try:
        code = process.wait(60)
        say(f"the run ended {time.monotonic() - at:.1f} s later with exit code {code}")
    except subprocess.TimeoutExpired:
        process.kill()
        code = None
        say("the run did not end within 60 s: killed")
    stream.close()
    text = path.read_text("utf8", "replace")
    for line in text.splitlines():
        if any(word in line for word in ("链路中断", "链路不通", "未连接", "端口", "ERR")):
            say("    software: " + line.strip()[:200])
    keep_record(text, name)
    return code


def session_c1():
    """The link alone against yunweb's UDP port, cruising on synthetic frames."""
    from ruralav.config import load_config
    from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput, VehicleTurn
    from ruralav.vehicle.link import VehicleLink

    cfg = load_config()
    cfg["vehicle"]["transport"].update(kind="udp", host="127.0.0.1", port=8080, dry_run=False)
    link = VehicleLink(cfg, log_dir=tempfile.mkdtemp(prefix="ruralav_yunweb_"))
    link.connect()
    shown, index, origin = [None], [0], [time.monotonic()]

    def cruise(seconds, label):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            turn = VehicleTurn(valid=True, angle_deg=0., measurement_kind="suggested", steering_ratio=15.)
            link.update(FrameResult(index[0], index[0] / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                                    steering_wheel_turn=turn))
            index[0] += 1
            state = link.snapshot()
            now = (state["connection_text"] + (f"：{state['error']}" if state["error"] and not state["usable"] else ""),
                   "自动输出开" if state["engaged"] else "自动输出关")
            if now != shown[0]:
                shown[0] = now
                say(f"    [{label}] {time.monotonic() - origin[0]:+5.1f} s  {' | '.join(now)}")
            time.sleep(.05)

    cruise(1.5, "connecting")
    link.set_auto(True)
    cruise(5., "cruising")
    yunweb.kill()
    origin[0] = time.monotonic()
    say("yunweb.exe killed (0.0 s)")
    cruise(6., "yunweb gone")
    yunweb.start()
    origin[0] = time.monotonic()
    cruise(5., "yunweb back")
    state = link.snapshot()
    say(f"    in the end: {state['connection_text']} | usable {state['usable']} | last reply {state['last_reply']!r} | "
        f"sent {state['sent']}, failed {state['failed']}")
    shutil.copyfile(link.log_path, RECORD / "C1_软件指令记录.csv")
    link.close()


if __name__ == "__main__":
    RECORD.mkdir(parents=True, exist_ok=True)
    kept = {name: (YUNWEB.parent / name).read_bytes() for name in ("yunweb.ini", "qrcode.html")}
    yunweb = Yunweb()
    try:
        say("==== A. relay, uninterrupted")
        yunweb.start()
        vehicle = Vehicle("A")
        relay = ("--transport", "http_relay", "--host", "127.0.0.1", "--port", "8080", "--auto-id", "255")
        code, text = cli("A_链路检查", "check", *relay, "--live")
        say(f"vehicle check: exit code {code}; " + " / ".join(line.strip() for line in text.splitlines() if line.strip())[:300])
        code, text = cli("A_录像联调", "run", str(VIDEO), "--start", "900", "--end", "925", *relay, "--live")
        say(f"vehicle run 900–925 s: exit code {code}; {[line.strip() for line in text.splitlines() if '已发' in line]}")
        say(f"    lines mentioning a lost link or an error: "
            f"{[line.strip()[:120] for line in text.splitlines() if '链路' in line and '中断' in line or ' ERR ' in line]}")
        keep_record(text, "A_录像联调")
        vehicle.close()

        say()
        say("==== B. relay, the simulated vehicle is closed while cruising")
        vehicle = Vehicle("B")
        run_until_cruising_then("B_录像联调_车辆消失", relay, vehicle.station.stop.set, "simulated vehicle closed")
        vehicle.close()

        say()
        say("==== C1. UDP to yunweb's port 8080, link alone: yunweb killed, then started again")
        session_c1()

        say()
        say("==== C2. UDP to yunweb's port 8080, `vehicle run`: yunweb killed while cruising")
        udp = ("--transport", "udp", "--host", "127.0.0.1", "--port", "8080")
        run_until_cruising_then("C2_录像联调_yunweb关闭", udp, yunweb.kill, "yunweb.exe killed")
    finally:
        yunweb.kill()
        for name, data in kept.items():
            if (YUNWEB.parent / name).read_bytes() != data:
                (YUNWEB.parent / name).write_bytes(data)
                say(f"模拟软件/{name} had been rewritten by yunweb: restored")
        say()
        say(f"yunweb.exe ran for {yunweb.ran:.0f} s in total and is stopped: {not port_open(8080)}")
        (RECORD / "yunweb联调_汇总.txt").write_text("\n".join(lines) + "\n", "utf8")
