"""The link drops while the vehicle cruises under automatic output, and comes back. What does the vehicle get?

Real UDP sockets on 127.0.0.1, the project's VehicleLink with its default timing, no log file. The peer is the
project's simulated vehicle (tools/sim_vehicle.py): it answers AT+STA and keeps its state while its socket is
closed, the way a vehicle keeps following its last command while the radio link is down.

  1. connect, enable automatic output, feed frames that say "正常" with a steering suggestion: the vehicle starts;
  2. the vehicle's socket is closed for 5 s (frames keep arriving);
  3. the socket is opened again; frames keep arriving for another 6 s. Nobody touches the software.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(APP))

from ruralav import __version__  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput, VehicleTurn  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from tools import sim_vehicle  # noqa: E402


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def frame(idx: int, t: float) -> FrameResult:
    turn = VehicleTurn(valid=True, angle_deg=30., measurement_kind="suggested", steering_ratio=15.)
    return FrameResult(idx, t, RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"), steering_wheel_turn=turn)


class Feeder:
    """Frames at 10 per second, as playback delivers them."""

    def __init__(self, link):
        self.link, self.index = link, 0

    def run(self, seconds: float, watch=None):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.link.update(frame(self.index, self.index / 10.))
            self.index += 1
            if watch is not None:
                watch()
            time.sleep(.1)


def main() -> None:
    port = free_port()
    station = sim_vehicle.Station(quiet=True)
    said = []
    station.say = said.append

    def listen():
        station.stop.clear()
        thread = threading.Thread(target=sim_vehicle.serve_udp, args=(station, port), daemon=True)
        thread.start()
        deadline = time.monotonic() + 3.
        while not any("等待指令" in line for line in said) and time.monotonic() < deadline:
            time.sleep(.01)
        said.clear()
        return thread

    def close(thread):
        station.stop.set()
        thread.join(3.)

    cfg = load_config(None, overrides={"vehicle": {"transport": {
        "kind": "udp", "host": "127.0.0.1", "port": port, "dry_run": False}}})
    link = VehicleLink(cfg, log_dir=None)
    print(f"ruralav {__version__}; UDP 127.0.0.1:{port}; default timing")
    thread = listen()
    link.connect()
    deadline = time.monotonic() + 5.
    while link.snapshot()["connection"] != "online" and time.monotonic() < deadline:
        time.sleep(.02)
    print("link:", link.snapshot()["connection_text"])
    feeder = Feeder(link)
    link.set_auto(True)
    feeder.run(6.)
    vehicle = station.vehicle
    print("after 6 s of frames, the vehicle:", vehicle.status())

    seen, t0 = [], time.monotonic()

    def watch():
        state = link.snapshot()
        entry = (state["connection_text"], state["engaged"])
        if not seen or seen[-1][1:] != entry:
            seen.append((round(time.monotonic() - t0, 1), *entry))

    received = len(vehicle.received)
    close(thread)
    print("-- the vehicle's socket is closed; frames keep arriving for 5 s")
    feeder.run(5., watch)
    vehicle.advance(time.monotonic())
    print("   link as the window shows it (seconds after the drop, state, automatic output on):", seen)
    print("   the vehicle meanwhile, following its last commands:", vehicle.status())
    thread = listen()
    print("-- the socket is open again; frames keep arriving for 6 s; nobody touches the software")
    seen.clear()
    t0 = time.monotonic()
    feeder.run(6., watch)
    vehicle.advance(time.monotonic())
    after = [text for _, text in vehicle.received[received:] if text != "AT+STA"]
    print("   link as the window shows it (seconds after the return, state, automatic output on):", seen)
    print("   commands the vehicle received after the link returned (AT+STA left out):", after or "none")
    print("   the vehicle 6 s after the link returned:", vehicle.status())
    print("   what the window shows as the current action:", link.snapshot()["note"])
    link.close(4.)
    close(thread)
    print("protocol check by the simulated vehicle:", len(vehicle.violations), "violations,", len(vehicle.warnings), "warnings")


if __name__ == "__main__":
    main()
