"""Reproduce: the vehicle is cruising under auto output and the link goes away. How long until the software says so?

Run from 01_软件/rural_av_sim:  python <this file>

Two real UDP peers on this machine, both driven with the shipped default timing:
  A. a receiver that never answers, like yunweb's UDP port (it only shows what it receives). After 6 s of
     cruising the receiver is closed (the program is shut), 8 s later it is started again.
  B. the simulated vehicle (tools/sim_vehicle.py), which answers AT+STA. After 6 s of cruising it goes deaf
     without closing its port (radio outage: datagrams vanish, nothing is rejected), 8 s later it hears again.
For each: every change of what the vehicle window would show, in seconds from the moment the link went away.
"""
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from ruralav.config import load_config  # noqa: E402
from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput, VehicleTurn  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.simulator import SimulatedVehicle  # noqa: E402

CRUISE_S, OUTAGE_S, AFTER_S = 6., 8., 5.


class Peer:
    """A UDP endpoint: `answers` -> replies to AT+STA like the simulated vehicle; `deaf` -> drops what arrives."""

    def __init__(self, answers: bool):
        self.answers, self.deaf, self.vehicle, self.received = answers, False, SimulatedVehicle(), []
        self.sock, self.thread, self.port = None, None, None
        self.stop = threading.Event()

    def open(self):
        self.stop.clear()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", self.port or 0))
        self.port = self.sock.getsockname()[1]
        self.sock.settimeout(.1)
        self.thread = threading.Thread(target=self._serve, args=(self.sock,), daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(2)
        self.sock.close()

    def _serve(self, sock):
        while not self.stop.is_set():
            try:
                data, peer = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                continue
            if self.deaf:
                continue
            for line in data.decode("ascii", "replace").replace("\n", "\r").split("\r"):
                if line.strip():
                    self.received.append((time.monotonic(), line.strip()))
                    reply = self.vehicle.handle(line, time.monotonic())
                    if reply and self.answers:
                        sock.sendto(reply.encode("ascii") + b"\r\n", peer)


def frame(idx):
    turn = VehicleTurn(valid=True, angle_deg=0., measurement_kind="suggested", steering_ratio=15.)
    return FrameResult(idx, idx / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"), steering_wheel_turn=turn)


def run(title: str, peer: Peer, cut, restore) -> None:
    peer.open()
    cfg = load_config()                                       # the shipped defaults
    cfg["vehicle"]["transport"].update(kind="udp", host="127.0.0.1", port=peer.port, dry_run=False)
    link = VehicleLink(cfg, log_dir=tempfile.mkdtemp(prefix="ruralav_repro_"))
    print(f"--- {title}  (status_interval_s = {cfg['vehicle']['timing']['status_interval_s']})")
    link.connect()
    deadline = time.monotonic() + 3
    while not link.snapshot()["usable"] and time.monotonic() < deadline:
        time.sleep(.02)
    link.set_auto(True)
    shown, index, origin = None, 0, [None]

    def step(seconds, label):
        nonlocal shown, index
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            link.update(frame(index))
            index += 1
            state = link.snapshot()
            now = (state["connection_text"] + (f"：{state['error']}" if state["error"] and not state["usable"] else ""),
                   "自动输出开" if state["engaged"] else "自动输出关", state["motion"])
            if now != shown:
                shown = now
                at = "" if origin[0] is None else f"{time.monotonic() - origin[0]:+5.1f} s  "
                print(f"  [{label}] {at}{' | '.join(now)}")
            time.sleep(.05)

    step(CRUISE_S, "cruising")
    mark = len(peer.received)
    cut()
    origin[0] = time.monotonic()
    print(f"  ==== link away (0.0 s); commands the peer had received while cruising: {mark}")
    step(OUTAGE_S, "link away")
    state = link.snapshot()
    print(f"  after {OUTAGE_S:.0f} s without a link the window shows: {state['connection_text']}"
          f" | usable {state['usable']} | auto output {state['engaged']}")
    restore()
    print(f"  ==== link back ({time.monotonic() - origin[0]:+.1f} s)")
    step(AFTER_S, "link back")
    received = [text for _, text in peer.received]
    print(f"  commands received in total: {len(received)}, of which AT+STA: {received.count('AT+STA')}")
    link.close()
    peer.close()


if __name__ == "__main__":
    silent = Peer(answers=False)
    run("A. UDP to a receiver that never answers; the receiver is closed, then started again", silent, silent.close, silent.open)
    vehicle = Peer(answers=True)
    run("B. UDP to a vehicle that answers AT+STA; it goes deaf (port stays open), then hears again", vehicle,
        lambda: setattr(vehicle, "deaf", True), lambda: setattr(vehicle, "deaf", False))
