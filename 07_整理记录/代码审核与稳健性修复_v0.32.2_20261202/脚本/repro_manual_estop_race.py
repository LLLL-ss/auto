"""Reproduce: a manual command is in flight when the operator presses emergency stop (or enables auto output).

Run from 01_软件/rural_av_sim:  python <this file>
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from ruralav.config import load_config  # noqa: E402
from ruralav.vehicle import protocol  # noqa: E402
from ruralav.vehicle.controller import VehicleController  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.transport import SendResult  # noqa: E402


def controller_level(action: str) -> str:
    controller = VehicleController(load_config()["vehicle"])
    controller.send_manual(protocol.START)
    command = controller.poll(0.)
    assert command is protocol.START
    getattr(controller, action)(0.01)          # arrives while the datagram / HTTP request is still in flight
    try:
        controller.sent(0.02)
    except Exception as exc:                   # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return f"ok, next command: {controller.poll(0.03)}"


class SlowTransport:
    """A relay round trip takes a while; the operator acts during it."""
    kind, confirms_delivery = "tcp", True

    def __init__(self):
        self.sent, self.slow = [], threading.Event()

    def describe(self):
        return "slow test link"

    def send(self, command):
        if command.kind == "start":
            self.slow.set()
            time.sleep(.3)
        self.sent.append(command.text)
        return SendResult(True)

    def read_reply(self):
        return ""

    def close(self):
        pass


def link_level() -> str:
    cfg = load_config()
    cfg["vehicle"]["timing"]["command_interval_s"] = .02
    transport = SlowTransport()
    link = VehicleLink(cfg, transport)
    link.connect()
    deadline = time.monotonic() + 3
    while link.snapshot()["connection"] != "online" and time.monotonic() < deadline:
        time.sleep(.01)
    link.send_manual("C200")
    transport.slow.wait(3)
    link.emergency_stop()                      # operator presses Esc while AT+C200 is on its way
    time.sleep(1.)
    alive = link._thread.is_alive()
    state = link.snapshot()
    text = (f"thread alive={alive}; sent={transport.sent}; connection={state['connection']}; "
            f"estop_latched={state['estop_latched']}; busy={state['busy']}; note={state['note']}")
    link._stop = True
    return text


if __name__ == "__main__":
    for name in ("emergency_stop", "engage"):
        print(f"controller: manual AT+C200 in flight, then {name}() -> {controller_level(name)}")
    print("link:", link_level())
