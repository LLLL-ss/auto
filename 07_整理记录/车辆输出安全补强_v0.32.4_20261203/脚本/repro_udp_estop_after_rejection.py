"""UDP direct link: how long an emergency stop takes to reach a peer that has just come back.

Real UDP sockets on 127.0.0.1, the project's VehicleLink with its default timing, no log file.
The peer never answers (like the yunweb UDP port): the link can only tell whether a program is listening.

  control   the peer is listening all the time; press the emergency stop.
  case      the peer program is closed, the link notices ("链路不通"); the program is started again and the
            emergency stop is pressed right after the link's next status query went to the closed port.

Measured: time from emergency_stop() to the arrival of AT+B1 at the peer, and what the transport returned
for the first attempt.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(APP))

from ruralav import __version__  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.vehicle import protocol  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.transport import UdpTransport  # noqa: E402


class Peer:
    """A program that receives datagrams on a port and never answers."""

    def __init__(self, port: int = 0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(.05)
        self.port = self.sock.getsockname()[1]
        self.received: list[tuple[float, str]] = []
        self._stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self._stop:
            try:
                data, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            self.received.append((time.monotonic(), data.decode("ascii", "replace").strip()))

    def close(self):
        self._stop = True
        self.thread.join()
        self.sock.close()

    def arrival(self, text: str, after: float):
        return next((t for t, line in self.received if line == text and t >= after), None)


def wait(condition, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(.005)
    return False


def make_link(port: int) -> VehicleLink:
    cfg = load_config(None, overrides={"vehicle": {"transport": {
        "kind": "udp", "host": "127.0.0.1", "port": port, "dry_run": False}}})
    return VehicleLink(cfg, log_dir=None)


def transport_level() -> None:
    print("== transport alone ==")
    closed = Peer()
    port = closed.port
    closed.close()                                   # nothing listens on this port now
    transport = UdpTransport({"host": "127.0.0.1", "port": port})
    print("status query to the closed port:", transport.send(protocol.STATUS_POLL))
    time.sleep(.1)                                   # the port-unreachable report arrives
    peer = Peer(port)                                # the program is started again
    first = transport.send(protocol.EMERGENCY_STOP)
    time.sleep(.1)
    print("emergency stop, first send():", first)
    print("  datagrams at the peer after it:", [line for _, line in peer.received])
    second = transport.send(protocol.EMERGENCY_STOP)
    time.sleep(.1)
    print("emergency stop, second send():", second)
    print("  datagrams at the peer after it:", [line for _, line in peer.received])
    transport.close()
    peer.close()


def link_level(repeats: int = 5) -> None:
    print("== link, control: peer listening all the time ==")
    for _ in range(repeats):
        peer = Peer()
        link = make_link(peer.port)
        link.connect()
        assert wait(lambda: link.snapshot()["connection"] == "sent", 5.), link.snapshot()["connection_text"]
        time.sleep(.3)
        pressed = time.monotonic()
        link.emergency_stop()
        wait(lambda: peer.arrival("AT+B1", pressed) is not None, 3.)
        arrived = peer.arrival("AT+B1", pressed)
        print(f"  AT+B1 arrived after {'%.0f ms' % ((arrived-pressed)*1e3) if arrived else 'never (3 s)'}")
        link.reset_emergency()
        link.close(1.)
        peer.close()

    print("== link, case: peer closed, noticed, started again; stop pressed right after the next query ==")
    for _ in range(repeats):
        peer = Peer()
        port = peer.port
        link = make_link(port)
        link.connect()
        assert wait(lambda: link.snapshot()["connection"] == "sent", 5.), link.snapshot()["connection_text"]
        peer.close()
        assert wait(lambda: link.snapshot()["connection"] == "unreachable", 6.), link.snapshot()["connection_text"]
        count = link.snapshot()["sent"]
        assert wait(lambda: link.snapshot()["sent"] > count, 3.)        # a status query just left for the closed port
        time.sleep(.05)
        peer = Peer(port)                                               # the program is running again
        pressed = time.monotonic()
        link.emergency_stop()
        wait(lambda: peer.arrival("AT+B1", pressed) is not None, 3.)
        arrived = peer.arrival("AT+B1", pressed)
        errors = [event for event in link.snapshot()["events"] if event[1] == "ERR" and event[2] == "AT+B1"]
        print(f"  AT+B1 arrived after {'%.0f ms' % ((arrived-pressed)*1e3) if arrived else 'never (3 s)'};"
              f" first attempt: {errors[-1][4] if errors else 'sent'}")
        link.reset_emergency()
        link.close(1.)
        peer.close()


if __name__ == "__main__":
    print(f"ruralav {__version__}")
    transport_level()
    link_level()
