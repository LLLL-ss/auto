"""Mechanism behind the intermittent failure of
tests/test_vehicle_link.py::test_udp_sends_one_cr_terminated_datagram_per_command_and_reads_the_status_reply.

The test waits for the simulated vehicle by binding the same UDP port itself (udp_listening). Here the probe
holds the port at the moment the simulated vehicle binds, which the test does for an instant every 10 ms.

Run from 01_软件/rural_av_sim:  python <this file>
"""
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from tools import sim_vehicle  # noqa: E402


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def udp_listening(port):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return True
    return False


def main():
    station = sim_vehicle.Station(quiet=True)
    said = []
    station.say = said.append
    port = free_port()
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("0.0.0.0", port))                # the probe of udp_listening(), caught in the act
    thread = threading.Thread(target=sim_vehicle.serve_udp, args=(station, port), daemon=True)
    thread.start()
    thread.join(2)
    probe.close()
    print("simulated vehicle thread still serving:", thread.is_alive())
    print("simulated vehicle said:", [text.replace(str(port), "<port>") for text in said])
    time.sleep(.3)
    print("udp_listening() afterwards:", udp_listening(port), "-> the test waits 5 s and fails")
    station.stop.set()


if __name__ == "__main__":
    main()
