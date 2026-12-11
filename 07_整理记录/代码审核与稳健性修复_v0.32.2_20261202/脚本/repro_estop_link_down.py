"""Reproduce: the vehicle is rolling under auto output, the link drops, and the operator presses
emergency stop while it is down. The link comes back a moment later. Does AT+B1 ever reach the vehicle?

Run from 01_软件/rural_av_sim:  python <this file>
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path.cwd()))

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ruralav.config import load_config  # noqa: E402
from ruralav.gui import vehicle_panel  # noqa: E402
from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput, VehicleTurn  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.transport import SendResult  # noqa: E402


class Switchable:
    """A link that confirms delivery (TCP, relay) and can be cut and restored."""
    kind, confirms_delivery = "tcp", True

    def __init__(self):
        self.delivered, self.attempts_while_down, self.down = [], [], False

    def describe(self):
        return "test link"

    def send(self, command):
        if self.down:
            self.attempts_while_down.append(command.text)
            return SendResult(False, error="测试：链路断开")
        self.delivered.append(command.text)
        return SendResult(True)

    def read_reply(self):
        return ""

    def close(self):
        pass


def frame(idx, t):
    turn = VehicleTurn(valid=True, angle_deg=0., measurement_kind="suggested", steering_ratio=15.)
    return FrameResult(idx, t, RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"), steering_wheel_turn=turn)


def main():
    app = QApplication.instance() or QApplication([])
    cfg = load_config()
    cfg["vehicle"]["timing"].update(command_interval_s=.02, watchdog_s=.4, video_gap_s=.4, retry_s=.1)
    cfg["vehicle"]["log"]["dir"] = tempfile.mkdtemp(prefix="ruralav_repro_")
    transport = Switchable()
    window = vehicle_panel.VehicleWindow(cfg)
    window.link = VehicleLink(cfg, transport, log_dir=cfg["vehicle"]["log"]["dir"])
    window.connect_link()
    link = window.link

    def run(seconds, feed_from=None):
        end, index = time.monotonic() + seconds, feed_from
        while time.monotonic() < end:
            if index is not None:
                link.update(frame(index, index / 20.))
                index += 1
            app.processEvents()
            time.sleep(.05)
        window.refresh()
        return index

    run(.3)
    window.auto_button.click()
    index = run(2.6, 0)
    print("driving:              motion", link.snapshot()["motion"], "| last commands", transport.delivered[-3:])

    transport.down = True                                   # the link drops while the vehicle is rolling
    index = run(1., index)
    state = link.snapshot()
    print("link down for 1 s:    connection", state["connection"], "| engaged", state["engaged"],
          "| emergency-stop button enabled:", window.stop_button.isEnabled())

    mark = len(transport.attempts_while_down)
    window.emergency_stop()                                 # Esc (the shortcut works in every link state)
    run(1.)
    state = link.snapshot()
    print("Esc while down, 1 s:  AT+B1 attempts", transport.attempts_while_down[mark:].count("AT+B1"),
          "| estop_latched", state["estop_latched"], "| busy", state["busy"], "| note", state["note"])

    delivered = len(transport.delivered)
    transport.down = False                                  # the link is back
    run(1.5)
    print("link back for 1.5 s:  delivered since", transport.delivered[delivered:],
          "| connection", link.snapshot()["connection"])

    window.connect_button.click()                           # the operator clicks "连接" again
    run(1.)
    state = link.snapshot()
    print("after 连接:            delivered since", transport.delivered[delivered:],
          "| connection", state["connection"], "| motion", state["motion"], "| estop_latched", state["estop_latched"])
    print("status bar:           ", window._summary(state))
    print("AT+B1 reached the vehicle:", "AT+B1" in transport.delivered)
    window.shutdown()


if __name__ == "__main__":
    main()
