"""Reproduce: playback is paused with auto output on; the main window redraws the SAME frame
(layer checkbox, reference-distance scale). Does the vehicle start again?

Run from 01_软件/rural_av_sim:  python <this file>
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from ruralav.config import load_config  # noqa: E402
from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput, VehicleTurn  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.transport import SendResult  # noqa: E402


class Recorder:
    kind, confirms_delivery = "tcp", True

    def __init__(self):
        self.sent = []

    def describe(self):
        return "test link"

    def send(self, command):
        self.sent.append(command.text)
        return SendResult(True)

    def read_reply(self):
        return ""

    def close(self):
        pass


def frame(idx, t):
    turn = VehicleTurn(valid=True, angle_deg=0., measurement_kind="suggested", steering_ratio=15.)
    return FrameResult(idx, t, RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"), steering_wheel_turn=turn)


def main():
    cfg = load_config()
    cfg["vehicle"]["timing"].update(command_interval_s=.02, watchdog_s=.4, video_gap_s=.4)
    transport = Recorder()
    link = VehicleLink(cfg, transport)
    link.connect()
    while link.snapshot()["connection"] != "online":
        time.sleep(.01)
    link.set_auto(True)
    last = None
    for i in range(48):                         # 2.4 s of playback at 20 fps
        last = frame(i, i / 20.)
        link.update(last)
        time.sleep(.05)
    print("playing:           ", link.snapshot()["motion"], transport.sent[-3:])
    time.sleep(.9)                              # paused: no frames, the watchdog brakes
    mark = len(transport.sent)
    print("paused 0.9 s:      ", link.snapshot()["motion"], link.snapshot()["note"])
    link.update(last)                           # a layer checkbox redraws the frame that is already shown
    time.sleep(.3)
    print("after one redraw:  ", link.snapshot()["motion"], transport.sent[mark:])
    time.sleep(.6)
    print("0.9 s later:       ", link.snapshot()["motion"], transport.sent[mark:])
    link.close()


if __name__ == "__main__":
    main()
