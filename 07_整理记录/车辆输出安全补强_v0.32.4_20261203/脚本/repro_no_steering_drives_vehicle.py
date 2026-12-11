"""What the software tells the connected vehicle while the picture gives no steering suggestion.

The real pipeline processes frames of a recording and hands each result to the project's VehicleLink exactly as
`main.py vehicle run` does. The link runs in rehearsal mode (dry run): every command is recorded, nothing is
sent to any network, no log file is written. Frames are fed at the pace the pipeline processes them.

  python repro_no_steering_drives_vehicle.py 云E29729_1 17400 112     the car in the recording is parked (0 km/h)
  python repro_no_steering_drives_vehicle.py 云E29729_1 1160 96       waiting behind a vehicle, then "可绕行"
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(APP))

from ruralav import __version__  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.pipeline import Pipeline  # noqa: E402
from ruralav.planning.advisory import STATE_TEXT  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.simulator import SimulatedVehicle  # noqa: E402
from ruralav.video import VideoSource  # noqa: E402

name, start, frames = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
video = ROOT / "02_原始数据" / "行车录像" / f"{name}.mp4"

cfg = load_config(None, overrides={"vehicle": {"transport": {"dry_run": True}}})
src = VideoSource(video)
pipe = Pipeline(cfg, video, src.width, src.height)
link = VehicleLink(cfg, log_dir=None)
vehicle = SimulatedVehicle()            # the project's protocol stand-in follows the commands as they are issued
print(f"ruralav {__version__}; {name} frames {start}..{start + frames - 1}")
try:
    link.connect()
    deadline = time.monotonic() + 3.
    while link.snapshot()["connection"] == "checking" and time.monotonic() < deadline:
        time.sleep(.02)
    print("link:", link.snapshot()["connection_text"])
    src.seek(start)
    link.set_auto(True)
    speeds, advice, with_steering, rolling_blind = [], {}, 0, 0
    shown, wall0 = 0, time.monotonic()
    for _ in range(frames):
        idx, img = src.read()
        if img is None:
            break
        result = pipe.process(idx, src.time_of(idx), img)
        link.update(result)
        time.sleep(.02)                 # the sender thread acts on the frame before the state is read
        speed, _ = pipe.speed.observed_at(result.t_s)
        speeds.append(speed * 3.6 if math.isfinite(speed) else math.nan)
        advice[result.advisory.state] = advice.get(result.advisory.state, 0) + 1
        steering = bool(result.steering_wheel_turn.valid)
        with_steering += steering
        for command in link.transport.sent[shown:]:
            if command.text != "AT+STA":
                vehicle.handle(command.text, time.monotonic())
                print(f"  wall {time.monotonic() - wall0:5.1f} s  frame {idx}  {STATE_TEXT[result.advisory.state]:6s} "
                      f"steering {'yes' if steering else 'no ':3s} ->  {command.text:8s} {command.label}")
        shown = len(link.transport.sent)
        state = link.snapshot()
        rolling_blind += int(state["motion"] == "rolling" and state["throttle"] != 254 and not steering)
    state = link.snapshot()
    vehicle.advance(time.monotonic())
    known = [v for v in speeds if math.isfinite(v)]
    print(f"speed read from the picture: {min(known):.0f}-{max(known):.0f} km/h on {len(known)} frames, "
          f"missing on {len(speeds) - len(known)}" if known else "speed read from the picture: missing on all frames")
    print("advice:", {STATE_TEXT[k]: v for k, v in advice.items()},
          f"; frames with a steering suggestion: {with_steering} of {len(speeds)}")
    print(f"frames on which the vehicle was under throttle while the picture gave no steering suggestion: {rolling_blind}")
    print(f"at the end, according to the commands sent: gear {state['gear']}, {state['motion']}, throttle value "
          f"{state['throttle']} (254 = released, smaller = more), brake {state['brake']}, steering {state['steer']}")
    print("what the window shows as the current action:", state["note"])
    print("the protocol stand-in after these commands:", vehicle.status())
finally:
    link.close(4.)
    pipe.close()
    src.close()
print("after close():", [c.text for c in link.transport.sent if c.text != "AT+STA"][-4:])
