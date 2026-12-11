"""Vehicle output of one source tree, run on the steering suggestion replayed for the four recordings.

  python simulate_output.py targets.pkl --out after.pkl [--app <source tree>] [--set section.key=value ...]

targets.pkl: replay_targets.py. Every frame goes, at its video time, through vehicle.mapping.target_from_result of
the given tree into its VehicleController, with that tree's shipped vehicle configuration (configs/default.yaml as it
is, no saved settings; --set changes single keys, e.g. steering.set_before_start=false). The controller is polled every
10 ms of video time; each command it gives counts as sent at once and goes to the protocol simulator
(vehicle.simulator.SimulatedVehicle). Auto output is enabled at the first frame of each recording and stays on to the
end, as if the vehicle followed the whole recording at normal speed. A frame reaches the controller at the first poll
at or after its video time (as in the link, which takes the clock when the result arrives).

Saved per recording, every 10 ms: the suggestion in protocol units (as mapped, clamped to the steering limit, not
rounded), the steering last sent, whether the vehicle is rolling, the drive mode of the target; every command with
its time and the controller's note; the simulator's violations and warnings.
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
TICK = .01
DEFAULT_RATIO = 15.          # only for a suggestion without a ratio of its own
MODES = ("cruise", "slow", "coast", "hold", "estop")


def vehicle_options(tree: Path, sets) -> dict:
    options = yaml.safe_load((tree / "configs" / "default.yaml").read_text("utf-8"))["vehicle"]
    for item in sets:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        if name not in options[section]:
            raise SystemExit(f"{key}: not in the vehicle configuration of {tree}")
        options[section][name] = yaml.safe_load(value)
    return options


def frame_result(r) -> SimpleNamespace:
    """The parts of a frame result that target_from_result reads."""
    def number(x):
        return math.nan if x is None else float(x)

    turn = SimpleNamespace(valid=r["valid"], angle_deg=number(r["angle_deg"]), measurement_kind=r["kind"],
                           steering_ratio=number(r["ratio"]))
    return SimpleNamespace(advisory=SimpleNamespace(state=r["advice"]), steering_wheel_turn=turn,
                           prediction=SimpleNamespace(raw_speed_mps=number(r["raw_speed_mps"])))


def run(records, options, mapping, controller_class, simulator_class) -> dict:
    controller, checker = controller_class(options), simulator_class()
    limit = controller.steer_limit
    t = round(records[0]["t"], 6)
    controller.engage(t)
    i, n, end = 0, len(records), records[-1]["t"] + 1.
    units, mode = math.nan, MODES.index("hold")
    ticks, suggested, commanded, rolling, modes, sent = [], [], [], [], [], []
    while t < end:
        while i < n and records[i]["t"] <= t + 1e-9:
            target = mapping.target_from_result(frame_result(records[i]), options, DEFAULT_RATIO)
            controller.set_target(target, t)
            units = math.nan if target.steer_units is None else max(-limit, min(limit, target.steer_units))
            mode = MODES.index(target.mode)
            i += 1
        command = controller.poll(t)
        if command is not None:
            checker.handle(command.text, t)
            controller.sent(t)
            sent.append((round(t, 3), command.text, controller.note))
        ticks.append(t)
        suggested.append(units)
        commanded.append(math.nan if controller.steer is None else float(controller.steer))
        rolling.append(controller.motion == "rolling")
        modes.append(mode)
        t = round(t + TICK, 6)
    return dict(t=np.array(ticks), suggested=np.array(suggested, np.float32),
                commanded=np.array(commanded, np.float32), rolling=np.array(rolling), mode=np.array(modes, np.int8),
                sent=sent, violations=list(checker.violations), warnings=list(checker.warnings))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("targets", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--set", nargs="*", default=[], dest="sets", metavar="SECTION.KEY=VALUE")
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    import ruralav
    from ruralav.vehicle import controller as control, mapping
    from ruralav.vehicle.simulator import SimulatedVehicle
    print(f"ruralav {ruralav.__version__}; controller: {control.__file__}", flush=True)
    options = vehicle_options(tree, args.sets)
    print("vehicle.timing:", options["timing"], flush=True)
    print("vehicle.steering:", options["steering"], flush=True)
    with args.targets.open("rb") as stream:
        targets = pickle.load(stream)
    result, started = {}, time.perf_counter()
    for name, video in targets["videos"].items():
        out = result[name] = run(video["records"], options, mapping, control.VehicleController, SimulatedVehicle)
        texts = [text for _, text, _ in out["sent"]]
        print(f"{name}: {len(texts)} commands, {sum(x.startswith('AT+T') for x in texts)} steering, "
              f"{texts.count('AT+C200')} starts, {texts.count('AT+B1')} emergency stops; protocol check "
              f"{len(out['violations'])} violations, {len(out['warnings'])} warnings "
              f"({time.perf_counter() - started:.0f} s)", flush=True)
    with args.out.open("wb") as stream:
        pickle.dump(dict(version=ruralav.__version__, sets=args.sets, options=options, videos=result), stream,
                    protocol=pickle.HIGHEST_PROTOCOL)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
