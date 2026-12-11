"""Vehicle output of one source tree on the four recordings' replayed steering suggestion, with every stage recorded.

  python steer_sim.py full.pkl --out sim.pkl [--app <tree>] [--set section.key=value ...] [--new-keys]

full.pkl: 小弯转向输出_v0.32.6_20261204/脚本/replay_full.py (per-frame records with 'filt', the filter target the
vehicle follows). Same loop as 转向输出提速_v0.32.5_20261204/脚本/simulate_output.py + simulate_v0326.py of
小弯转向输出_v0.32.6 (frame reaches the controller at the first 10 ms poll at or after its video time, each command
counts as sent at once, the protocol simulator checks it, auto output on from the first frame to the end), and the
controller and mapping come from the given tree. Recorded every 10 ms, in addition to the v0.32.5 fields:
  cont     the steering suggestion in protocol units as mapped, NOT clamped (NaN: none this frame)
  desired  the controller's quantised steering goal (_steer_desired: rounding, hysteresis, centre band, limit)
  commanded the steering last sent
--new-keys allows --set keys the tree's default.yaml does not have (for switches added in v0.34.0).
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
DEFAULT_RATIO = 15.
MODES = ("cruise", "slow", "coast", "hold", "estop")


def vehicle_options(tree: Path, sets, new_keys=False) -> dict:
    options = yaml.safe_load((tree / "configs" / "default.yaml").read_text("utf-8"))["vehicle"]
    for item in sets:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        if name not in options[section] and not new_keys:
            raise SystemExit(f"{key}: not in the vehicle configuration of {tree}")
        options[section][name] = yaml.safe_load(value)
    return options


def number(x):
    return math.nan if x is None else float(x)


def frame_result(r) -> SimpleNamespace:
    turn = SimpleNamespace(valid=r["valid"], angle_deg=number(r["angle_deg"]), measurement_kind=r["kind"],
                           steering_ratio=number(r["ratio"]), filter_target_deg=number(r.get("filt")),
                           vehicle_target_deg=number(r.get("vehicle_target")),
                           angle_rate_deg_s=number(r.get("rate")))
    return SimpleNamespace(advisory=SimpleNamespace(state=r["advice"]), steering_wheel_turn=turn,
                           prediction=SimpleNamespace(raw_speed_mps=number(r["raw_speed_mps"])), t=r["t"])


def run(records, options, mapping, controller_class, simulator_class) -> dict:
    controller, checker = controller_class(options), simulator_class()
    t = round(records[0]["t"], 6)
    controller.engage(t)
    i, n, end = 0, len(records), records[-1]["t"] + 1.
    units, mode = math.nan, MODES.index("hold")
    out = {k: [] for k in ("t", "cont", "desired", "commanded", "rolling", "mode")}
    sent = []
    while t < end:
        while i < n and records[i]["t"] <= t + 1e-9:
            target = mapping.target_from_result(frame_result(records[i]), options, DEFAULT_RATIO)
            controller.set_target(target, t)
            units = math.nan if target.steer_units is None else float(target.steer_units)
            mode = MODES.index(target.mode)
            i += 1
        command = controller.poll(t)
        if command is not None:
            checker.handle(command.text, t)
            controller.sent(t)
            sent.append((round(t, 3), command.text, controller.note))
        out["t"].append(t)
        out["cont"].append(units)
        d = controller._steer_desired
        out["desired"].append(math.nan if d is None else float(d))
        out["commanded"].append(math.nan if controller.steer is None else float(controller.steer))
        out["rolling"].append(controller.motion == "rolling")
        out["mode"].append(mode)
        t = round(t + TICK, 6)
    res = dict(t=np.array(out["t"]), cont=np.array(out["cont"], np.float32),
               desired=np.array(out["desired"], np.float32), commanded=np.array(out["commanded"], np.float32),
               rolling=np.array(out["rolling"]), mode=np.array(out["mode"], np.int8), sent=sent,
               violations=list(checker.violations), warnings=list(checker.warnings))
    limit = controller.steer_limit
    res["suggested"] = np.clip(res["cont"], -limit, limit)
    return res


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--set", nargs="*", default=[], dest="sets")
    a.add_argument("--new-keys", action="store_true")
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    import ruralav
    from ruralav.vehicle import controller as control, mapping
    from ruralav.vehicle.simulator import SimulatedVehicle
    print(f"ruralav {ruralav.__version__}; controller: {control.__file__}", flush=True)
    options = vehicle_options(tree, args.sets, args.new_keys)
    print("vehicle.steering:", options["steering"], flush=True)
    with args.full.open("rb") as stream:
        full = pickle.load(stream)
    result, started = {}, time.perf_counter()
    for name, video in full["videos"].items():
        out = result[name] = run(video["records"], options, mapping, control.VehicleController, SimulatedVehicle)
        texts = [x for _, x, _ in out["sent"]]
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
