"""Why the vehicle is not turned while the recorded car turns 7.5–11 deg (0.5–0.75 units): one variant, split by cause.

  python breakdown.py full.pkl [--field filt] [--window 2.0]

On frames where the vehicle is rolling, the reference is 0.5–0.75 units and the steering sent is below 1 on that side:
  invalid      the suggestion is not valid on this frame (the vehicle holds the last command);
  zero         the angle used is exactly 0 (the display's straight-road zero);
  small        the angle used is on the reference's side but below 0.5 units (rounds to 0);
  other side   the angle used is on the other side;
  catching up  the angle used is 0.5 units or more on that side, the command has not followed yet.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto  # noqa: E402
from turn_onset import reference  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("full", type=Path)
    a.add_argument("--field", default="filt")
    a.add_argument("--window", type=float, default=2.)
    args = a.parse_args()
    old = proto.load_module(proto.OLD, "simulate_output_v0325")
    tree = proto.APP.resolve()
    sys.path.insert(0, str(tree))
    from ruralav.vehicle import controller as control, mapping
    from ruralav.vehicle.simulator import SimulatedVehicle
    options = old.vehicle_options(tree, [])
    cls = proto.expiring_controller(control.VehicleController, args.window)
    with args.full.open("rb") as stream:
        full = pickle.load(stream)["videos"]
    total = dict(invalid=0, zero=0, small=0, other=0, catching=0, frames=0)
    for video, data in full.items():
        rec = data["records"]
        records = [dict(r, angle_deg=r[args.field] if r["valid"] and r[args.field] is not None else None,
                        valid=bool(r["valid"] and r[args.field] is not None)) for r in rec]
        s = old.run(records, options, mapping, cls, SimulatedVehicle)
        t = np.array([r["t"] for r in rec])
        ref = reference(rec)
        idx = np.clip(np.searchsorted(s["t"], t - 1e-9), 0, len(s["t"]) - 1)
        rolling = s["rolling"][idx]
        cmd = s["commanded"].astype(float)[idx]
        used = np.array([np.nan if x["angle_deg"] is None else x["angle_deg"] / (x["ratio"] or 15.) for x in records])
        absref = np.abs(np.nan_to_num(ref))
        light = rolling & np.isfinite(ref) & (absref >= .5) & (absref < .75) & np.isfinite(cmd)
        side = np.sign(np.nan_to_num(ref))
        miss = light & (cmd * side < .5)
        total["frames"] += int(light.sum())
        u = used * side
        invalid = miss & ~np.isfinite(used)
        zero = miss & np.isfinite(used) & (used == 0)
        small = miss & np.isfinite(used) & (u > 0) & (u < .5)
        other = miss & np.isfinite(used) & (u < 0)
        catching = miss & np.isfinite(used) & (u >= .5)
        for key, m in (("invalid", invalid), ("zero", zero), ("small", small), ("other", other),
                       ("catching", catching)):
            total[key] += int(m.sum())
        print(f"{video}: 原车 7.5–11° 的帧 {int(light.sum())}，没转 {int(miss.sum())}", flush=True)
    n = total["frames"]
    print(f"\n原车转 7.5–11° 的帧共 {n}（{args.field}，回差记忆 {args.window:g} s）：")
    for key, text in (("invalid", "本帧没有有效建议（保持上一条指令）"), ("zero", "所用角度为 0（直行零位）"),
                      ("small", "同侧但不到 0.5 单位（7.5°，取整为 0）"), ("other", "所用角度在另一侧"),
                      ("catching", "已到 0.5 单位，指令还没跟上")):
        print(f"- {text}：{total[key]}（{100. * total[key] / n:.1f}%）")


if __name__ == "__main__":
    main()
