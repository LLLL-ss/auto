"""simulate_v0326.py of 小弯转向输出_v0.32.6_20261204, with the R7-1 vehicle target switched on or off.

  python simulate_r71.py full.pkl --out sim.pkl --changeover on|off [the other arguments of simulate_output.py]

full.pkl: replay_r71.py. on: each frame's steering suggestion also carries vehicle_target_deg (record key 'vt'), which
vehicle.mapping reads on a direction-change pause frame. off: vehicle_target_deg is NaN on every frame, so the mapping
returns no steering on those frames and the controller keeps the last command, as before the R7-1 fix. Everything else
(records, source tree, configuration) is the same in both runs, so any difference between them comes from R7-1 alone.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

V0326 = Path(__file__).resolve().parents[2] / "小弯转向输出_v0.32.6_20261204" / "脚本" / "simulate_v0326.py"


def main():
    if "--changeover" not in sys.argv:
        raise SystemExit("--changeover on|off is required")
    k = sys.argv.index("--changeover")
    on = {"on": True, "off": False}[sys.argv[k + 1]]
    del sys.argv[k:k + 2]
    spec = importlib.util.spec_from_file_location("simulate_v0326", V0326)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    base = sim.frame_result

    def frame_result(r):
        result = base(r)
        vt = r.get("vt") if on else None
        result.steering_wheel_turn.vehicle_target_deg = math.nan if vt is None else float(vt)
        return result

    sim.old.frame_result = frame_result
    print("R7-1 vehicle target:", "on" if on else "off", flush=True)
    sim.old.main()


if __name__ == "__main__":
    main()
