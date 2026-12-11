"""simulate_output.py of 转向输出提速_v0.32.5_20261204, with the filter target passed on to the vehicle mapping.

  python simulate_v0326.py full.pkl --out sim.pkl [--app <source tree>] [--set section.key=value ...]

full.pkl: replay_full.py. Identical to the v0.32.5 script except that each frame's steering suggestion also carries
filter_target_deg (the record's 'filt'), which vehicle.mapping of v0.32.6 reads when vehicle.steering.angle is
'filtered'. The mapping of v0.32.5 does not read it, so for that tree the result is the v0.32.5 script's.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

OLD = Path(__file__).resolve().parents[2] / "转向输出提速_v0.32.5_20261204" / "脚本" / "simulate_output.py"

spec = importlib.util.spec_from_file_location("simulate_output_v0325", OLD)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
base_frame_result = old.frame_result


def frame_result(r):
    result = base_frame_result(r)
    result.steering_wheel_turn.filter_target_deg = math.nan if r.get("filt") is None else float(r["filt"])
    return result


old.frame_result = frame_result

if __name__ == "__main__":
    old.main()
