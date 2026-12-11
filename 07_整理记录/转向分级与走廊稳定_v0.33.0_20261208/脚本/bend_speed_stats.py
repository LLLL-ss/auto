"""How often a 'bend taken fast' tip would show, on the replay records (full_base.pkl).

  python bend_speed_stats.py full.pkl

lat_measured = speed * yaw rate (what the recorded car did); lat_suggested = speed^2 * tan(angle/ratio) / wheelbase
(what the shown suggestion implies). Both are estimates from the same video (OSD speed, optical-flow yaw).
"""
from __future__ import annotations

import math
import pickle
import sys
from collections import Counter

import numpy as np

WHEELBASE = 2.7


def main():
    with open(sys.argv[1], "rb") as s:
        run = pickle.load(s)
    lat_m, lat_s, adv = [], [], Counter()
    minutes = 0.
    for name, data in run["videos"].items():
        fps = float(data.get("fps", 16.))
        for r in data["records"]:
            v = r["speed"] if r["speed"] is not None else math.nan
            if not (isinstance(v, float) and v > 2.):
                continue
            minutes += 1. / fps / 60.
            adv[r["advice"]] += 1
            yaw = r["yaw"] if r["yaw"] is not None else math.nan
            lat_m.append(abs(v * math.radians(yaw)) if math.isfinite(yaw) else math.nan)
            a = r["angle_deg"] if r["valid"] and r["angle_deg"] is not None else math.nan
            ratio = r.get("ratio") or 15.
            lat_s.append(abs(v * v * math.tan(math.radians(a / ratio)) / WHEELBASE) if math.isfinite(a) else math.nan)
    lat_m, lat_s = np.array(lat_m), np.array(lat_s)
    print(f"moving minutes {minutes:.1f}; advice share:", {k: f"{100. * n / sum(adv.values()):.1f}%" for k, n in adv.items()})
    for label, x in (("measured v*yaw", lat_m), ("suggested v^2*k", lat_s)):
        x = x[np.isfinite(x)]
        print(f"{label}: p50 {np.percentile(x, 50):.2f}  p90 {np.percentile(x, 90):.2f}  p99 {np.percentile(x, 99):.2f} m/s2; "
              + "  ".join(f">={th}: {100. * np.mean(x >= th):.2f}%" for th in (1.5, 2., 2.5, 3., 3.5)))


if __name__ == "__main__":
    main()
