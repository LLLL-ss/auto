"""Exploration: which measurable quantities tell a good suggestion from a poor one where the angle follows the
measured turn (road share below 25%)?

  python explore.py base.pkl
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np

from diag_low import road_share
from steer_calib import describe, error_of
from steer_stats import series

RATIO, WHEELBASE = 15., 2.7


def sigma(r):
    """Noise of the measured steering angle: yaw-rate std and half a km/h of speed quantisation."""
    if r["p_yaw"] is None or r["p_std"] is None or not r["p_speed"]:
        return math.nan
    z = WHEELBASE * math.radians(r["p_yaw"]) / r["p_speed"]
    yaw_term = RATIO * WHEELBASE / r["p_speed"] / (1. + z * z) * r["p_std"]
    speed_term = RATIO * math.degrees(abs(z) / r["p_speed"] / (1. + z * z)) * .14
    return math.hypot(yaw_term, speed_term)


def table(title, keys, values, edges, fmt="{:.2f}"):
    print(f"\n{title}")
    keys, values = np.asarray(keys, float), np.asarray(values, float)
    for low, high in zip(edges[:-1], edges[1:]):
        keep = (keys >= low) & (keys < high)
        print(f"  [{fmt.format(low)}, {fmt.format(high)})  {describe(values[keep])}")
    print(f"  not finite            {describe(values[~np.isfinite(keys)])}")


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)
    rows_all, error_all, rel_all = [], [], []
    for name, rows in data.items():
        s = series(rows)
        error = error_of(s)
        for i in np.flatnonzero(s["valid"]):
            rows_all.append(rows[i])
            error_all.append(error[i])
            rel_all.append(error[i] / max(8., abs(s["angle"][i])))
    error_all, rel_all = np.array(error_all), np.array(rel_all)
    share = np.array([np.nan if road_share(r) is None else road_share(r) for r in rows_all])
    motion = share < .25
    observed = np.array([r["m_angle"] is not None for r in rows_all])
    print(f"{len(rows_all)} frames with a suggestion; angle from the measured turn (road share < 25%): {int(motion.sum())}; "
          f"with a current measured turn: {int((motion & observed).sum())}")
    part = [r for r, keep in zip(rows_all, motion & observed) if keep]
    err, rel = error_all[motion & observed], rel_all[motion & observed]
    table("error by motion confidence (prediction.confidence)", [r["p_conf"] or np.nan for r in part], err,
          [.45, .55, .65, .75, .85, .96])
    table("error by yaw-rate std (deg/s)", [np.nan if r["p_std"] is None else r["p_std"] for r in part], err,
          [0., .15, .3, .5, .8, 1.2, 2., 10.])
    table("error by propagated noise of the measured angle (deg)", [sigma(r) for r in part], err,
          [0., 1., 2., 3., 5., 8., 12., 20., 100.])
    table("error by speed (km/h)", [(r["p_speed"] or np.nan) * 3.6 for r in part], err, [7., 12., 18., 25., 35., 45., 80.],
          "{:.0f}")
    table("error by |measured angle| (deg)", [abs(r["m_angle"]) for r in part], err, [0., 5., 10., 20., 40., 60., 100., 600.],
          "{:.0f}")
    table("error / max(8, |angle|) by |measured angle| (deg)", [abs(r["m_angle"]) for r in part], rel,
          [0., 5., 10., 20., 40., 60., 100., 600.], "{:.0f}")
    table("error by |suggestion - measured turn of this frame| (deg)",
          [abs((r["angle"] or 0.) - r["m_angle"]) for r in part], err, [0., 1., 2., 4., 8., 15., 30., 600.], "{:.0f}")
    for label, keep in (("pavement-checked motion corridor", lambda r: r["corridor_source"] == "pavement_supported_motion_preview"),
                        ("motion trend, pavement checked", lambda r: r["corridor_source"] == "motion_trend_guidance" and not r["g_unverified"]),
                        ("motion trend, unverified now", lambda r: r["corridor_source"] == "motion_trend_guidance" and r["g_unverified"] and not (r["g_age"] or 0.) > 0.),
                        ("kept old corridor", lambda r: (r["g_age"] or 0.) > 0.),
                        ("road source, bend beyond the view", lambda r: r["corridor_source"] == "visible_road_guidance")):
        flags = np.array([keep(r) for r in part])
        print(f"  {label:36s} {describe(err[flags])}")
    rest = [r for r, keep in zip(rows_all, motion & ~observed) if keep]
    print(f"\nangle from motion but no current measured turn: {len(rest)} frames  error {describe(error_all[motion & ~observed])}")
    for label, keep in (("kept old corridor", lambda r: (r["g_age"] or 0.) > 0.), ("wiper guard", lambda r: r["p_guard"]),
                        ("other", lambda r: not (r["g_age"] or 0.) > 0. and not r["p_guard"])):
        flags = np.array([keep(r) for r in rest])
        print(f"  {label:36s} {describe(error_all[motion & ~observed][flags])}")
    # road-led frames: is the road evidence score informative?
    road = share >= .75
    table("\nangle from the road target (share >= 75%): error by this frame's evidence score",
          [np.nan if r["frame_score"] is None else r["frame_score"] for r, keep in zip(rows_all, road) if keep], error_all[road],
          [0., .35, .5, .6, .75, 1.01])
    mixed = (share >= .25) & (share < .75)
    table("mixed (25-75%): error by this frame's evidence score",
          [np.nan if r["frame_score"] is None else r["frame_score"] for r, keep in zip(rows_all, mixed) if keep], error_all[mixed],
          [0., .35, .5, .6, .75, 1.01])
    both = np.array([r["m_angle"] is not None and r["road_raw"] is not None for r in rows_all])
    gap = np.array([abs(r["m_angle"] - r["road_raw"]) if r["m_angle"] is not None and r["road_raw"] is not None else np.nan
                    for r in rows_all])
    table("all frames with both a road target and a measured turn: error by |road target - measured turn| (deg)",
          gap[both], error_all[both], [0., 2., 4., 8., 15., 30., 600.], "{:.0f}")


if __name__ == "__main__":
    main()
