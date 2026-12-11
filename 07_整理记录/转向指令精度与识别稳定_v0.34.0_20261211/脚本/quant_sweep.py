"""Prototype variants of the steering rounding, run through the real controller on the four recordings.

  python quant_sweep.py full.pkl --out DIR NAME:key=value,key=value ...   (keys: dwell, lead, leadmax, leadtau,
                                                                          and any vehicle.steering key, e.g. interval_s)

A variant subclasses the tree's VehicleController (nothing in the source tree is changed):
  dwell=S   inside the hysteresis / centre band, the plain rounding is taken once the suggestion has stayed past
            the plain 0.5 boundary on the same side for S seconds, and only if the base rules would hold that value
            from there (so the value never comes straight back by the base rules).
  dwc=0     dwell only between non-zero values (not in the centre band 0 <-> +-1)
  leadmin=U lead only while |units| >= U
  lead=S    before rounding, units += clip(S * du/dt, +-leadmax); du/dt from successive frames, first-order
            smoothed with time constant leadtau (default 0.15 s); reset after gaps > 0.35 s.
Prints the breakdown of steer_breakdown.py and the onset / cost metrics for each variant; saves NAME.pkl in DIR.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import steer_sim  # noqa: E402
import steer_breakdown as bd  # noqa: E402

TURN = HERE.parents[1] / "小弯转向输出_v0.32.6_20261204" / "脚本" / "turn_onset.py"
spec = importlib.util.spec_from_file_location("turn_onset", TURN)
turn_onset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(turn_onset)


def variant_class(base, dwell=None, lead=0., leadmax=.5, leadtau=.15, dwc=1., leadmin=0.):
    class Variant(base):
        def __init__(self, options):
            super().__init__(options)
            self._now = 0.
            self._dwell_since, self._dwell_to = None, None
            self._lead_prev, self._lead_rate = None, 0.

        def set_target(self, target, now):
            self._now = now
            u = target.steer_units
            if lead > 0 and u is not None and math.isfinite(u):
                prev = self._lead_prev
                if prev is not None and 0 < now - prev[0] <= .35:
                    dt = now - prev[0]
                    rate = (u - prev[1]) / dt
                    self._lead_rate += (1. - math.exp(-dt / leadtau)) * (rate - self._lead_rate)
                elif prev is None or now - prev[0] > .35:
                    self._lead_rate = 0.
                self._lead_prev = (now, u)
                if abs(u) >= leadmin:
                    target = type(target)(target.mode, u + max(-leadmax, min(leadmax, lead * self._lead_rate)),
                                          target.reason)
            super().set_target(target, now)

        def _base(self, units, current, trend):
            saved = self._steer_desired, self._steer_trend
            self._steer_desired, self._steer_trend = current, trend
            try:
                return base._quantize(self, units)
            finally:
                self._steer_desired, self._steer_trend = saved

        def _quantize(self, units):
            q = base._quantize(self, units)
            current = self._steer_desired
            if dwell is None or current is None:
                return q
            clipped = max(-self.steer_limit, min(self.steer_limit, units))
            plain = int(math.floor(clipped + .5))
            centre = current == 0 or plain == 0
            if q == current and plain != current and (dwc or not centre):
                if self._dwell_to != plain:
                    self._dwell_since, self._dwell_to = self._now, plain
                if (self._now - self._dwell_since >= dwell - 1e-9
                        and self._base(units, plain, 1 if plain > current else -1) == plain):
                    self._dwell_since = self._dwell_to = None
                    return plain
                return q
            self._dwell_since = self._dwell_to = None
            return q
    return Variant


def onset_metrics(full, sim):
    lags, light = [], [0, 0]
    miss = [0, 0]
    for video, data in full["videos"].items():
        rec = data["records"]
        s = sim["videos"][video]
        t = np.array([r["t"] for r in rec])
        ref = bd.reference(rec)
        tt, cmd, rol = s["t"], s["commanded"].astype(float), s["rolling"]
        idx = np.clip(np.searchsorted(tt, t - 1e-9), 0, len(tt) - 1)
        c, r = cmd[idx], rol[idx]
        good = r & np.isfinite(ref) & np.isfinite(c)
        absref = np.abs(np.nan_to_num(ref))
        bend = good & (absref >= .5)
        miss[0] += int((bend & (c * np.sign(ref) < .5)).sum())
        miss[1] += int(bend.sum())
        lb = good & (absref >= .5) & (absref < .75)
        light[0] += int((lb & (c * np.sign(ref) < .5)).sum())
        light[1] += int(lb.sum())
        for k, sign, peak in turn_onset.onsets(t, ref, .5, 1., 1.):
            w = (tt >= t[k]) & (tt < t[k] + 1.)
            if not w.any() or not rol[w].all():
                continue
            lags.append(turn_onset.first(tt, cmd, t[k], sign, 1.))
    lags = np.array(lags, float)
    f = lags[np.isfinite(lags)]
    return dict(onset50=float(np.median(f)), onset90=float(np.quantile(f, .9)), onsets=len(lags),
                never=int((~np.isfinite(lags)).sum()), miss=100. * miss[0] / miss[1], light=100. * light[0] / light[1])


def chatter(sim, span):
    n = 0
    for s in sim["videos"].values():
        vals = [(u, 0 if x == "AT+TM" else int(x[5:]) * (1 if x[4] == "L" else -1))
                for u, x, _ in s["sent"] if x.startswith("AT+T")]
        n += sum(1 for (t1, v1), (_, v2), (t3, v3) in zip(vals, vals[1:], vals[2:]) if v1 == v3 != v2 and t3 - t1 <= span)
    return n


def summary_row(name, full, sim):
    st = sim["options"]["steering"]
    acc, bend_acc, filt, cost = bd.analyse(full, sim, int(st["step_units"]), float(st["interval_s"]))
    tot = np.concatenate(acc["total"]["time"])
    bend = np.concatenate(bend_acc["total"])
    hyst = np.concatenate(acc["hyst"]["time"])
    sent = filt["sent"]
    n = sum(x[3] for x in sent)
    vs_ref = sum(x[0] * x[3] for x in sent) / n
    delays = " / ".join(f"{x[1]:.2f}" for x in sent)
    o = onset_metrics(full, sim)
    return (f"| {name} | {tot.mean():.3f} / {bd.q(tot, .9):.2f} | {bend.mean():.3f} | {hyst.mean():.3f} | "
            f"{vs_ref:.3f} | {delays} | {o['onset50']:+.2f} / {o['onset90']:+.2f} | {o['miss']:.1f}% | "
            f"{o['light']:.1f}% | {cost['steer']} | {cost['cmds']} | {chatter(sim, 1.)} / {chatter(sim, 2.)} / "
            f"{chatter(sim, 3.)} | {100. * cost['wrong'] / max(cost['straight'], 1):.2f}% | {cost['viol']} |")


HEADER = ("| 方案 | 期望−发出 MAE / P90 | 弯道 MAE | 回差项 MAE | 发出−原车 MAE | 发出相对原车滞后（四段 s） | "
          "原车入弯→指令到1：中位/90%（s） | 弯道里没转 | 轻弯没转 | 转向指令 | 全部指令 | 打回原值 1/2/3 s | "
          "直行时打着方向 | 违规 |\n|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|---:|---:|")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full", type=Path)
    a.add_argument("variants", nargs="+")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=steer_sim.APP)
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    from ruralav.vehicle import controller as control, mapping
    from ruralav.vehicle.simulator import SimulatedVehicle
    with args.full.open("rb") as stream:
        full = pickle.load(stream)
    args.out.mkdir(parents=True, exist_ok=True)
    print(HEADER, flush=True)
    for spec_text in args.variants:
        name, _, rest = spec_text.partition(":")
        proto, sets = {}, []
        for item in filter(None, rest.split(",")):
            key, value = item.split("=", 1)
            if key in ("dwell", "lead", "leadmax", "leadtau", "dwc", "leadmin"):
                proto[key] = float(value)
            else:
                sets.append(f"steering.{key}={value}")
        options = steer_sim.vehicle_options(tree, sets)
        cls = variant_class(control.VehicleController, **proto) if proto else control.VehicleController
        sim = dict(options=options, proto=proto, videos={})
        for video, data in full["videos"].items():
            sim["videos"][video] = steer_sim.run(data["records"], options, mapping, cls, SimulatedVehicle)
        with (args.out / f"{name}.pkl").open("wb") as stream:
            pickle.dump(sim, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(summary_row(name, full, sim), flush=True)


if __name__ == "__main__":
    main()
