"""Offline trial of a vehicle-only steering angle, through the real command state machine, on the four recordings.

  python proto.py full.pkl [--app <tree>] [--variants name:median_s:tau_s ...] [--set section.key=value ...]

The control angle of a variant is computed per frame from raw_angle_deg (this frame's target, before the display's
median, straight-road zero and rate limits) on frames where the suggestion is valid: a causal median over the last
median_s, then a first-order filter with time constant tau_s. A gap over 0.35 s or an invalid frame restarts the
filter. 'display' uses the shown angle as v0.32.5 does. Each variant goes through vehicle.mapping and the
VehicleController of the tree (simulate_output.run of v0.32.5) and is scored against the recorded car.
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
from turn_onset import first, onsets, reference  # noqa: E402
from explore_lag import best_delay  # noqa: E402

OLD = HERE.parents[1] / "转向输出提速_v0.32.5_20261204" / "脚本" / "simulate_output.py"
APP = HERE.parents[2] / "01_软件" / "rural_av_sim"
GAP = .35


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def control_series(rec, median_s, tau_s):
    out = np.full(len(rec), np.nan)
    window, value, last_t = [], None, None
    for i, r in enumerate(rec):
        t = r["t"]
        if not r["valid"] or r["raw"] is None:
            window, value, last_t = [], None, None
            continue
        if last_t is not None and (t - last_t > GAP or t <= last_t):
            window, value = [], None
        dt = 0. if last_t is None else t - last_t
        last_t = t
        window = [(u, x) for u, x in window if t - u < median_s - 1e-9] + [(t, r["raw"])]
        m = float(np.median([x for _, x in window]))
        value = m if value is None or tau_s <= 0 else value + (1. - math.exp(-dt / tau_s)) * (m - value)
        out[i] = value
    return out


def expiring_controller(base, window, on=None, off=None):
    """VehicleController whose rounding hysteresis against a reversal only holds for `window` s after a change.

    on/off (optional): leave 0 for ±1 once |units| > on; from ±1 go back to 0 only below off (same side, < 1)."""
    class Expiring(base):
        def __init__(self, options):
            super().__init__(options)
            self._now, self._changed_at = 0., None

        def set_target(self, target, now):
            self._now = now
            before = self._steer_desired
            super().set_target(target, now)
            if self._steer_desired != before and before is not None:
                self._changed_at = now

        def _quantize(self, units):
            units = max(-self.steer_limit, min(self.steer_limit, units))
            current = self._steer_desired
            if current is not None and on is not None and current == 0:
                if abs(units) <= on:
                    return 0
                return int(math.copysign(max(1, math.floor(abs(units) + .5)), units))
            if (current is not None and off is not None and abs(current) == 1 and units * current > 0
                    and abs(units) < 1.):
                return current if abs(units) >= off else 0
            if current is not None:
                margin = .5 + self.steer_hysteresis
                recent = self._changed_at is not None and self._now - self._changed_at < window
                if not recent or self._steer_trend * (units - current) >= 0:
                    margin = .5
                if abs(units - current) <= margin:
                    return current
            return int(math.floor(units + .5))
    return Expiring


def score(name, full, sims, chatter_window=1.):
    rows = []
    agg = dict(err=[], miss=[0, 0], wrong=[0, 0], steer=0, chatter=0, minutes=0., delays=[], gentle=[], all=[],
               peak=[])
    for video, data in full.items():
        rec = data["records"]
        t = np.array([r["t"] for r in rec])
        ref = reference(rec)
        s = sims[video]
        idx = np.clip(np.searchsorted(s["t"], t - 1e-9), 0, len(s["t"]) - 1)
        rolling = s["rolling"][idx]
        cmd = s["commanded"].astype(float)[idx]
        ok = rolling & np.isfinite(ref)
        absref = np.abs(np.nan_to_num(ref, nan=9.))
        width = int(round(1. / np.median(np.diff(t[:2000]))))
        calm = np.convolve((absref < .2).astype(float), np.ones(2 * width + 1), "same") >= 2 * width + 1
        good = ok & np.isfinite(cmd)
        agg["err"].extend(np.abs(cmd - ref)[good])
        bend = good & (absref >= .5)
        agg["miss"][0] += int((bend & (cmd * np.sign(ref) < .5)).sum())
        agg["miss"][1] += int(bend.sum())
        straight = good & calm
        agg["wrong"][0] += int((straight & (np.abs(cmd) >= .5)).sum())
        agg["wrong"][1] += int(straight.sum())
        agg["delays"].append(best_delay(cmd, ref, t, ok))
        # Unsupported steering: the vehicle is told to turn one way while the recorded car does not turn that way
        # (reference below 0.25 on that side, or unknown) for 0.5 s or more; split into early (the car does turn
        # that way within the next 3 s) and spurious (it does not).
        side = np.sign(cmd) * (np.abs(cmd) >= 1)
        bare = good & (side != 0) & ~(np.nan_to_num(ref) * side >= .25)
        fps = 1. / np.median(np.diff(t[:2000]))
        k = 0
        while k < len(bare):
            if not bare[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(bare) and bare[j + 1] and side[j + 1] == side[k]:
                j += 1
            length = (j - k + 1) / fps
            if length >= .5:
                later = ref[j + 1:j + 1 + int(3 * fps)] * side[k]
                kind = "early" if np.nanmax(later, initial=-9.) >= .5 else "spurious"
                agg.setdefault(kind, []).append(length)
            k = j + 1
        steer = [(x[0], x[1]) for x in s["sent"] if x[1].startswith("AT+T")]
        vals = [(u, 0 if c == "AT+TM" else int(c[5:]) * (1 if c[4] == "L" else -1)) for u, c in steer]
        agg["steer"] += len(steer)
        agg["chatter"] += sum(1 for (t1, v1), (_, v2), (t3, v3) in zip(vals, vals[1:], vals[2:])
                               if v1 == v3 != v2 and t3 - t1 <= chatter_window)
        for span in (2., 3.):
            agg[f"chatter{span:g}"] = agg.get(f"chatter{span:g}", 0) + sum(
                1 for (t1, v1), (_, v2), (t3, v3) in zip(vals, vals[1:], vals[2:]) if v1 == v3 != v2 and t3 - t1 <= span)
        light = good & (absref >= .5) & (absref < .75)
        agg["light"] = [a + b for a, b in zip(agg.get("light", [0, 0]),
                                               (int((light & (cmd * np.sign(ref) < .5)).sum()), int(light.sum())))]
        agg["minutes"] += (t[-1] - t[0]) / 60.
        tt = s["t"]
        # Bend exits of the recorded car: at least 1 s at 0.5 or more on one side, then below 0.25 on that side
        # for the next 1 s. Time until the steering sent is back below 1 on that side.
        c10 = s["commanded"].astype(float)
        k = 1
        while k < len(t):
            r0, r1 = ref[k - 1], ref[k]
            if np.isfinite(r0) and np.isfinite(r1) and abs(r0) >= .25 > abs(r1) * (np.sign(r1) == np.sign(r0)):
                sgn = np.sign(r0)
                before = ref[(t >= t[k] - 1.5) & (t < t[k])] * sgn
                after = ref[(t >= t[k]) & (t < t[k] + 1.)] * sgn
                w = (tt >= t[k]) & (tt < t[k] + 1.)
                if (len(before) and np.isfinite(before).all() and np.nanmax(before) >= .5 and (before > 0).all()
                        and len(after) and np.isfinite(after).all() and (after < .25).all()
                        and w.any() and s["rolling"][w].all()):
                    win = np.flatnonzero((tt >= t[k] - 3.) & (tt <= t[k] + 6.))
                    hit = np.flatnonzero(c10[win] * sgn < 1.)
                    # first time after the last moment at >= 1 before the exit
                    on_before = np.flatnonzero((c10[win] * sgn >= 1.) & (tt[win] <= t[k]))
                    if len(on_before):
                        later = hit[hit > on_before[-1]]
                        agg.setdefault("exit", []).append(float(tt[win[later[0]]] - t[k]) if len(later) else math.inf)
                    k = int(np.searchsorted(t, t[k] + 1.))
                    continue
            k += 1
        for k, sign, peak in onsets(t, ref, .5, 1., 1.):
            w = (tt >= t[k]) & (tt < t[k] + 1.)
            if not w.any() or not s["rolling"][w].all():
                continue
            lag = first(tt, s["commanded"].astype(float), t[k], sign, 1.)
            agg["all"].append(lag)
            if peak < 1.:
                agg["gentle"].append(lag)
            if peak >= 3.:
                # sharp bends: time until the steering sent reaches 80% of the bend's peak (rounded)
                agg["peak"].append(first(tt, s["commanded"].astype(float), t[k], sign,
                                          max(1., math.floor(.8 * peak + .5))))
    def q(v, p):
        v = np.asarray(v, float)
        f = v[np.isfinite(v)]
        return np.quantile(f, p) if len(f) else math.nan
    never = lambda v: 100. * np.mean(~np.isfinite(np.asarray(v, float)))
    return (f"| {name} | {' / '.join(f'{d:+.2f}' for d in agg['delays'])} | {np.mean(agg['err']):.3f} | "
            f"{100. * agg['miss'][0] / agg['miss'][1]:.1f}% | {100. * agg['wrong'][0] / agg['wrong'][1]:.2f}% | "
            f"{q(agg['all'], .5):+.2f} / {q(agg['all'], .9):+.2f} | {q(agg['gentle'], .5):+.2f} / {q(agg['gentle'], .9):+.2f}"
            f" / {never(agg['gentle']):.0f}% | {q(agg['peak'], .5):+.2f} / {q(agg['peak'], .9):+.2f} ({len(agg['peak'])}) | "
            f"{agg['steer'] / agg['minutes']:.1f} | {agg['chatter']} / {agg['chatter2']} / {agg['chatter3']} | "
            f"{100. * agg['light'][0] / agg['light'][1]:.1f}% | "
            f"{len(agg.get('early', []))} / {sum(agg.get('early', [])):.0f} s | "
            f"{len(agg.get('spurious', []))} / {sum(agg.get('spurious', [])):.0f} s | "
            f"{q(agg.get('exit', []), .5):+.2f} / {q(agg.get('exit', []), .9):+.2f} ({len(agg.get('exit', []))}) |")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full", type=Path)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--variants", nargs="*", default=["display", "m0.19_t0.10:0.19:0.10"])
    a.add_argument("--set", nargs="*", default=[], dest="sets")
    args = a.parse_args()
    old = load_module(OLD, "simulate_output_v0325")
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    from ruralav.vehicle import controller as control, mapping
    from ruralav.vehicle.simulator import SimulatedVehicle
    options = old.vehicle_options(tree, args.sets)
    with args.full.open("rb") as stream:
        full = pickle.load(stream)["videos"]
    print("vehicle.steering:", options["steering"])
    print("| 方案 | 最佳对齐滞后（四段，s） | |指令−原车| 平均 | 弯道里没转 | 直道上转了 | 原车开始转弯→指令到1单位：中位/90% | "
          "轻弯：中位/90%/6 s内没有 | 急弯到峰值80%：中位/90%（次数） | 转向指令/分钟 | 打回原值 1/2/3 s 内 | "
          "原车转 7.5–11° 时没转 | 提前转（3 s内原车才转）：段/总时长 | 原车没转却转了：段/总时长 | "
          "出弯：原车回正→指令回正 中位/90%（次数） |")
    print("|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|")
    for spec in args.variants:
        # name:display[::window]  or  name:median_s:tau_s[:window]   (window: hysteresis memory in s)
        parts = spec.split(":") if ":" in spec else [spec, "display"]
        window = float(parts[3]) if len(parts) > 3 and parts[3] else None
        on = float(parts[4]) if len(parts) > 4 and parts[4] else None
        off = float(parts[5]) if len(parts) > 5 and parts[5] else None
        controller = (control.VehicleController if window is None else
                      expiring_controller(control.VehicleController, window, on, off))
        name = parts[0]
        field = parts[1] if parts[1] in ("filt", "raw", "control") else None
        if parts[1] == "display":
            spec = "display"
        elif field is None:
            median_s, tau_s = float(parts[1]), float(parts[2])
        sims = {}
        for video, data in full.items():
            rec = data["records"]
            if spec == "display":
                records = rec
            elif field is not None:
                ok = "control_valid" if field == "control" else "valid"
                records = [dict(r, angle_deg=r[field] if r[ok] and r[field] is not None else None,
                                valid=bool(r[ok] and r[field] is not None)) for r in rec]
            else:
                series = control_series(rec, median_s, tau_s)
                records = [dict(r, angle_deg=None if not np.isfinite(x) else float(x), valid=bool(np.isfinite(x)))
                           for r, x in zip(rec, series)]
            sims[video] = old.run(records, options, mapping, controller, SimulatedVehicle)
        print(score(name, full, sims), flush=True)


if __name__ == "__main__":
    main()
