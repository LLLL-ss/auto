"""Where the steering lag comes from: each stage of the suggestion and the commands sent, against the recorded car.

  python explore_lag.py full.pkl sim.pkl

full.pkl: replay_full.py. sim.pkl: simulate_output.py on it (or on the equivalent targets.pkl).
Reference: the recorded car's steering from the measured yaw rate (see turn_onset.py), protocol units.
Per stage, on frames where the vehicle is rolling in the sim, the reference is known and the stage has a value:
  - delay that best lines the stage up with the reference (cross-correlation, -1..+3 s, 10 ms steps);
  - mean |stage - reference|;
  - in bends (|reference| >= 0.5): share of frames where the stage is < 0.5 on the reference's side (does not turn);
  - on straights (|reference| < 0.2 for the surrounding 2 s): share of frames with |stage| >= 0.5 (turns when it
    should not).
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from turn_onset import reference  # noqa: E402


def load(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def series(rec, key, valid_key="valid"):
    out = np.full(len(rec), np.nan)
    for i, r in enumerate(rec):
        if r.get(valid_key, r["valid"]) and r.get(key) is not None:
            out[i] = r[key] / (r["ratio"] or 15.)
    return out


def best_delay(x, ref, t, ok):
    """Shift of x (s) that minimises the mean squared difference with ref on the frames ok."""
    fps = 1. / np.median(np.diff(t[:2000]))
    best = (math.inf, math.nan)
    for shift in range(int(-1. * fps), int(3. * fps) + 1):
        # x lagging by `shift` frames: x[k + shift] ~ ref[k]
        if shift >= 0:
            a, b, m = x[shift:], ref[:len(ref) - shift], ok[:len(ok) - shift] & ok[shift:]
        else:
            a, b, m = x[:shift], ref[-shift:], ok[-shift:] & ok[:shift]
        good = m & np.isfinite(a) & np.isfinite(b)
        if good.sum() < 1000:
            continue
        err = np.mean((a[good] - b[good]) ** 2)
        if err < best[0]:
            best = (err, shift / fps)
    return best[1]


def main():
    full, sim = load(sys.argv[1])["videos"], load(sys.argv[2])["videos"]
    stages = [("raw 本帧目标（中值、直行零位之前）", "raw"), ("filt 滤波目标（限速之前）", "filt"),
              ("angle 显示的建议角", "angle_deg"), ("control 车辆用角", "control"), ("cmd 发出的转向指令", None)]
    totals = {name: dict(delay=[], err=[], bend=[0, 0], straight=[0, 0]) for name, _ in stages}
    for video, data in full.items():
        rec = data["records"]
        t = np.array([r["t"] for r in rec])
        ref = reference(rec)
        s = sim[video]
        idx = np.clip(np.searchsorted(s["t"], t - 1e-9), 0, len(s["t"]) - 1)
        rolling = s["rolling"][idx]
        cmd = s["commanded"].astype(float)[idx]
        ok = rolling & np.isfinite(ref)
        absref = np.abs(np.nan_to_num(ref, nan=9.))
        width = int(round(1. / np.median(np.diff(t[:2000]))))
        calm = np.convolve((absref < .2).astype(float), np.ones(2 * width + 1), "same") >= 2 * width + 1
        print(f"\n{video}:")
        for name, key in stages:
            x = cmd if key is None else series(rec, key, "control_valid" if key == "control" else "valid")
            if not np.isfinite(x).any():
                continue
            T = totals[name]
            d = best_delay(x, ref, t, ok)
            good = ok & np.isfinite(x)
            err = np.abs(x - ref)[good]
            bend = good & (absref >= .5)
            miss = bend & (x * np.sign(ref) < .5)
            straight = good & calm
            wrong = straight & (np.abs(x) >= .5)
            T["delay"].append(d)
            T["err"].extend(err)
            T["bend"][0] += int(miss.sum())
            T["bend"][1] += int(bend.sum())
            T["straight"][0] += int(wrong.sum())
            T["straight"][1] += int(straight.sum())
            print(f"  {name}: 最佳对齐滞后 {d:+.2f} s · |差| 平均 {err.mean():.3f} · 弯道里没转 "
                  f"{100. * miss.sum() / max(1, bend.sum()):.1f}% · 直道上转了 {100. * wrong.sum() / max(1, straight.sum()):.2f}%")
    print("\n合计:")
    for name, _ in stages:
        T = totals[name]
        if not T["err"]:
            continue
        print(f"  {name}: 滞后 {' / '.join(f'{d:+.2f}' for d in T['delay'])} s · |差| 平均 {np.mean(T['err']):.3f} · "
              f"弯道里没转 {100. * T['bend'][0] / max(1, T['bend'][1]):.1f}% · "
              f"直道上转了 {100. * T['straight'][0] / max(1, T['straight'][1]):.2f}%")


if __name__ == "__main__":
    main()
