"""Where the steering sent differs from the continuous suggestion, stage by stage, on the four recordings.

  python steer_breakdown.py full.pkl NAME=sim.pkl [NAME=sim.pkl ...] [--csv DIR]

full.pkl: replay_full.py (per frame: raw target, filter target 'filt', shown angle, measured yaw rate and speed).
sim.pkl: steer_sim.py (every 10 ms: cont, desired, commanded, rolling).

All values in protocol units (left positive). Counted only while the simulated vehicle is rolling and the frame has a
suggestion (cont finite). The chain from the continuous suggestion c to the steering sent s is split exactly:

  c - s = (c - clip(c))                      limit 15                     [clip]
        + (clip(c) - round(clip(c)))         plain rounding to an integer [round]
        + (round(clip(c)) - desired)         hysteresis and centre band   [hyst]
        + (desired - ideal)                  rate limit (step_units per interval_s), no other command in the way [rate]
        + (ideal - s)                        command queue: the steering waits for other commands, the 0.1 s command
                                             interval, start sequences, holds, etc. [queue]

ideal: a tracker that moves toward desired by at most step_units every interval_s, at the first 10 ms tick allowed,
starting from the steering really sent at the start of each rolling stretch (reset at every stop).

The filter target itself against the recorded car (reference = measured yaw rate and speed, wheelbase 2.7 m, as
turn_onset.py of v0.32.6; an estimate from the video, not a sensor): MAE of c - ref, the delay d that minimises it
(c(t) against ref(t - d), searched 0-1.5 s), and the MAE left at that delay. Same for the raw per-frame target
(before median and filter), the shown angle and the steering sent.

Two weightings: per 10 ms of video ('time') and per video frame ('frame').
Cost columns: steering commands per minute, 'chatter' (a value sent and sent back within 1 s), steering while the
recorded car drives straight (|ref| < 0.2 for the surrounding 2 s, |s| >= 1, % of that time), protocol violations.
"""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

WHEELBASE = 2.7
STAGES = ("clip", "round", "hyst", "rate", "queue")
STAGE_TEXT = {"clip": "上限 15 截断", "round": "取整（四舍五入）", "hyst": "回差 / 回中带",
              "rate": "限速（每 0.2 s 最多 2 个单位）", "queue": "排队（指令间隔、油门/换挡、起步序列）"}


def load(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def smooth(values, size):
    kernel = np.ones(size) / size
    filled = np.where(np.isfinite(values), values, 0.)
    weight = np.convolve(np.isfinite(values).astype(float), kernel, "same")
    return np.where(weight > .5, np.convolve(filled, kernel, "same") / np.maximum(weight, 1e-9), np.nan)


def reference(records):
    yaw = np.array([np.nan if r["yaw"] is None else r["yaw"] for r in records], float)
    speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in records], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        front = np.degrees(np.arctan(WHEELBASE * np.radians(smooth(yaw, 9)) / np.maximum(speed, .1)))
    front[~(speed > 3.)] = np.nan
    return front


def per_frame(records, key):
    out = np.full(len(records), np.nan)
    for i, r in enumerate(records):
        v = r.get(key)
        if r["valid"] and r["kind"] == "suggested" and v is not None:
            out[i] = v / (r["ratio"] or 15.)
    return out


def ideal_tracker(t, desired, commanded, rolling, step, interval):
    y = np.full(len(t), np.nan)
    cur, last = math.nan, -math.inf
    for k in range(len(t)):
        if not rolling[k] or not np.isfinite(commanded[k]):
            cur, last = math.nan, -math.inf
            continue
        if not np.isfinite(cur):
            cur = float(commanded[k])
        d = desired[k]
        if np.isfinite(d) and d != cur and t[k] - last >= interval - 1e-9:
            cur += max(-step, min(step, d - cur))
            last = t[k]
        y[k] = cur
    return y


def q(v, p):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, p)) if len(v) else math.nan


def best_delay(x, ref, t, mask, max_s=1.5):
    """Delay d (s) minimising MAE of x(t) against ref(t - d)."""
    fps = 1. / np.median(np.diff(t[:2000]))
    best = (math.inf, 0.)
    for lag in range(0, int(max_s * fps) + 1):
        a, b, m = x[lag:], ref[:len(ref) - lag], mask[lag:] & np.isfinite(ref[:len(ref) - lag])
        if m.sum() < 100:
            continue
        e = float(np.mean(np.abs(a[m] - b[m])))
        if e < best[0]:
            best = (e, lag / fps)
    return best[1], best[0]


def straight_mask(ref, fps):
    absref = np.abs(np.nan_to_num(ref, nan=9.))
    w = int(round(fps))
    return np.convolve((absref < .2).astype(float), np.ones(2 * w + 1), "same") >= 2 * w + 1


def analyse(full, sim, step, interval):
    acc = {k: {"time": [], "frame": []} for k in STAGES + ("total",)}
    bend_acc = {k: [] for k in STAGES + ("total",)}
    filt = {k: [] for k in ("raw", "filt", "shown", "sent")}
    cost = dict(steer=0, chatter=0, minutes=0., wrong=0, straight=0, viol=0, cmds=0, move_minutes=0.)
    for video, data in full["videos"].items():
        rec = data["records"]
        s = sim["videos"][video]
        t, c, des, cmd, rol = s["t"], s["cont"].astype(float), s["desired"].astype(float), \
            s["commanded"].astype(float), s["rolling"]
        limit = sim["options"]["steering"]["max_units"]
        clip = np.clip(c, -limit, limit)
        rnd = np.floor(clip + .5)
        ideal = ideal_tracker(t, des, cmd, rol, step, interval)
        ok = rol & np.isfinite(c) & np.isfinite(des) & np.isfinite(cmd) & np.isfinite(ideal)
        parts = dict(clip=c - clip, round=clip - rnd, hyst=rnd - des, rate=des - ideal, queue=ideal - cmd)
        parts["total"] = c - cmd
        ft = np.array([r["t"] for r in rec])
        fidx = np.clip(np.searchsorted(t, ft - 1e-9), 0, len(t) - 1)
        ref = reference(rec)
        tref = np.interp(t, ft, np.nan_to_num(ref, nan=0.))
        tref[~np.isfinite(np.interp(t, ft, ref))] = np.nan
        bend = ok & (np.abs(np.nan_to_num(tref)) >= .5)
        for k, v in parts.items():
            acc[k]["time"].append(np.abs(v[ok]))
            acc[k]["frame"].append(np.abs(v[fidx][ok[fidx]]))
            bend_acc[k].append(np.abs(v[bend]))
        # filter target and the other angles against the recorded car, per frame, while rolling
        mask = rol[fidx] & np.isfinite(ref)
        series = dict(raw=per_frame(rec, "raw"), filt=per_frame(rec, "filt"), shown=per_frame(rec, "angle_deg"),
                      sent=cmd[fidx])
        valid = np.isfinite(series["filt"])
        for k, x in series.items():
            m = mask & valid & np.isfinite(x)
            d, e = best_delay(x, ref, ft, m)
            filt[k].append((float(np.mean(np.abs(x[m] - ref[m]))), d, e, int(m.sum())))
        fps = 1. / np.median(np.diff(ft[:2000]))
        calm = straight_mask(ref, fps)[fidx] if False else None
        cal = straight_mask(tref, 100.) & rol & np.isfinite(cmd)
        cost["wrong"] += int((cal & (np.abs(cmd) >= 1)).sum())
        cost["straight"] += int(cal.sum())
        steer = [(u, x) for u, x, _ in s["sent"] if x.startswith("AT+T")]
        vals = [(u, 0 if x == "AT+TM" else int(x[5:]) * (1 if x[4] == "L" else -1)) for u, x in steer]
        cost["steer"] += len(steer)
        cost["cmds"] += len(s["sent"])
        cost["chatter"] += sum(1 for (t1, v1), (_, v2), (t3, v3) in zip(vals, vals[1:], vals[2:])
                               if v1 == v3 != v2 and t3 - t1 <= 1.)
        cost["minutes"] += (t[-1] - t[0]) / 60.
        cost["move_minutes"] += rol.sum() * .01 / 60.
        cost["viol"] += len(s["violations"])
    return acc, bend_acc, filt, cost


def table(name, acc, bend_acc):
    lines = [f"### {name}", "",
             "| 环节 | 时间加权 MAE | 时间 P90 | 按帧 MAE | 按帧 P90 | 弯道(|参考|≥0.5) MAE | 占各环节绝对误差之和 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    tot = {k: np.concatenate(acc[k]["time"]) for k in acc}
    fr = {k: np.concatenate(acc[k]["frame"]) for k in acc}
    bd = {k: np.concatenate(bend_acc[k]) for k in bend_acc}
    denom = sum(float(tot[k].sum()) for k in STAGES)
    for k in STAGES + ("total",):
        share = "—" if k == "total" else f"{100. * tot[k].sum() / denom:.1f}%"
        label = "合计：连续期望 − 实际发出" if k == "total" else STAGE_TEXT[k]
        lines.append(f"| {label} | {tot[k].mean():.3f} | {q(tot[k], .9):.2f} | {fr[k].mean():.3f} | "
                     f"{q(fr[k], .9):.2f} | {bd[k].mean():.3f} | {share} |")
    lines.append(f"\n（{len(tot['total'])} 个 10 ms 样本，约 {len(tot['total']) / 6000:.1f} 分钟行驶；按帧 {len(fr['total'])} 帧）")
    return "\n".join(lines)


def filter_table(name, filt):
    text = {"raw": "本帧原始目标（中值、滤波之前）", "filt": "滤波目标（车辆跟的角）", "shown": "显示角",
            "sent": "实际发出的整数指令"}
    lines = [f"### {name}：相对原车实测转向（参考）", "",
             "| 角 | MAE（单位） | 最佳滞后 d（秒，四段） | 按 d 对齐后的 MAE |", "|---|---:|---|---:|"]
    for k, rows in filt.items():
        n = sum(r[3] for r in rows)
        mae = sum(r[0] * r[3] for r in rows) / n
        left = sum(r[2] * r[3] for r in rows) / n
        lines.append(f"| {text[k]} | {mae:.3f} | {' / '.join(f'{r[1]:.2f}' for r in rows)} | {left:.3f} |")
    return "\n".join(lines)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full", type=Path)
    a.add_argument("sims", nargs="+")
    args = a.parse_args()
    full = load(args.full)
    costs = []
    for item in args.sims:
        name, path = item.split("=", 1)
        sim = load(path)
        st = sim["options"]["steering"]
        acc, bend_acc, filt, cost = analyse(full, sim, int(st["step_units"]), float(st["interval_s"]))
        print(table(name, acc, bend_acc))
        print()
        print(filter_table(name, filt))
        print()
        costs.append((name, cost))
    print("| 方案 | 转向指令/分钟 | 全部指令 | 1 秒内打回原值 | 直行时打着方向（时间占比） | 协议违规 |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, c in costs:
        print(f"| {name} | {c['steer'] / c['minutes']:.1f}（{c['steer']} 条） | {c['cmds']} | {c['chatter']} | "
              f"{100. * c['wrong'] / max(c['straight'], 1):.2f}% | {c['viol']} |")


if __name__ == "__main__":
    main()
