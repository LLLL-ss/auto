"""Fit vehicle.steering.units_per_front_wheel_deg (and the steering ratio) from measurements on the REAL vehicle.

本工具只做拟合，不含任何标定值：没有实车测量数据就不能用。v0.34.0 起提供；此前 units_per_front_wheel_deg = 1.0
与 steering_ratio = 15 都是假设值，从未标定。

两种测量（可以只做一种）：

1. 原地测量（static）：车辆停稳、前轮离地或在转盘上，逐个发 AT+TL1…TL15、AT+TR1…TR15，每个数值下用量角器
   （或四轮定位仪）量前轮转角；同时读了方向盘转角的，还能求转向比。CSV 列：
       units, front_wheel_deg[, steering_wheel_deg]
   左正右负（units：TL 为正、TR 为负；角度：向左为正）。每侧至少 3 个不同的非零数值。

2. 稳态绕圈（circle）：空旷场地，低速（建议 2–4 m/s）保持一个转向数值不变，绕圈至少 3 秒；记录时间、发出的
   转向数值、车速和偏航角速度（GNSS/IMU，不要用本软件的画面估计）。CSV 列：
       t_s, units, speed_mps, yaw_rate_deg_s
   前轮角按自行车模型 δ = atan(L·r / v) 计算（L 轴距，--wheelbase，默认 2.7 m 也只是档案值，请按实车填）。
   只用转向数值保持不变至少 --hold-s 秒、且去掉每段开头 --settle-s 秒的样本，车速须高于 --min-speed。
   低速、小侧偏角下才近似成立；轮胎侧偏会让高速时偏小。

拟合：前轮角 = k · units + b（最小二乘），k 为每单位前轮角（度），b 为零位偏差；
      units_per_front_wheel_deg = 1 / k；左右分别拟合给出对称性；残差的均方根和最大值。
      有方向盘角时：转向比 = 方向盘角对前轮角的过原点斜率。
输出写到标准输出（可加 --json 保存）。是否把结果写进配置由你决定：本工具不改任何配置文件。

  python tools/calibrate_steering_units.py static 测量.csv [--json 结果.json]
  python tools/calibrate_steering_units.py circle 绕圈.csv [--wheelbase 2.7] [--json 结果.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

MIN_PER_SIDE = 3


class CalibrationError(ValueError):
    pass


def _fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    a = np.vstack([x, np.ones_like(x)]).T
    (k, b), *_ = np.linalg.lstsq(a, y, rcond=None)
    residual = y - (k * x + b)
    return float(k), float(b), residual


def fit_units(units, front_deg, wheel_deg=None) -> dict:
    """Fit front wheel angle (deg) against the protocol units. Raises CalibrationError when the data cannot
    support a fit (too few distinct values on a side, no slope, non-finite values)."""
    u = np.asarray(units, float)
    f = np.asarray(front_deg, float)
    if u.shape != f.shape or not len(u):
        raise CalibrationError("转向数值与前轮角的个数不同或为空")
    if not (np.isfinite(u).all() and np.isfinite(f).all()):
        raise CalibrationError("数据里有空值或非数字")
    if np.any(np.abs(u) > 30) or np.any(u != np.round(u)):
        raise CalibrationError("转向数值必须是 −30…30 的整数（协议）")
    for side, name in ((u > 0, "左（TL）"), (u < 0, "右（TR）")):
        if len(set(u[side])) < MIN_PER_SIDE:
            raise CalibrationError(f"{name}只有 {len(set(u[side]))} 个不同的非零数值，至少要 {MIN_PER_SIDE} 个")
    k, b, residual = _fit(u, f)
    if not k > 0:
        raise CalibrationError(f"拟合斜率 {k:.4f} 度/单位不为正：检查左右符号（左正右负）")
    left = _fit(u[u > 0], f[u > 0])[0]
    right = _fit(u[u < 0], f[u < 0])[0]
    out = dict(samples=int(len(u)), deg_per_unit=k, zero_offset_deg=b, units_per_front_wheel_deg=1. / k,
               deg_per_unit_left=left, deg_per_unit_right=right,
               asymmetry=abs(left - right) / ((left + right) / 2.),
               residual_rms_deg=float(np.sqrt(np.mean(residual ** 2))),
               residual_max_deg=float(np.max(np.abs(residual))))
    if wheel_deg is not None:
        w = np.asarray(wheel_deg, float)
        ok = np.isfinite(w) & (np.abs(f) > .5)
        if ok.sum() >= 2 * MIN_PER_SIDE:
            ratio = float(np.sum(w[ok] * f[ok]) / np.sum(f[ok] ** 2))
            out.update(steering_ratio=ratio,
                       steering_ratio_spread=float(np.std(w[ok] / f[ok])))
    return out


def steady_segments(t, units, speed, yaw, hold_s=3., settle_s=1., min_speed=1.5):
    """Samples of the circle test usable for the fit: the steering held unchanged at least hold_s, without the first
    settle_s of each hold, above min_speed. Returns (units, front-wheel-equivalent yaw/speed pairs)."""
    t, units, speed, yaw = (np.asarray(x, float) for x in (t, units, speed, yaw))
    if not (np.diff(t) > 0).all():
        raise CalibrationError("时间必须严格递增")
    keep = np.zeros(len(t), bool)
    start = 0
    for k in range(1, len(t) + 1):
        if k == len(t) or units[k] != units[start]:
            if t[k - 1] - t[start] >= hold_s:
                keep[start:k] = t[start:k] >= t[start] + settle_s
            start = k
    keep &= np.isfinite(speed) & np.isfinite(yaw) & (speed > min_speed)
    return keep


def fit_circle(t, units, speed, yaw_deg_s, wheelbase=2.7, **kw) -> dict:
    keep = steady_segments(t, units, speed, yaw_deg_s, **kw)
    u, v, r = (np.asarray(x, float)[keep] for x in (units, speed, yaw_deg_s))
    if not len(u):
        raise CalibrationError("没有满足条件（数值保持、车速）的稳态样本")
    values = sorted(set(u))
    # one point per held value: the median front-wheel angle of its samples
    front = np.degrees(np.arctan(wheelbase * np.radians(r) / v))
    mu = np.array(values)
    mf = np.array([np.median(front[u == x]) for x in values])
    out = fit_units(mu, mf)
    out.update(method="circle", wheelbase_m=wheelbase, steady_samples=int(keep.sum()),
               speed_mps_range=[float(v.min()), float(v.max())])
    return out


def read_csv(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise CalibrationError(f"{path} 没有数据行")
    return {key: [float(row[key]) if row[key] not in ("", None) else math.nan for row in rows] for key in rows[0]}


def report(result: dict) -> str:
    lines = [f"样本 {result['samples']}" + (f"（稳态样本 {result['steady_samples']}）" if "steady_samples" in result else ""),
             f"每单位前轮角：{result['deg_per_unit']:.3f}°（左 {result['deg_per_unit_left']:.3f}°，"
             f"右 {result['deg_per_unit_right']:.3f}°，不对称 {100 * result['asymmetry']:.1f}%）",
             f"零位偏差：{result['zero_offset_deg']:+.2f}°（AT+TM 时前轮的偏角估计）",
             f"→ vehicle.steering.units_per_front_wheel_deg ≈ {result['units_per_front_wheel_deg']:.3f}",
             f"残差：均方根 {result['residual_rms_deg']:.2f}°，最大 {result['residual_max_deg']:.2f}°"]
    if "steering_ratio" in result:
        lines.append(f"→ steering_wheel.steering_ratio ≈ {result['steering_ratio']:.2f}"
                     f"（逐点离散 {result['steering_ratio_spread']:.2f}）")
    if result["asymmetry"] > .1:
        lines.append("注意：左右相差超过 10%，单一换算系数会让一侧偏大，先检查转向机构或测量。")
    lines.append("本工具不修改配置；结果只适用于测量用的这台车。")
    return "\n".join(lines)


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("method", choices=("static", "circle"))
    a.add_argument("csv", type=Path)
    a.add_argument("--wheelbase", type=float, default=2.7)
    a.add_argument("--hold-s", type=float, default=3.)
    a.add_argument("--settle-s", type=float, default=1.)
    a.add_argument("--min-speed", type=float, default=1.5)
    a.add_argument("--json", type=Path)
    args = a.parse_args(argv)
    try:
        data = read_csv(args.csv)
        if args.method == "static":
            result = fit_units(data["units"], data["front_wheel_deg"], data.get("steering_wheel_deg"))
            result["method"] = "static"
        else:
            result = fit_circle(data["t_s"], data["units"], data["speed_mps"], data["yaw_rate_deg_s"],
                                args.wheelbase, hold_s=args.hold_s, settle_s=args.settle_s,
                                min_speed=args.min_speed)
    except (CalibrationError, KeyError) as exc:
        print(f"无法标定：{exc}", file=sys.stderr)
        return 2
    print(report(result))
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
