"""逐帧自运动：偏航角速度 ω、俯仰角速度 q、FOE 偏移 (γ, δ)，逐帧稳健加权最小二乘。

记号（像素）：f 焦距，(cx, cy) 主点，θ 俯仰角（向下为正），x = u − cx，y = v − cy。
- 偏航（绕铅垂轴，左转 ω > 0，rad/帧）光流 ω·a：
    a_u = f·cosθ − y·sinθ + x²·cosθ/f，  a_v = x·sinθ + x·y·cosθ/f
  （铅垂方向在图像中的投影点 y = f·cotθ 处光流为 0；地平线上的点只有水平光流）
- 俯仰角速度 q（画面下移为正）光流 q·b：b_u = x·y/f，b_v = f + y²/f
- 平移光流 τ·(p − e)，τ = T_z/Z 随点变化（未知），e 为本帧 FOE。
取 n ⟂ (p − e₀)（e₀ 为假设的 FOE），记 e = e₀ + (γ, δ)：
    n·d = ω·(n·a) + q·(n·b) − τ·(n_u·γ + n_v·δ)
未知深度只通过 τ 出现在 FOE 偏移项里，τ 用去旋转后的径向光流 /|p − e₀| 估计。
γ、δ 吸收转弯时相机（在后轴之前）的侧向速度和颠簸，因此 ω 不受“相机到后轴距离”未知的影响。
"""
from __future__ import annotations

import math

import numpy as np


def rot_basis(u, v, f: float, cx: float, cy: float, theta: float):
    x, y = u - cx, v - cy
    ct, st = math.cos(theta), math.sin(theta)
    return (f * ct - y * st + x * x * ct / f, x * st + x * y * ct / f, x * y / f, f + y * y / f)


def group_median(vals: np.ndarray, groups: np.ndarray, n: int) -> np.ndarray:
    order = np.lexsort((vals, groups))
    g, s = groups[order], vals[order]
    cnt = np.bincount(g, minlength=n)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    out = np.full(n, np.nan)
    has = cnt > 0
    out[has] = s[start[has] + (cnt[has] - 1) // 2]
    return out


def egomotion(tr: dict, f: float, cx: float, cy: float, foe_u: float, foe_v: float, sigma_e: float = 80.0,
              iters: int = 6, min_r_px: float = 25.0, tau_max: float = 0.5, sigma_floor: float = 0.12,
              min_inliers: int = 15, max_sd_omega: float = 1e-3, include_roll: bool = False) -> dict:
    """返回逐帧 omega、q、FOE 偏移及质量。

    include_roll=True 为流式跟踪另外估计绕光轴的侧倾分量；默认保留自标定的四参数模型。
    """
    nf = int(tr["n_frames"])
    fr = np.asarray(tr["frame"], np.int64)
    u, v, du, dv = (np.asarray(tr[k], np.float64) for k in ("u", "v", "du", "dv"))
    ru, rv = u - foe_u, v - foe_v
    rr = np.hypot(ru, rv)
    k = rr > min_r_px
    fr, u, v, du, dv, ru, rv, rr = (a[k] for a in (fr, u, v, du, dv, ru, rv, rr))
    theta = math.atan((cy - foe_v) / f)
    au, av, bu, bv = rot_basis(u, v, f, cx, cy, theta)
    nu, nv = -rv / rr, ru / rr
    A, B, y = nu * au + nv * av, nu * bu + nv * bv, nu * du + nv * dv
    C = nu * (-(v-cy)) + nv * (u-cx)  # 画面绕光轴旋转；流式跟踪吸收车身侧倾
    rc = (ru*(-(v-cy))+rv*(u-cx))/rr
    ra, rb, rd = (ru * au + rv * av) / rr, (ru * bu + rv * bv) / rr, (ru * du + rv * dv) / rr
    del u, v, du, dv, ru, rv, au, av, bu, bv
    npar = 5 if include_roll else 4
    P = np.zeros((nf, npar))
    w = np.ones(len(y))
    s = np.full(nf, 0.5)
    prior = np.array([1 / 0.2 ** 2, 1 / 0.2 ** 2, 1 / sigma_e ** 2, 1 / sigma_e ** 2])
    if include_roll:
        prior = np.r_[prior,1/0.2**2]
    for it in range(iters):
        radial = rd - P[fr,0]*ra - P[fr,1]*rb
        if include_roll:
            radial -= P[fr,4]*rc
        tau = np.clip(radial / rr, 0.0, tau_max)
        X = (A, B, -tau * nu, -tau * nv, C) if include_roll else (A, B, -tau * nu, -tau * nv)
        ww = w / s[fr] ** 2
        M = np.zeros((nf, npar, npar))
        b = np.zeros((nf, npar))
        for i in range(npar):
            wx = ww * X[i]
            b[:, i] = np.bincount(fr, wx * y, minlength=nf)
            for j in range(i, npar):
                M[:, i, j] = M[:, j, i] = np.bincount(fr, wx * X[j], minlength=nf)
        M[:, np.arange(npar), np.arange(npar)] += prior
        P = np.linalg.solve(M, b[..., None])[..., 0]
        res = y - sum(P[fr,i]*X[i] for i in range(npar))
        s = np.maximum(1.4826 * np.nan_to_num(group_median(np.abs(res), fr, nf), nan=1.0), sigma_floor)
        z = np.abs(res) / s[fr]
        if it < 2:
            w = np.minimum(1.0, 1.5 / np.maximum(z, 1e-9))                       # Huber
        else:
            w = np.where(z < 4.685, (1 - (z / 4.685) ** 2) ** 2, 0.0)          # Tukey：剔除运动物体
    cov = np.linalg.inv(M)
    sd = np.sqrt(np.maximum(cov[:, np.arange(npar), np.arange(npar)], 0.0))
    n_in = np.bincount(fr, (w > 0.5).astype(float), minlength=nf)
    valid = (n_in >= min_inliers) & (sd[:, 0] <= max_sd_omega) & np.isfinite(P[:, 0])
    result = {"omega": P[:, 0], "q": P[:, 1], "gamma": P[:, 2], "delta": P[:, 3], "sd_omega": sd[:, 0],
            "sd_gamma": sd[:, 2], "sd_delta": sd[:, 3], "n_inlier": n_in, "sigma_px": s, "valid": valid,
            "f": f, "foe": (foe_u, foe_v), "theta": theta}
    if include_roll:
        result.update(roll=P[:,4],sd_roll=sd[:,4])
    return result


def integrate_heading(em: dict, fps: float, first: int, last: int):
    """ω 在转移 [first, last) 内积分为航向（rad，左转为正）；无效帧按相邻有效值线性插值。
    返回 t（帧时刻 s，长度 last−first+1）、psi（相对第 first 帧）、info。"""
    idx = np.arange(first, last)
    ok = em["valid"][first:last]
    if ok.sum() < 10:
        raise ValueError("有效帧过少，无法积分视觉航向")
    om = np.interp(idx, idx[ok], em["omega"][first:last][ok])
    psi = np.concatenate([[0.0], np.cumsum(om)])
    bad = np.concatenate([[0], (~ok).astype(int), [0]])
    d = np.diff(bad)
    runs = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    info = {"valid_ratio": round(float(ok.mean()), 4), "max_gap_frames": int(runs.max()) if len(runs) else 0}
    return np.arange(first, last + 1) / fps, psi, info


def heading_like_gps(t: np.ndarray, psi: np.ndarray, t_grid: np.ndarray, lag_s: float = 0.0) -> np.ndarray:
    """把视觉航向处理成与 OSD GPS 航向可比的形式：GPS(t) 对应视觉 t − lag 时刻；GPS 航向由相隔 2 s 的
    位置差得到，所以先做 2 s 滑动平均，再做与位置相同的 savgol(5, 2)。"""
    from scipy.signal import savgol_coeffs

    C = np.concatenate([[0.0], np.cumsum(0.5 * (psi[1:] + psi[:-1]) * np.diff(t))])
    tt = np.asarray(t_grid, float) - lag_s
    m = (np.interp(tt + 1.0, t, C) - np.interp(tt - 1.0, t, C)) / 2.0
    m[(tt - 1.0 < t[0]) | (tt + 1.0 > t[-1])] = np.nan
    out = np.convolve(m, savgol_coeffs(5, 2)[::-1], mode="same")
    out[:2] = out[-2:] = np.nan
    return out
