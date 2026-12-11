"""用 GPS 航向变化标定等效焦距，用直道帧标定行驶方向消失点（FOE）。

主估计（预先确定，不按结果调整）：窗口 6/10/14 s，|GPS 航向变化| ≥ 10°，窗口两端 GPS 角速度 ≤ 2°/s
（两端都在直道上，消除转弯中“行驶方向 ≠ 车头方向”的侧偏角偏差）。合格窗口不足 30 个时退回到全部窗口，
并在结果中注明。斜率为视觉对 GPS 的过原点稳健回归（GPS 为自变量）。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .egomotion import egomotion, heading_like_gps, integrate_heading


def window_pairs(t, hg, hv, rate, ok, windows) -> pd.DataFrame:
    """所有长度为 w 的窗口：GPS / 视觉航向变化（rad）与两端 GPS 角速度。"""
    bad = np.concatenate([[0], np.cumsum(~(ok & np.isfinite(hg) & np.isfinite(hv)))])
    rows = []
    for w in windows:
        i = np.arange(0, len(t) - w)
        j = i + w
        good = (bad[j + 1] - bad[i]) == 0
        i, j = i[good], j[good]
        rows.append(pd.DataFrame({"t0": t[i], "w": w, "dg": hg[j] - hg[i], "dv": hv[j] - hv[i],
                                  "rate_end": np.maximum(np.abs(rate[i]), np.abs(rate[j]))}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def robust_slope(x, y, iters: int = 8) -> float:
    """y ≈ k·x（过原点，x 为 GPS），Huber 加权。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5:
        return float("nan")
    k = float(np.sum(x * y) / np.sum(x * x))
    for _ in range(iters):
        r = y - k * x
        s = max(1.4826 * float(np.median(np.abs(r))), 1e-4)
        w = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-12))
        k = float(np.sum(w * x * y) / np.sum(w * x * x))
    return k


def select(df: pd.DataFrame, min_turn_deg: float, end_rate_dps: float | None):
    m = np.abs(df.dg) >= math.radians(min_turn_deg)
    if end_rate_dps is not None:
        m &= df.rate_end <= math.radians(end_rate_dps)
    return df[m]


def estimate_lag(t, hg, ok, tv, psi, lags) -> float:
    rg = np.gradient(hg)
    best, best_r = 0.0, -2.0
    for L in lags:
        rv = np.gradient(heading_like_gps(tv, psi, t, L))
        m = ok & np.isfinite(rg) & np.isfinite(rv)
        if m.sum() > 30:
            r = float(np.corrcoef(rg[m], rv[m])[0, 1])
            if r > best_r:
                best, best_r = float(L), r
    return best


def estimate_foe(em: dict, fps: float, gps: pd.DataFrame, ok_g: np.ndarray, first: int, last: int,
                 rate_dps: float, omega_dps: float, min_speed: float):
    """直道帧（GPS 与视觉角速度都很小、车速足够）上 FOE 的中位数。返回 (u, v, 帧号数组)。"""
    idx = np.arange(first, last)
    tk = (idx + 0.5) / fps
    g_rate = np.interp(tk, gps.t, np.abs(gps.heading_rate))
    g_ok = np.interp(tk, gps.t, ok_g.astype(float)) > 0.99
    g_spd = np.interp(tk, gps.t, gps.speed)
    om = np.convolve(np.nan_to_num(em["omega"][first:last]), np.ones(9) / 9, mode="same") * fps
    sel = (g_ok & (g_rate <= math.radians(rate_dps)) & (np.abs(om) <= math.radians(omega_dps))
           & (g_spd >= min_speed) & em["valid"][first:last] & (em["sd_gamma"][first:last] < 15)
           & (em["sd_delta"][first:last] < 15))
    k = idx[sel]
    fu, fv = em["foe"]
    return fu + float(np.median(em["gamma"][k])) if len(k) else fu, \
        fv + float(np.median(em["delta"][k])) if len(k) else fv, k


def block_ci(t0: np.ndarray, stat, n_boot: int = 300, block_s: float = 60.0, seed: int = 0):
    """按 block_s 分块的块自助法 95% 区间。stat(行号数组) → 数值。"""
    rng = np.random.default_rng(seed)
    if len(t0) == 0:
        return float("nan"), float("nan"), 0
    blk = np.floor(np.asarray(t0) / block_s).astype(int)
    ub = np.unique(blk)
    members = [np.flatnonzero(blk == b) for b in ub]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ub), len(ub))
        v = stat(np.concatenate([members[p] for p in pick]))
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot // 2:
        return float("nan"), float("nan"), len(ub)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(ub)


DEFAULTS = dict(windows_s=(6, 10, 14), min_turn_deg=10.0, end_rate_dps=2.0, min_windows=30, min_speed_mps=4.0,
                max_gap_s=3.0, lag_search_s=3.0, foe_rate_dps=1.5, foe_omega_dps=1.0, sigma_e_px=80.0,
                max_iter=8, accept_ci_rel=0.10, accept_min_blocks=6, accept_foe_frames=300,
                accept_foe_ci_px=0.04, ground_below_foe=0.10, ground_max_row=0.86, ground_half_width=0.30)


def estimate_height(tr: dict, em: dict, frames: np.ndarray, gps: pd.DataFrame, o: dict):
    """直道帧上路面点的 τ = T_z / Z_c 与 GPS 车速 → 相机离地高度（m）。
    地面点 Z_c = h / down，down = cosθ·(v − v_h)/f，T_z = V·cosθ·cosψ_c / fps，故 h = T_z·down / τ。
    h 与 f 成反比（只有 f·h 可观测），所以依赖自标定焦距。返回 (h, 每帧中位数, 帧号)。"""
    from .egomotion import rot_basis

    fps, f, (fu, fv), th = tr["fps"], em["f"], em["foe"], em["theta"]
    W, H = tr["width"], tr["height"]
    cx, cy = W / 2, H / 2
    m = np.isin(tr["frame"], frames)
    fr = np.asarray(tr["frame"][m], np.int64)
    u, v, du, dv = (np.asarray(tr[k][m], float) for k in ("u", "v", "du", "dv"))
    eu, ev = fu + em["gamma"][fr], fv + em["delta"][fr]
    au, av, bu, bv = rot_basis(u, v, f, cx, cy, th)
    tu, tv = du - em["omega"][fr] * au - em["q"][fr] * bu, dv - em["omega"][fr] * av - em["q"][fr] * bv
    ru, rv = u - eu, v - ev
    tau = (tu * ru + tv * rv) / (ru * ru + rv * rv)
    g = (rv > o["ground_below_foe"] * H) & (v < o["ground_max_row"] * H) & (np.abs(ru) < o["ground_half_width"] * W) \
        & (tau > 1e-4)
    psi_c = math.atan((fu - cx) * math.cos(th) / f)
    spd = np.interp((fr + 0.5) / fps, gps.t, gps.speed)
    hj = spd * math.cos(th) * math.cos(psi_c) / fps * (math.cos(th) * rv / f) / np.where(g, tau, np.nan)
    df = pd.DataFrame({"fr": fr[g], "h": hj[g]})
    per = df.groupby("fr").h.agg(["median", "size"])
    per = per[per["size"] >= 8]
    if len(per) < 50:
        return float("nan"), per["median"], per.index.values
    return float(np.median(per["median"])), per["median"], per.index.values


def evaluate(tr: dict, gps: pd.DataFrame, f: float, cx: float, cy: float, foe: tuple[float, float],
             opts: dict | None = None) -> dict:
    """固定 (f, FOE) 时视觉航向变化对 GPS 的斜率（1 = 角度大小一致）及块自助 95% 区间。
    交叉验证用：f、FOE 来自另一段视频；时延只用本段估计（相关系数与尺度无关）。"""
    o = {**DEFAULTS, **(opts or {})}
    fps, first, last = tr["fps"], int(tr["start_frame"]), int(tr["end_frame"])
    g = gps[(gps.t >= first / fps + 2.0) & (gps.t <= last / fps - 2.0)].reset_index(drop=True)
    ok_g = ((g.speed >= o["min_speed_mps"]) & (g.gap <= o["max_gap_s"])).values
    tg, hg, rate = g.t.values, g.heading.values, g.heading_rate.values
    em = egomotion(tr, f, cx, cy, foe[0], foe[1], sigma_e=o["sigma_e_px"])
    tv, psi, _ = integrate_heading(em, fps, first, last)
    lag = estimate_lag(tg, hg, ok_g, tv, psi, np.arange(-o["lag_search_s"], o["lag_search_s"] + 1e-9, 0.25))
    pairs = window_pairs(tg, hg, heading_like_gps(tv, psi, tg, lag), rate, ok_g, o["windows_s"])
    strict = select(pairs, o["min_turn_deg"], o["end_rate_dps"])
    mode = "end_straight" if len(strict) >= o["min_windows"] else "all_windows"
    sel = strict if mode == "end_straight" else select(pairs, o["min_turn_deg"], None)
    dg, dv = sel.dg.values, sel.dv.values
    lo, hi, nb = block_ci(sel.t0.values, lambda r: robust_slope(dg[r], dv[r]))
    return {"f_px": round(f, 2), "foe": [round(foe[0], 1), round(foe[1], 1)], "slope": round(robust_slope(dg, dv), 4),
            "slope_ci95": [round(lo, 4), round(hi, 4)], "n_windows": int(len(sel)), "n_blocks": nb,
            "window_mode": mode, "lag_s": lag, "pearson_r": round(float(np.corrcoef(dg, dv)[0, 1]), 4)}


def calibrate(tr: dict, gps: pd.DataFrame, f0: float, cx: float, cy: float, foe0: tuple[float, float],
              opts: dict | None = None) -> tuple[dict, dict]:
    """返回 (结果字典, 诊断数据)。f0 为名义焦距，foe0 为初始 FOE（地平线/消失点估计）。"""
    o = {**DEFAULTS, **(opts or {})}
    fps, first, last = tr["fps"], int(tr["start_frame"]), int(tr["end_frame"])
    W, H = tr["width"], tr["height"]
    t_lo, t_hi = first / fps + 2.0, last / fps - 2.0
    g = gps[(gps.t >= t_lo) & (gps.t <= t_hi)].reset_index(drop=True)
    ok_g = ((g.speed >= o["min_speed_mps"]) & (g.gap <= o["max_gap_s"])).values
    tg, hg, rate = g.t.values, g.heading.values, g.heading_rate.values
    f, (fu, fv) = float(f0), (float(foe0[0]), float(foe0[1]))
    lags = np.arange(-o["lag_search_s"], o["lag_search_s"] + 1e-9, 0.25)
    hist, lag, mode, nominal_k, converged = [], 0.0, None, None, False
    for it in range(int(o["max_iter"])):
        em = egomotion(tr, f, cx, cy, fu, fv, sigma_e=o["sigma_e_px"])
        tv, psi, info = integrate_heading(em, fps, first, last)
        if it == 0:
            lag = estimate_lag(tg, hg, ok_g, tv, psi, lags)
        hv = heading_like_gps(tv, psi, tg, lag)
        pairs = window_pairs(tg, hg, hv, rate, ok_g, o["windows_s"])
        if mode is None:
            strict = select(pairs, o["min_turn_deg"], o["end_rate_dps"])
            mode = "end_straight" if len(strict) >= o["min_windows"] else "all_windows"
        sel = select(pairs, o["min_turn_deg"], o["end_rate_dps"] if mode == "end_straight" else None)
        k = robust_slope(sel.dg, sel.dv)
        if not (np.isfinite(k) and k > 0.2):
            raise ValueError(f"视觉航向与 GPS 航向不一致（斜率 {k:.3f}，窗口 {len(sel)}），无法自标定")
        if it == 0:
            nominal_k, psi_nominal = k, hv.copy()
        nu, nv, kk = estimate_foe(em, fps, g, ok_g, first, last, o["foe_rate_dps"], o["foe_omega_dps"],
                                  o["min_speed_mps"])
        hist.append({"iter": it, "f_px": round(f, 2), "foe": [round(fu, 1), round(fv, 1)], "slope": round(k, 4),
                     "n_windows": int(len(sel)), "n_foe_frames": int(len(kk))})
        shift = math.hypot(nu - fu, nv - fv)
        f, fu, fv = f * k, nu, nv
        if abs(k - 1) < 0.002 and shift < 0.5:
            converged = True
            break
    em = egomotion(tr, f, cx, cy, fu, fv, sigma_e=o["sigma_e_px"])
    tv, psi, info = integrate_heading(em, fps, first, last)
    hv = heading_like_gps(tv, psi, tg, lag)
    pairs = window_pairs(tg, hg, hv, rate, ok_g, o["windows_s"])
    sel = select(pairs, o["min_turn_deg"], o["end_rate_dps"] if mode == "end_straight" else None)
    k_fin = robust_slope(sel.dg, sel.dv)
    _, _, kk = estimate_foe(em, fps, g, ok_g, first, last, o["foe_rate_dps"], o["foe_omega_dps"], o["min_speed_mps"])
    t0, dg, dv = sel.t0.values, sel.dg.values, sel.dv.values
    f_lo, f_hi, n_blk = block_ci(t0, lambda r: f * robust_slope(dg[r], dv[r]))
    tk = kk / fps
    gam, dlt = em["gamma"][kk], em["delta"][kk]
    u_lo, u_hi, _ = block_ci(tk, lambda r: fu + float(np.median(gam[r])) if len(r) else np.nan)
    v_lo, v_hi, _ = block_ci(tk, lambda r: fv + float(np.median(dlt[r])) if len(r) else np.nan)
    sens = _sensitivity(tr, pairs, sel, f, cx, cy, fu, fv, tg, hg, rate, ok_g, lag, mode, o, fps, first, last)
    h_m, h_per, h_fr = estimate_height(tr, em, kk, g, o)
    hv_ = np.asarray(h_per, float)
    h_lo, h_hi, _ = block_ci(np.asarray(h_fr) / fps, lambda r: float(np.median(hv_[r])) if len(r) else np.nan)
    resid = dv - k_fin * dg
    res = {
        "f_px": round(f, 2), "f_ci95": [round(f_lo, 1), round(f_hi, 1)], "hfov_deg": round(_hfov(f, W), 2),
        "f_nominal_px": round(f0, 2), "angle_scale_nominal": round(nominal_k, 4),
        "foe_u": round(fu, 1), "foe_v": round(fv, 1), "foe_u_ci95": [round(u_lo, 1), round(u_hi, 1)],
        "foe_v_ci95": [round(v_lo, 1), round(v_hi, 1)], "n_foe_frames": int(len(kk)),
        "pitch_deg": round(math.degrees(math.atan((cy - fv) / f)), 3),
        "yaw_deg": round(math.degrees(math.atan((fu - cx) * math.cos(math.atan((cy - fv) / f)) / f)), 3),
        "lag_s": lag, "window_mode": mode, "n_windows": int(len(sel)), "n_blocks": int(n_blk),
        "cam_height_m": round(h_m, 3), "cam_height_ci95": [round(h_lo, 3), round(h_hi, 3)],
        "n_height_frames": int(len(h_fr)),
        "slope_final": round(k_fin, 4), "converged": converged, "iterations": hist,
        "pearson_r": round(float(np.corrcoef(dg, dv)[0, 1]), 4),
        "resid_rms_deg": round(math.degrees(float(np.sqrt(np.mean(resid ** 2)))), 2),
        "valid_frame_ratio": info["valid_ratio"], "max_gap_frames": info["max_gap_frames"],
        "median_inliers": float(np.median(em["n_inlier"][first:last])), "sensitivity": sens, "options": o,
    }
    rel = (f_hi - f_lo) / f if np.isfinite(f_hi) else np.inf
    res["accepted_focal"] = bool(converged and n_blk >= o["accept_min_blocks"] and rel <= o["accept_ci_rel"])
    res["accepted_foe"] = bool(len(kk) >= o["accept_foe_frames"] and (u_hi - u_lo) <= o["accept_foe_ci_px"] * W
                               and (v_hi - v_lo) <= o["accept_foe_ci_px"] * H)
    diag = {"t": tg, "gps_heading": hg, "vis_heading": hv, "vis_heading_nominal": psi_nominal, "ok": ok_g,
            "sel": sel, "slope": k_fin}
    return res, diag


def _hfov(f: float, W: int) -> float:
    return math.degrees(2 * math.atan(W / 2 / f))


def _sensitivity(tr, pairs, sel, f, cx, cy, fu, fv, tg, hg, rate, ok_g, lag, mode, o, fps, first, last) -> dict:
    """主估计之外的变体：各自给出“使斜率为 1 的焦距”（一次线性更新）。"""
    def fk(df):
        return round(f * robust_slope(df.dg, df.dv), 1) if len(df) >= 5 else None

    out = {f"window_{w}s": fk(sel[sel.w == w]) for w in o["windows_s"]}
    out["all_windows"] = fk(select(pairs, o["min_turn_deg"], None))
    out["min_turn_20deg"] = fk(select(pairs, 20.0, o["end_rate_dps"] if mode == "end_straight" else None))
    mid = np.median(sel.t0) if len(sel) else 0
    out["first_half"], out["second_half"] = fk(sel[sel.t0 < mid]), fk(sel[sel.t0 >= mid])
    em = egomotion(tr, f, cx, cy, fu, fv, sigma_e=1e-3)                 # FOE 固定：不吸收侧向速度
    tv, psi, _ = integrate_heading(em, fps, first, last)
    p2 = window_pairs(tg, hg, heading_like_gps(tv, psi, tg, lag), rate, ok_g, o["windows_s"])
    out["foe_fixed"] = fk(select(p2, o["min_turn_deg"], o["end_rate_dps"] if mode == "end_straight" else None))
    return out
