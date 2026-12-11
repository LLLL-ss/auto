"""用视频叠加文字中的 GPS 轨迹检验视觉“道路方向角”（弱参考，非真值）。

思路：道路方向角 ψ 描述“前方 x_p 处道路相对当前车头的方向”。若车辆沿道路行驶，行驶 D 米后车辆航向
的变化 Δθ(D) 应与 ψ 同号、大小相关。GPS 来自 OCR 读取的 OSD（约 1 Hz、5 位小数分），只能作为弱参考。

用法：python tools/eval_gps_heading.py --frames 输出目录/frames.csv --osd outputs/osd/xxx_osd.csv --out 报告目录
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ruralav.gps import heading_change_ahead, load_gps  # noqa: E402


def vision_per_second(frames: pd.DataFrame, statuses) -> pd.DataFrame:
    f = frames[frames.status.isin(statuses) & frames.road_heading_deg.notna()].copy()
    f["sec"] = np.round(f.t_s).astype(int)
    agg = f.groupby("sec").agg(psi=("road_heading_deg", "median"), n=("road_heading_deg", "size"),
                               direction=("direction", lambda x: x.mode().iloc[0]))
    return agg[agg.n >= 4]


def matched_psi(psi_1hz: np.ndarray, lag_s: float) -> np.ndarray:
    """把每秒视觉 ψ 处理成与 GPS 航向变化可比：GPS(t) 对应视觉 t − lag；GPS 航向由相隔 2 s 的位置差得到，
    并经过 savgol(5, 2) 平滑，ψ 做同样的 2 s 滑动平均和 savgol。缺失值向窗口内传播。"""
    from scipy.signal import savgol_coeffs

    n = len(psi_1hz)
    x = np.arange(n) - lag_s
    i0 = np.clip(np.floor(x).astype(int), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    a = x - np.floor(x)
    sh = (1 - a) * psi_1hz[i0] + a * psi_1hz[i1]
    sh[(x < 0) | (x > n - 1)] = np.nan
    out = np.convolve(np.convolve(sh, [0.25, 0.5, 0.25], mode="same"), savgol_coeffs(5, 2), mode="same")
    out[:3] = out[-3:] = np.nan
    return out


def magnitude(gps_d: np.ndarray, psi: np.ndarray, thr: float) -> dict:
    """角度大小：视觉对 GPS 的过原点斜率（GPS 为自变量；GPS 噪声会使其偏小），只用 |GPS| ≥ thr 的秒。"""
    from ruralav.selfcalib.fit import robust_slope

    ok = np.isfinite(gps_d) & np.isfinite(psi) & (np.abs(gps_d) >= thr)
    a, b = gps_d[ok], psi[ok]
    if len(a) < 20:
        return {"n": int(len(a))}
    return {"n": int(len(a)), "slope_origin": round(float(np.sum(a * b) / np.sum(a * a)), 3),
            "slope_robust": round(robust_slope(a, b), 3), "median_ratio": round(float(np.median(b / a)), 3),
            "pearson_r": round(float(pearsonr(a, b)[0]), 3)}


def metrics(gps_d: np.ndarray, psi: np.ndarray, vis_dir: np.ndarray, thr: float) -> dict:
    ok = np.isfinite(gps_d) & np.isfinite(psi)
    a, b, vd = gps_d[ok], psi[ok], vis_dir[ok]
    if len(a) < 20:
        return {"n": int(len(a))}
    big = (np.abs(a) > thr) & (np.abs(b) > 3.0)
    lab = np.where(a > thr, "left", np.where(a < -thr, "right", "straight"))
    conf = {g: {v: int(((lab == g) & (vd == v)).sum()) for v in ("left", "straight", "right", "unknown")}
            for g in ("left", "straight", "right")}
    turn = lab != "straight"
    return {"n": int(len(a)), "pearson_r": round(float(pearsonr(a, b)[0]), 3),
            "spearman_rho": round(float(spearmanr(a, b)[0]), 3),
            "sign_agreement_when_turning": round(float((np.sign(a[big]) == np.sign(b[big])).mean()), 3) if big.any() else None,
            "n_turning": int(big.sum()), "slope_vision_vs_gps": round(float(np.polyfit(a, b, 1)[0]), 3),
            "turn_direction_recall": round(float((vd[turn] == lab[turn]).mean()), 3) if turn.any() else None,
            "confusion_gps_rows_vision_cols": conf}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--osd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d-prereg", type=float, default=14.0, help="预先指定的比较距离（m）：名义 h≈1.4 m × 预瞄 10h")
    ap.add_argument("--d-grid", default="5,8,11,14,18,22,27,33,40")
    ap.add_argument("--min-speed", type=float, default=3.0, help="m/s，低于该车速时 GPS 航向不可靠")
    ap.add_argument("--turn-thr", type=float, default=8.0, help="度，GPS 航向变化超过该值视为转弯")
    ap.add_argument("--lag", type=float, default=None, help="GPS 相对视频的时延（s），默认取 --selfcal 文件中的 lag_s")
    ap.add_argument("--selfcal", help="自标定结果 JSON：取相机高度 cam_height_m 把预瞄距离换成米，做角度大小检验")
    ap.add_argument("--mag-thr", type=float, default=10.0, help="度，角度大小检验只用 |GPS 航向变化| ≥ 该值的秒")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = pd.read_csv(a.frames)
    g = load_gps(Path(a.osd), fr.t_s.min(), fr.t_s.max())
    valid = (g.speed >= a.min_speed) & (g.gap <= 3.0)
    res = {"frames_csv": a.frames, "osd_csv": a.osd, "seconds_with_gps": int(len(g)),
           "seconds_valid_gps": int(valid.sum()), "turn_thr_deg": a.turn_thr, "min_speed_mps": a.min_speed}
    sc = json.load(open(a.selfcal, encoding="utf-8")) if a.selfcal else {}
    lag = a.lag if a.lag is not None else float(sc.get("lag_s", 0.0) or 0.0)
    h_m = sc.get("cam_height_m")
    meta = json.load(open(Path(a.frames).parent / "meta.json", encoding="utf-8")) \
        if (Path(a.frames).parent / "meta.json").exists() else {}
    xp_h = float(((meta.get("pipeline") or {}).get("preview_distance_h")) or 10.0)
    sets = {"ok": ["ok"], "usable": ["ok", "low", "hold"]}
    for name, st in sets.items():
        vis = vision_per_second(fr, st)
        idx = g.t.round().astype(int)
        psi = idx.map(vis.psi).values.astype(float)
        vdir = idx.map(vis.direction).fillna("unknown").values
        res[f"{name}_coverage"] = round(float(np.isfinite(psi[valid]).mean()), 3)
        scan = {}
        for D in [float(x) for x in a.d_grid.split(",")] + [a.d_prereg]:
            gd = np.where(valid, heading_change_ahead(g, D), np.nan)
            scan[f"{D:g}"] = metrics(gd, psi, vdir, a.turn_thr)
        res[f"{name}_prereg_D{a.d_prereg:g}m"] = scan[f"{a.d_prereg:g}"]
        best = max((k for k in scan if "spearman_rho" in scan[k]), key=lambda k: scan[k]["spearman_rho"], default=None)
        res[f"{name}_best_D_exploratory"] = {"D_m": best, **(scan[best] if best else {})}
        res[f"{name}_scan_spearman"] = {k: v.get("spearman_rho") for k, v in scan.items()}
        if h_m:
            D = float(h_m) * xp_h
            gd = np.where(valid, heading_change_ahead(g, D), np.nan)
            pm = matched_psi(psi, lag)
            res[f"{name}_magnitude"] = {
                "D_m": round(D, 2), "cam_height_m": h_m, "preview_distance_h": xp_h, "lag_s": lag,
                "matched": magnitude(gd, pm, a.mag_thr), "raw": magnitude(gd, psi, a.mag_thr),
                "matched_metrics": metrics(gd, pm, vdir, a.turn_thr),
                "matched_D_scan": {f"{d:g}": magnitude(np.where(valid, heading_change_ahead(g, d), np.nan), pm,
                                                       a.mag_thr).get("slope_robust")
                                   for d in (0.5 * D, 0.75 * D, D, 1.5 * D, 2 * D)}}
        if name == "usable":
            D = float(best) if best else a.d_prereg
            pd.DataFrame({"t_s": g.t, "gps_speed_mps": g.speed.round(2), "gps_valid": valid.astype(int),
                          "gps_heading_change_deg": np.round(heading_change_ahead(g, D), 2), "vision_psi_deg": psi,
                          "vision_direction": vdir}).to_csv(out / f"per_second_D{D:g}m.csv", index=False, encoding="utf-8-sig")
            _plot(g, valid, psi, D, a.d_prereg, out)
    with open(out / "gps_heading_eval.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if "scan" not in k}, ensure_ascii=False, indent=1))
    return 0


def _plot(g, valid, psi, D, d_pre, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [2, 1]})
    for dd, col, lab in ((d_pre, "tab:gray", f"GPS 前方 {d_pre:g} m 航向变化（预设）"), (D, "tab:blue", f"GPS 前方 {D:g} m 航向变化")):
        ax[0].plot(g.t, np.where(valid, heading_change_ahead(g, dd), np.nan), color=col, lw=1, label=lab)
    ax[0].plot(g.t, psi, color="tab:orange", lw=1.2, label="视觉道路方向角 ψ（每秒中位数）")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("角度（°，左转为正）")
    ax[0].legend(loc="upper right")
    ax[0].set_title("视觉道路方向角 与 GPS（OSD OCR）航向变化：弱参考对比")
    ax[1].plot(g.t, g.speed * 3.6, color="tab:green", lw=1)
    ax[1].set_ylabel("GPS 车速 km/h")
    ax[1].set_xlabel("视频时间 t（s）")
    fig.tight_layout()
    fig.savefig(out / "gps_vs_vision.png", dpi=110)
    m = np.isfinite(psi) & valid.values & np.isfinite(heading_change_ahead(g, D))
    fig2, a2 = plt.subplots(figsize=(5.5, 5))
    a2.scatter(heading_change_ahead(g, D)[m], psi[m], s=6, alpha=0.5)
    a2.axhline(0, color="k", lw=0.5)
    a2.axvline(0, color="k", lw=0.5)
    a2.set_xlabel(f"GPS 前方 {D:g} m 航向变化（°）")
    a2.set_ylabel("视觉道路方向角 ψ（°）")
    fig2.tight_layout()
    fig2.savefig(out / "gps_vs_vision_scatter.png", dpi=110)


if __name__ == "__main__":
    sys.exit(main())
