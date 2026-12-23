"""从视频抽帧估计道路消失点，用于未标定时的相机俯仰角和偏航角。

- 消失线所在行：平直路面上路宽随图像行线性变化，路宽为零的行即消失线。对每帧左右边界都可见的
  行拟合 W(v) = a·v + b，取零点；多帧取中位数。
- 消失点所在列：在直道帧上，对左右边界分别拟合直线，求交点的列；多帧取中位数。
前提：路面大致平坦、车辆大致沿道路方向行驶。结果缓存到 calib/auto/<视频名>.<指纹>.json。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import resolve_path

log = logging.getLogger(__name__)


def cache_path(cfg: dict, video_path: str | Path) -> Path:
    # Do not reuse legacy stem-only files: an unrelated clip called 0001.mp4
    # (or the same path replaced) could otherwise inherit a success OR failure.
    video = Path(video_path).resolve()
    stat = video.stat()
    device = cfg.get("device", "auto")
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = [2, os.path.normcase(str(video)), stat.st_size, stat.st_mtime_ns, device,
           cfg["camera"]["auto_horizon_samples"], cfg["camera"]["horizon_ratio"],
           cfg["segmentation"], cfg["road"]]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]
    return resolve_path(cfg["camera"]["auto_horizon_dir"]) / f"{video.stem}.{digest}.json"


def _sample_indices(n: int, budget: int) -> np.ndarray:
    if n <= 0 or budget <= 0:
        return np.empty(0, dtype=int)
    lo, hi = .02 * n, .98 * n
    if budget >= int(hi) - int(lo) + 1:
        return np.arange(int(lo), int(hi) + 1)
    return np.unique(np.linspace(lo, hi, budget).astype(int))


def _vp_u_from_scan(scan, W: int, H: int):
    """直道帧：左右边界直线交点的列；同时返回交点行用于交叉检查。"""
    sel = scan.left_ok & scan.right_ok & (scan.weight >= 1.0)
    if sel.sum() < 6:
        return None
    v, ul, ur = scan.rows_v[sel], scan.left_u[sel], scan.right_u[sel]
    pl, pr = np.polyfit(v, ul, 1), np.polyfit(v, ur, 1)
    rms = max(np.sqrt(np.mean((ul - np.polyval(pl, v)) ** 2)), np.sqrt(np.mean((ur - np.polyval(pr, v)) ** 2)))
    if rms > 0.012 * W:
        return None
    q = np.polyfit(v, 0.5 * (ul + ur), 2)
    if abs(q[0]) * np.ptp(v) ** 2 > 0.02 * W:                 # 中线明显弯曲：不是直道
        return None
    if pl[0] >= -0.05 or pr[0] <= 0.05:                        # 左边界向下应向左延伸，右边界向右
        return None
    v_vp = (pr[1] - pl[1]) / (pl[0] - pr[0])
    u_vp = pl[0] * v_vp + pl[1]
    if not (0.2 * H < v_vp < 0.8 * H and 0.1 * W < u_vp < 0.9 * W):
        return None
    return float(u_vp), float(v_vp)


def estimate_vanishing_point(cfg: dict, video_path: str | Path, segmenter, extractor, progress=None) -> dict | None:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    v_guess = float(cfg["camera"]["horizon_ratio"]) * H - 0.08 * H       # 先放宽扫描上界
    k = int(cfg["camera"]["auto_horizon_samples"])
    indices = _sample_indices(n, k)
    decoded = 0
    zeros, vps = [], []
    ok = False
    try:
        for j, i in enumerate(indices):
            if j == 0 or i != indices[j - 1] + 1 or not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, img = cap.read()
            if progress:
                progress(j + 1, len(indices))
            if not ok:
                continue
            decoded += 1
            extractor.reset()
            scan = extractor.extract(segmenter.predict(img), v_guess)
            if not scan.ok:
                continue
            vp = _vp_u_from_scan(scan, W, H)                       # 只用直道帧：弯道会让路宽零点偏高
            if vp is None:
                continue
            vps.append(vp)
            if scan.width_zero_v is not None and scan.width_fit_n >= 8 and scan.width_fit_rel_rms < 0.06:
                if 0.2 * H < scan.width_zero_v < 0.8 * H:
                    zeros.append(scan.width_zero_v)
    finally:
        cap.release()
    base = {"video": Path(video_path).name, "n_width_frames": len(zeros), "n_straight_frames": len(vps),
            "n_sampled": decoded, "n_requested": k, "n_unique_selected": len(indices), "image_size": [W, H], "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if len(zeros) < 10:
        log.warning("可用于估计消失线的帧过少（%d），不使用自动估计", len(zeros))
        return {**base, "failed": True, "reason": "直道帧过少，使用配置中的地平线和消失点列"}
    z = np.asarray(zeros)
    v_med = float(np.median(z))
    mad_v = float(1.4826 * np.median(np.abs(z - v_med)))
    if len(vps) >= 5:
        a = np.asarray(vps)
        u_med, mad_u = float(np.median(a[:, 0])), float(1.4826 * np.median(np.abs(a[:, 0] - np.median(a[:, 0]))))
        v_cross = float(np.median(a[:, 1]))
    else:
        u_med, mad_u, v_cross = W / 2, float("nan"), float("nan")
        log.warning("直道帧过少（%d），消失点列取图像中心", len(vps))
    return {**base, "vp_u": u_med, "vp_v": v_med, "vp_u_ratio": u_med / W, "horizon_ratio": v_med / H,
            "mad_u_px": mad_u, "mad_v_px": mad_v, "vp_v_from_line_intersection": v_cross,
            "method": "消失线：直道帧路宽线性模型零点的中位数；消失点列：直道帧左右边界直线交点的中位数"}


def load_or_estimate(cfg: dict, video_path: str | Path, segmenter, extractor, progress=None) -> dict | None:
    """返回可用的消失点估计；估计失败（直道帧过少）时返回 None。成功和失败都缓存，避免每次打开都重算。"""
    if not Path(video_path).is_file():
        # 实时画面（摄像头 / 视频流）没有可抽帧的录像：用配置和相机档案的地平线，由 dynamic_horizon 在线修正。
        return None
    p = cache_path(cfg, video_path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return None if data.get("failed") else data
    if not cfg["camera"].get("auto_horizon", True):
        return None
    log.info("正在从视频估计道路消失点：%s", Path(video_path).name)
    if segmenter is None or extractor is None:
        raise RuntimeError("缺少匹配的地平线缓存；请先用 tools/estimate_horizon.py 和相同配置生成缓存")
    res = estimate_vanishing_point(cfg, video_path, segmenter, extractor, progress)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    if res.get("failed"):
        return None
    log.info("消失点 (%.0f, %.0f) px，地平线比例 %.3f；路宽零点帧 %d，直道帧 %d", res["vp_u"], res["vp_v"],
             res["horizon_ratio"], res["n_width_frames"], res["n_straight_frames"])
    return res
