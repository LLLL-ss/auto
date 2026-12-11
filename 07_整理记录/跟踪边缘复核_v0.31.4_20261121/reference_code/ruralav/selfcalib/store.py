"""自标定结果的读写与合并：每段视频一个文件，同一车辆（相机档案）的多段视频按逆方差加权合并。"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from ..config import ConfigError, resolve_path

log = logging.getLogger(__name__)
NOTE = "自标定（光流 + OSD GPS 航向，未经实测验证）"


def profile_path(cfg: dict, profile: str) -> Path:
    return resolve_path(cfg["selfcalib"]["dir"]) / f"{profile}.json"


def video_path_for(cfg: dict, video: str | Path) -> Path:
    return resolve_path(cfg["selfcalib"]["dir"]) / "videos" / f"{Path(video).stem}.json"


def load_selfcal(cfg: dict, profile: str, w: int, h: int) -> dict | None:
    """camera.selfcal_file 指定文件（不存在则报错）；否则按档案名查找（不存在则返回 None）。"""
    c = cfg["camera"]
    if not c.get("use_selfcal", True):
        return None
    explicit = c.get("selfcal_file")
    p = resolve_path(explicit) if explicit else profile_path(cfg, profile)
    if not p.exists():
        if explicit:
            raise ConfigError(f"自标定文件不存在：{p}")
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    if [int(x) for x in d.get("image_size", [w, h])] != [w, h]:
        log.warning("自标定文件 %s 的分辨率 %s 与视频 %dx%d 不一致，已忽略", p.name, d.get("image_size"), w, h)
        return None
    d["_path"] = str(p)
    return d


def _wmean(vals, cis):
    """逆方差加权均值；σ 由 95% 区间宽度 / 3.92 得到。超出统计一致性时按 Birge 比放大不确定度。"""
    x = np.asarray(vals, float)
    s = np.array([(hi - lo) / 3.92 for lo, hi in cis], float)
    ok = np.isfinite(x) & np.isfinite(s) & (s > 0)
    x, s = x[ok], s[ok]
    if len(x) == 0:
        return float("nan"), float("nan"), None
    wt = 1 / s ** 2
    m = float(np.sum(wt * x) / np.sum(wt))
    se = float(1 / math.sqrt(np.sum(wt)))
    if len(x) == 1:
        return m, se, None
    c2 = float(np.sum(wt * (x - m) ** 2))
    p = float(chi2.sf(c2, len(x) - 1))
    return m, se * max(1.0, math.sqrt(c2 / (len(x) - 1))), round(p, 4)


def combine(profile: str, results: list[dict]) -> dict:
    """合并同一相机档案的各段视频结果（只用 accepted 的项）。"""
    fa = [r for r in results if r.get("accepted_focal")]
    ea = [r for r in results if r.get("accepted_foe")]
    f, f_se, f_p = _wmean([r["f_px"] for r in fa], [r["f_ci95"] for r in fa])
    u, u_se, u_p = _wmean([r["foe_u"] for r in ea], [r["foe_u_ci95"] for r in ea])
    v, v_se, v_p = _wmean([r["foe_v"] for r in ea], [r["foe_v_ci95"] for r in ea])
    ha = [r for r in fa if r.get("cam_height_m") and np.isfinite(r["cam_height_m"])]
    hm, h_se, h_p = _wmean([r["cam_height_m"] for r in ha], [r["cam_height_ci95"] for r in ha])
    W, H = results[0]["image_size"]
    out = {"profile": profile, "method": "optical_flow_yaw_vs_osd_gps_heading", "note": NOTE, "verified": False,
           "image_size": [W, H], "accepted_focal": bool(fa), "accepted_foe": bool(ea),
           "sources": [{k: r.get(k) for k in ("video", "f_px", "f_ci95", "foe_u", "foe_v", "cam_height_m", "lag_s",
                                               "accepted_focal", "accepted_foe")} for r in results]}
    if ha:
        out.update(cam_height_m=round(hm, 3), cam_height_ci95=[round(hm - 1.96 * h_se, 3), round(hm + 1.96 * h_se, 3)],
                   cam_height_note="可用于预瞄距离 GPS 检验和标注为估计值的障碍物距离显示，未经实测验证", cam_height_consistency_p=h_p)
    if fa:
        out.update(f_px=round(f, 2), f_ci95=[round(f - 1.96 * f_se, 1), round(f + 1.96 * f_se, 1)],
                   hfov_deg=round(math.degrees(2 * math.atan(W / 2 / f)), 2), f_consistency_p=f_p)
    if ea:
        out.update(foe_u=round(u, 1), foe_v=round(v, 1),
                   foe_u_ci95=[round(u - 1.96 * u_se, 1), round(u + 1.96 * u_se, 1)],
                   foe_v_ci95=[round(v - 1.96 * v_se, 1), round(v + 1.96 * v_se, 1)],
                   foe_u_consistency_p=u_p, foe_v_consistency_p=v_p)
    return out


def write_json(d: dict, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2, default=_np_default)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))
