"""根据配置、标定文件、自标定结果和自动估计的消失点构造相机模型；读取车辆参数。

焦距优先级：标定文件内参 > camera.focal_px > 自标定（accepted_focal）> 名义视场角。
消失点优先级：标定文件外参 > 自标定 FOE（accepted_foe，camera.use_selfcal_foe）> 视频自动估计的道路消失点
> 配置中的名义地平线比例。
偏航角符号：相机光轴相对车头向左为正，此时车头方向（消失点）在图像中位于主点右侧，
tan(yaw) = (vp_u − cx)·cos(pitch) / fx。
"""
from __future__ import annotations

import logging
import math

import numpy as np
import yaml

from ..config import resolve_path
from .camera import CameraModel

log = logging.getLogger(__name__)
VEHICLE_REQUIRED = ("wheelbase_m", "rear_axle_to_camera_m")


def load_calibration(cfg: dict) -> dict | None:
    f = (cfg.get("calibration") or {}).get("file")
    if not f:
        return None
    p = resolve_path(f)
    if not p.exists():
        raise FileNotFoundError(f"标定文件不存在：{p}")
    with open(p, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data["_path"] = str(p)
    return data


def vehicle_params(calib: dict | None) -> dict | None:
    if not calib:
        return None
    veh = dict(calib.get("vehicle") or {})
    veh["missing"] = [k for k in VEHICLE_REQUIRED if veh.get(k) in (None, "")]
    return veh


def nominal_intrinsics(w: int, h: int, hfov_deg: float) -> tuple[float, float, float, float]:
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    return f, f, w / 2, h / 2


def pick_focal(cfg: dict, w: int, selfcal: dict | None) -> tuple[float, str]:
    """未标定时使用的等效焦距（px）及来源说明。"""
    c = cfg["camera"]
    if c.get("focal_px"):
        f = float(c["focal_px"])
        return f, f"焦距 {f:.0f} px（配置 camera.focal_px）"
    if selfcal and selfcal.get("accepted_focal") and selfcal.get("f_px"):
        f = float(selfcal["f_px"])
        lo, hi = selfcal.get("f_ci95", [float("nan")] * 2)
        return f, f"焦距 {f:.0f} px（{selfcal.get('note', '自标定')}，95% 区间 {lo:.0f}–{hi:.0f}）"
    f = nominal_intrinsics(w, 1, float(c["hfov_deg"]))[0]
    return f, f"名义视场角 {c['hfov_deg']}°（焦距 {f:.0f} px）"


def pick_vanishing_point(cfg: dict, w: int, h: int, vp: dict | None, selfcal: dict | None) -> tuple[float, float, str]:
    """行驶方向消失点 (u, v) 及来源说明。"""
    c = cfg["camera"]
    if c.get("use_selfcal_foe", True) and selfcal and selfcal.get("accepted_foe") and selfcal.get("foe_u") is not None:
        return float(selfcal["foe_u"]), float(selfcal["foe_v"]), "消失点取自标定 FOE"
    ok_v = bool(vp) and vp.get("n_width_frames", 0) >= 15 and float(vp.get("mad_v_px", 1e9)) <= 0.06 * h
    mad_u = float(vp.get("mad_u_px", float("nan"))) if vp else float("nan")
    ok_u = bool(vp) and vp.get("n_straight_frames", 0) >= 8 and math.isfinite(mad_u) and mad_u <= 0.08 * w
    vp_u = vp["vp_u"] if ok_u else float(c.get("vp_u_ratio", 0.5)) * w
    vp_v = vp["vp_v"] if ok_v else float(c["horizon_ratio"]) * h
    return vp_u, vp_v, f"地平线{'自动估计' if ok_v else '配置值'}、消失点列{'自动估计' if ok_u else '配置值'}"


def angles_from_vp(vp_u: float, vp_v: float, fx: float, fy: float, cx: float, cy: float) -> tuple[float, float]:
    pitch = math.atan((cy - vp_v) / fy)
    yaw = math.atan((vp_u - cx) * math.cos(pitch) / fx)
    return pitch, yaw


def build_camera(cfg: dict, w: int, h: int, calib: dict | None, vp: dict | None,
                 selfcal: dict | None = None) -> CameraModel:
    vp_u, vp_v, src = pick_vanishing_point(cfg, w, h, vp, selfcal)
    if calib is None:
        f, fsrc = pick_focal(cfg, w, selfcal)
        cx, cy = w / 2, h / 2
        pitch, yaw = angles_from_vp(vp_u, vp_v, f, f, cx, cy)
        return CameraModel(w, h, f, f, cx, cy, pitch, yaw, 1.0, False, note=f"未标定：{fsrc}；{src}")
    size = calib.get("image_size")
    # Some codecs require even dimensions. Only an explicit right/bottom
    # replica pad preserves the original pixel coordinates without rescaling K.
    accepted = {tuple(size)} if size else set()
    if size and calib.get("allow_even_right_bottom_padding") is True:
        accepted.add(tuple(v + v % 2 for v in size))
    if size and (w, h) not in accepted:
        raise ValueError(f"标定分辨率 {size} 与视频分辨率 {w}x{h} 不一致，请重新标定或换用对应视频")
    intr = calib.get("intrinsics") or {}
    if any(intr.get(k) is not None for k in ("fx", "fy", "cx", "cy")):
        try:
            fx, fy, cx, cy = (float(intr[k]) for k in ("fx", "fy", "cx", "cy"))
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError("内参须同时提供有限的 fx、fy、cx、cy") from exc
        if not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or min(fx, fy) <= 0:
            raise ValueError("内参须为有限数值，焦距须大于零")
    else:
        fx = fy = pick_focal(cfg, w, selfcal)[0]
        cx, cy = w / 2, h / 2
    dist = np.asarray(intr["dist"], float) if intr.get("dist") else None
    ext = calib.get("extrinsics") or {}
    cam_h = ext.get("camera_height_m")
    p_vp, y_vp = angles_from_vp(vp_u, vp_v, fx, fy, cx, cy)
    pitch = math.radians(ext["pitch_deg"]) if ext.get("pitch_deg") is not None else p_vp
    yaw = math.radians(ext["yaw_deg"]) if ext.get("yaw_deg") is not None else y_vp
    H = None
    if calib.get("ground_homography"):
        Hb = np.asarray(calib["ground_homography"], float).reshape(3, 3)
        cam_to_front = float((calib.get("vehicle") or {}).get("camera_to_front_m") or 0.0)
        T = np.array([[1, 0, cam_to_front], [0, 1, 0], [0, 0, 1.0]])   # 车头坐标 → 相机投影点坐标
        H = T @ Hb
        if (H[2] @ np.array([w / 2, h - 1, 1.0])) < 0:                 # 单应矩阵整体符号任意：使画面底部的 w > 0
            H = -H
    ok = cam_h is not None and (intr.get("fx") or H is not None)
    verified = bool(calib.get("verified", False))
    note = f"标定文件 {calib.get('_path', '')}" + ("" if verified else "（示例/未经实测验证）")
    if not ok:
        log.warning("标定文件缺少相机高度或内参/单应矩阵，按未标定处理")
        return CameraModel(w, h, fx, fy, cx, cy, pitch, yaw, 1.0, False, dist, None, note + "，参数不全按未标定处理")
    return CameraModel(w, h, fx, fy, cx, cy, pitch, yaw, float(cam_h), True, dist, H, note)
