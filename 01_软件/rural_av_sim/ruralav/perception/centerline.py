"""道路中线：地面坐标下的多项式拟合（默认三次）、鲁棒加权、卡尔曼平滑和置信度。

中线模型 y = Σ c_k·x^k（x 向前、y 向左，升幂）。内部统一用 h 单位（相机高度的倍数），
输出时按相机模型换算（未标定仍为 h，标定后为米）。
拟合用 Huber 迭代重加权：残差在图像中度量（中线列偏差 / 噪声模型），个别错误行（路口、遮挡、
阴影误分）自动降权；三次项加弱先验（岭回归），可见距离短时不会乱摆。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..geometry.camera import CameraModel
from ..geometry.poly import polyval, unit_scale
from ..types import RoadGeometry, combine_confidence
from .road_extract import RowScan
from .quality import MAX_UNOBSERVED_FRACTION, UNOBSERVED_CONFIDENCE_CAP, unobserved_fraction

CONF_TEXT = {"coverage": "有效行覆盖", "bilateral": "双侧边界", "fit": "拟合残差", "inlier": "离群行过多",
             "seg": "分割概率", "range": "可见距离", "temporal": "时间一致性"}


def _weighted_fit(powers, y, w, ridge_c3=0.):
    """Retain the weighted system so only the selected curve needs a covariance."""
    A = powers * w[:, None]
    b = y * w
    if A.shape[1] >= 4 and ridge_c3 > 0:
        row = np.zeros(A.shape[1])
        row[3] = ridge_c3
        A, b = np.vstack([A, row]), np.append(b, 0.0)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    return coef, A, b


def _fit_covariance(coef, A, b, count):
    r = b - A @ coef
    s2 = float(r @ r) / max(count - len(coef), 1)
    return np.linalg.pinv(A.T @ A) * s2


def weighted_polyfit(x: np.ndarray, y: np.ndarray, w: np.ndarray, deg: int,
                     ridge_c3: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """加权最小二乘多项式拟合，返回升幂系数和按残差缩放的协方差；ridge_c3 > 0 时对三次项加零均值先验。"""
    coef, A, b = _weighted_fit(np.vander(x, deg + 1, increasing=True), y, w, ridge_c3)
    return coef, _fit_covariance(coef, A, b, len(x))


def _fit_coefficients(x, y, w, degree):
    """Width, affine and warp fits do not need the Kalman covariance."""
    return _weighted_fit(np.vander(x, degree + 1, increasing=True), y, w)[0]


def observation_matrix(anchors, deg: int) -> np.ndarray:
    """系数 → 物理量 [y(x_near), y(x_p), y'(x_p), y'(x_far)] 的线性映射（二次模型取前 3 行）。"""
    xn, xp, xf = (float(a) for a in anchors)
    n = deg + 1

    def val(x):
        return [x ** k for k in range(n)]

    def der(x):
        return [k * x ** (k - 1) if k else 0.0 for k in range(n)]

    return np.array([val(xn), val(xp), der(xp), der(xf)][:n], float)


class CenterlineTracker:
    def __init__(self, cfg: dict, cam: CameraModel):
        r, sm = cfg["road"], cfg["road"]["smoothing"]
        self.cam = cam
        self.deg = int(r["fit"].get("degree", 3))
        if self.deg not in (2, 3):
            raise ValueError("road.fit.degree 只能是 2 或 3")
        n = self.deg + 1
        self.q_sig = np.asarray(sm["q_sigma"], float)[:n]
        self.r_sig = np.asarray(sm["r_floor_sigma"], float)[:n]
        f = r["fit"]
        self.min_span = float(f.get("min_span_h", 2.0))
        self._set_anchors(*(float(a) for a in sm["anchors_h"][::2]))     # 初始锚点；之后按每帧可见范围更新
        self.c3_sigma = float(f.get("c3_prior_sigma", 2e-3))
        self.px_noise, self.rel_noise = float(f["px_noise"]), float(f["rel_noise"])
        self.huber_k, self.inlier_z = float(f["huber_k"]), float(f["inlier_z"])
        self.fit_z_scale = float(r["confidence"].get("fit_z_scale", 2.0))
        self.gate = float(sm["gate_chi2"])
        self.reject_inflate = float(sm.get("reject_inflate", 4.0))
        self.reset_after = int(sm["reset_after"])
        self.hold_s = float(sm["hold_s"])
        self.realign_rel = float(sm.get("realign_rel_error", 0.25))
        self.x_min, self.x_max = float(r["fit"]["x_min_h"]), float(r["fit"]["x_max_h"])
        self.local_x_max = self.x_max
        # A self-calibrated long focal length must not discard nearly all
        # visible bilateral rows. Preserve the nominal image-space coverage;
        # a calibrated metric range remains the explicitly configured range.
        if not cam.calibrated and f.get("scale_range_with_focal", True):
            nominal_f = .5 * cam.width / math.tan(math.radians(float(cfg["camera"]["hfov_deg"])) / 2.)
            self.x_max *= max(1., cam.fy / nominal_f)
        self.min_pts, self.n_rows = int(r["fit"]["min_points"]), int(r["scan_rows"])
        self.c_low, self.c_fail = float(r["confidence"]["low"]), float(r["confidence"]["fail"])
        self.preview = float(cfg["steering"]["preview_distance_h"])
        self.prob_threshold = float(cfg["segmentation"]["prob_threshold"])
        rp = cfg["reference_path"]
        self.ref_shift = float(rp["offset_ratio"]) if rp["mode"] == "keep_right" else 0.0
        self.width: float | None = None
        self.reset()

    def _set_anchors(self, x_near: float, x_far: float) -> None:
        """卡尔曼噪声在物理量空间给出：[横向@近端, 横向@中点, 方向@中点, 方向@远端]，锚点取本帧可见范围，
        这样门限只比较两帧都“看得见”的部分，而不是比较两次外推。"""
        x_far = max(x_far, x_near + self.min_span)
        M = observation_matrix([x_near, 0.5 * (x_near + x_far), x_far], self.deg)
        Minv = np.linalg.inv(M)
        self.Q = Minv @ np.diag(self.q_sig ** 2) @ Minv.T
        self.Rfloor = Minv @ np.diag(self.r_sig ** 2) @ Minv.T

    def reset(self) -> None:
        self.c = self.P = None
        self.width = None
        self.rejects = 0
        self.last_t: float | None = None
        self.last_conf = 0.0
        self.prev_raw = None
        self.process_t = None
        self.ref_factor = None
        self.x_near = self.x_far = math.nan
        self.fit_degree = self.deg

    # ------------------------------------------------------------------ 主流程
    def warp_prior(self, transform):
        """Move the previous road into this camera frame before filtering.

        This is a prediction, not a new observation, and never refreshes the
        last accepted timestamp or confidence.
        """
        if self.c is None or transform is None:
            return False
        xs = np.linspace(self.x_near,self.x_far,48)
        hs = self.cam.height_m

        def warp(coef):
            u,v = self.cam.ground_to_image(xs*hs,polyval(coef,xs)*hs)
            pts = cv2.perspectiveTransform(np.c_[u,v][:,None,:],transform)[:,0]
            gx,gy = self.cam.image_to_ground(pts[:,0],pts[:,1])
            gx,gy = gx/hs,gy/hs
            valid = np.isfinite(gx)&np.isfinite(gy)&(gx>=self.x_min)&(gx<=self.x_max)
            if valid.sum()<8 or np.ptp(gx[valid])<self.min_span:
                return None
            x,y = gx[valid],gy[valid]
            c = _fit_coefficients(x, y, 1. / np.maximum(x, 1.), self.deg)
            pu,pv = self.cam.ground_to_image(x*hs,polyval(c,x)*hs)
            if np.median(np.linalg.norm(np.c_[pu,pv]-pts[valid],axis=1))>3.:
                return None
            return c,float(x.min()),float(x.max())

        moved = warp(self.c)
        if moved is None:
            return False
        self.c,self.x_near,self.x_far = moved
        if self.prev_raw is not None:
            raw = warp(self.prev_raw)
            self.prev_raw = None if raw is None else raw[0]
        self.P += .5*self.Q
        return True

    def update(self, scan: RowScan, t: float) -> RoadGeometry:
        if self.last_t is not None and not (0 <= t - self.last_t <= 2.0):
            self.reset()
        dt = 1/16 if self.process_t is None else max(0., t-self.process_t)
        self.process_t = t
        self.process_scale = float(np.clip(dt*16., 0., 8.))
        if not scan.ok:
            return self._hold(t, scan.reason, scan)
        hs = self.cam.height_m
        # A full-frame pavement interval has no observed road midpoint.
        # Its synthetic centre is only a visibility/width constraint: fitting
        # it together with real distant verges creates a hook on straight roads.
        observed = (scan.weight > 0) & (scan.left_ok | scan.right_ok)
        used = np.flatnonzero(observed)
        gx, gy = self.cam.image_to_ground(scan.mid_u[used], scan.rows_v[used])
        gx, gy = gx / hs, gy / hs
        sel = np.isfinite(gx) & (gx >= self.x_min) & (gx <= self.x_max)
        if sel.sum() < self.min_pts:
            return self._hold(t, "可用中线点不足（近处路面不完整或视距过短）", scan)
        x, y = gx[sel], gy[sel]
        ridx = used[sel]                                       # 参与拟合的扫描行索引
        bilateral = scan.left_ok[ridx] & scan.right_ok[ridx]
        if bilateral.sum() >= self.min_pts and np.ptp(x[bilateral]) >= self.min_span:
            # An inferred opposite verge may carry a stale width through a
            # roadside vehicle. Prefer actual paired midpoints when there
            # are enough of them to establish the current road.
            x, y, ridx = x[bilateral], y[bilateral], ridx[bilateral]
        coef, cov, z, rel = self._robust_fit(x, y, scan, ridx, hs)
        if self.fit_degree > 1 and self.x_max > self.local_x_max:
            # A distant junction may belong to another road orientation.
            # Only an observed affine road may use the expanded focal range;
            # nonlinear geometry retains the configured local fit window.
            local = x <= self.local_x_max
            if local.sum() < self.min_pts:
                return self._hold(t, "局部边界不足以支持弯曲路径，未连接远处路口", scan)
            if not local.all():
                x, y, ridx = x[local], y[local], ridx[local]
                coef, cov, z, rel = self._robust_fit(x, y, scan, ridx, hs)
        ok_in = np.abs(z) <= self.inlier_z
        xin = x[ok_in] if ok_in.sum() >= 2 else x
        if xin.max() - xin.min() < self.min_span:
            return self._hold(t, "可见路段过短（弯道出画或遮挡）", scan)
        rms_z = float(np.sqrt(np.mean(z[ok_in] ** 2))) if ok_in.any() else 10.0
        rel_rms = float(np.sqrt(np.mean(rel[ok_in] ** 2))) if ok_in.any() else 1.0
        self._update_width(scan, hs)
        parts = {
            "coverage": min(1.0, scan.n_rows / (0.6 * self.n_rows)),
            "bilateral": min(1.0, 0.3 + scan.both_frac),
            "fit": math.exp(-((rms_z / self.fit_z_scale) ** 2)),
            "inlier": float(np.clip((ok_in.mean() - 0.4) / 0.5, 0.0, 1.0)),
            "seg": float(np.clip((scan.seg_prob - 0.5) / 0.4, 0.0, 1.0)),
            "range": min(1.0, float(xin.max()) / self.preview),
        }
        spatial = combine_confidence(parts)
        if spatial < self.c_fail:
            worst = min(parts, key=parts.get)
            return self._hold(t, f"置信度过低（{CONF_TEXT[worst]}）", scan)
        self._set_anchors(float(xin.min()), float(xin.max()))
        accepted, temporal, note = self._kf_update(coef, cov + self.Rfloor, float(xin.min()), float(xin.max()))
        if accepted and self.fit_degree == 1:
            # Do not retain a previous bend's higher-order coefficients when
            # the current observations support a straight model.
            line = _fit_coefficients(x, polyval(self.c, x), scan.weight[ridx] / np.maximum(x, .5), 1)
            self.c = np.pad(line, (0, self.deg - 1))
        # 急弯时旧曲线即使通过系数门限，也可能已经落到本帧路面外。
        # 仅在本帧拟合有充分观测支持时重新对齐，不能用低质测量强行覆盖历史。
        uf, _ = self.cam.ground_to_image(x[ok_in] * hs, polyval(self.c, x[ok_in]) * hs)
        widths = np.maximum(scan.right_u[ridx[ok_in]] - scan.left_u[ridx[ok_in]], 1.0)
        err = np.abs(uf - scan.mid_u[ridx[ok_in]]) / widths
        raw_consistent = False
        if self.prev_raw is not None and ok_in.any():
            prev_u, _ = self.cam.ground_to_image(x[ok_in] * hs, polyval(self.prev_raw, x[ok_in]) * hs)
            raw_consistent = np.median(np.abs(prev_u - scan.mid_u[ridx[ok_in]]) / widths) < 0.12
        self.prev_raw = coef.copy()
        if (spatial >= 0.65 and ok_in.mean() >= 0.8 and np.median(np.abs(rel[ok_in])) < 0.12
                and raw_consistent and np.percentile(err, 80) > self.realign_rel):
            self.c, self.P, self.rejects = coef.copy(), cov + self.Rfloor, 0
            accepted, temporal, note = True, 0.5, "道路走向变化，已按本帧观测重新对齐"
        if accepted and self.fit_degree == 1 and bilateral.sum() >= self.min_pts:
            uf, _ = self.cam.ground_to_image(x * hs, polyval(self.c, x) * hs)
            discrepancy = np.abs(uf - scan.mid_u[ridx]) / np.maximum(scan.right_u[ridx]-scan.left_u[ridx], 1.)
            if np.median(discrepancy) > .05:
                self.c, self.P = coef.copy(), cov + self.Rfloor
        if not accepted:
            degrees = np.flatnonzero(np.abs(self.c) > 1e-12)
            self.fit_degree = max(1, int(degrees[-1])) if len(degrees) else 1
        parts["temporal"] = temporal
        parts["fit_rel_rms"] = rel_rms
        parts["inlier_frac"] = float(ok_in.mean())
        parts["inferred_fraction"] = float(np.mean(scan.weight[ridx] < .4))
        conf = combine_confidence(parts)
        if accepted:
            self.last_t, self.last_conf = t, conf
            self.x_near, self.x_far = float(xin.min()), float(xin.max())
            parts["observed_x_near_h"] = self.x_near
            if self.fit_degree == 1:
                # Only the supported affine model may continue into the
                # clipped near field. These rows never become measurements.
                near_rows = ((scan.weight > 0) & ~(scan.left_ok | scan.right_ok)
                             & np.isfinite(scan.mid_u))
                # Calibrated lenses use cv2.undistortPoints, which rejects
                # an empty input when both road edges are fully visible.
                if scan.prob_map is not None and near_rows.any():
                    near_x, _ = self.cam.image_to_ground(scan.mid_u[near_rows], scan.rows_v[near_rows])
                    near_x = near_x / hs
                    near_x = near_x[np.isfinite(near_x) & (near_x >= self.x_min)]
                    if len(near_x):
                        self.x_near = min(self.x_near, float(near_x.min()))
                if parts["observed_x_near_h"] - self.x_near > .1:
                    parts["affine_near_extension"] = 1.
        status = "ok" if conf >= self.c_low and accepted else "low"
        reason = note or ("" if status == "ok" else "置信度偏低")
        inferred = unobserved_fraction(scan)
        parts["inferred_fraction"] = max(parts["inferred_fraction"], float(inferred))
        parts["fit_degree"] = self.fit_degree
        if inferred > MAX_UNOBSERVED_FRACTION:
            status, conf = "low", min(conf, UNOBSERVED_CONFIDENCE_CAP)
            reason = "近处双侧边界出画，按可见路面约束路径"
        elif parts.get("affine_near_extension"):
            status, conf = "low", min(conf, .6)
            reason = (reason + "；" if reason else "") + "直线由当前边界拟合，近车段按可见路面延伸"
        g = self._geometry(status, reason, conf, parts, scan, coef)
        return self._limit_to_observed(g, scan, coef)

    def _limit_to_observed(self, g, scan, coef_raw):
        """只输出有本帧像素证据的连续可见段，不把拟合/平滑产生的弯钩画到路外。"""
        if scan.prob_map is None or g.center_px is None:
            return g
        h, w = scan.prob_map.shape
        pts = g.center_px * [w / self.cam.width, h / self.cam.height]
        finite = np.isfinite(pts).all(1)
        uv = np.where(finite[:, None], pts, -1).round().astype(int)
        inside = finite & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        supported = np.zeros(len(pts), bool)
        supported[inside] = scan.prob_map[uv[inside, 1], uv[inside, 0]] >= self.prob_threshold
        if supported.mean() >= 0.9:
            return g
        # 允许单个采样点的小空洞；不能跨过长遮挡或分割中断。
        closed = supported.copy()
        closed[1:-1] |= supported[:-2] & supported[2:]
        edges = np.diff(np.r_[False, closed, False].astype(np.int8))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if len(starts):
            k = int(np.argmax(ends - starts))
            xs = g.center_ground[:, 0] / self.cam.height_m
            a, b = starts[k], ends[k] - 1
            if b - a >= 5 and xs[b] - xs[a] >= self.min_span:
                self.x_near, self.x_far = float(xs[a]), float(xs[b])
                return self._geometry("hold" if g.status=="hold" else "low", "仅输出有当前路面支持的可见中线", min(g.confidence, 0.6),
                                      g.conf_parts, scan, coef_raw)
        self.reset()
        return RoadGeometry(status="fail", reason="当前可见路面不足以支持中线，未输出曲线", unit=self.cam.unit)

    def _robust_fit(self, x, y, scan: RowScan, ridx, hs: float):
        """Huber 迭代重加权。残差在图像中度量：拟合中线投回图像的列 − 实测中点列，
        噪声模型 σ_px = sqrt(像素噪声² + (比例噪声 × 当行路宽)²)：近处由路宽项主导，远处由像素量化主导。"""
        wpx = np.maximum(scan.right_u[ridx] - scan.left_u[ridx], 1.0)
        sig = np.sqrt(self.px_noise ** 2 + (self.rel_noise * wpx) ** 2)
        w0 = scan.weight[ridx] / (np.maximum(x, 0.5) * sig / sig.mean())   # 地面横向误差 ≈ 像素误差 × x / f
        u_meas = scan.mid_u[ridx]
        powers = np.vander(x, self.deg + 1, increasing=True)
        q, _, _ = _weighted_fit(powers[:, :3], y, w0)          # 二次初值，用于确定三次项先验的强度
        s = float(np.sqrt(np.mean(((y - polyval(q, x)) * w0) ** 2))) + 1e-6
        ridge = s / self.c3_sigma
        candidates = []
        for degree in range(1, self.deg + 1):
            w_rob = np.ones_like(x)
            for _ in range(4):
                coef, A, b = _weighted_fit(powers[:, :degree+1], y, w0 * w_rob, ridge)
                uf, _ = self.cam.ground_to_image(x * hs, polyval(coef, x) * hs)
                res = np.where(np.isfinite(uf), uf - u_meas, 10 * sig)
                z = res / sig
                a = np.abs(z)
                new_weights = np.where(a <= self.huber_k, 1.0, self.huber_k / np.maximum(a, 1e-9))
                # Identical weights would solve exactly the same system again.
                if np.array_equal(new_weights, w_rob):
                    break
                w_rob = new_weights
            # 在图像误差空间用 Huber 损失及 BIC 复杂度惩罚比较。
            # 只有当前观测足以支持时才增加三次项，避免短视距上拟合出 S 弯。
            loss = np.where(a <= self.huber_k, z * z, 2 * self.huber_k * a - self.huber_k ** 2)
            score = float(np.sum(scan.weight[ridx] * loss) + (degree + 1) * np.log(len(x)))
            candidates.append((score, degree, coef, A, b, z, res))
        _, self.fit_degree, coef, A, b, z, res = min(candidates, key=lambda candidate: candidate[0])
        cov = _fit_covariance(coef, A, b, len(x))
        if self.fit_degree < self.deg:
            padding = self.deg - self.fit_degree
            coef = np.pad(coef, (0, padding))
            cov = np.pad(cov, ((0, padding), (0, padding)))
            for k in range(self.fit_degree + 1, self.deg + 1):
                cov[k, k] = self.c3_sigma ** 2
        return coef, cov, z, res / wpx

    def _update_width(self, scan: RowScan, hs: float) -> None:
        both = scan.left_ok & scan.right_ok & (scan.weight > 0)
        if both.sum() < 2:
            return
        lx, ly = self.cam.image_to_ground(scan.left_u[both], scan.rows_v[both])
        _, ry = self.cam.image_to_ground(scan.right_u[both], scan.rows_v[both])
        wd = (ly - ry) / hs
        order = np.argsort(np.where(np.isfinite(lx), lx, np.inf))[:6]
        w_now = float(np.nanmedian(wd[order]))
        if np.isfinite(w_now) and w_now > 0:
            self.width = w_now if self.width is None else 0.8 * self.width + 0.2 * w_now

    def _kf_update(self, z: np.ndarray, R: np.ndarray, x_near: float, x_far: float) -> tuple[bool, float, str]:
        """门限只检查两帧都看得见的部分：近端横向位置、重叠段远端的横向位置和方向（3 个量）。
        不检查外推段：先验在外推段的协方差被三次项先验压小，不能代表真实不确定度。"""
        if self.c is None:
            self.c, self.P, self.rejects = z.copy(), R.copy(), 0
            return True, 0.6, "初始化"
        self.P = self.P + self.Q * getattr(self, "process_scale", 1.)
        inn = z - self.c
        x_o = min(x_far, self.x_far if np.isfinite(self.x_far) else x_far, self.preview)
        x_o = max(x_o, x_near + 0.5 * self.min_span)
        G = observation_matrix([x_near, x_o, x_o], self.deg)[:3]
        gi, S = G @ inn, G @ (self.P + R) @ G.T
        d2 = float(gi @ np.linalg.solve(S, gi))
        scale = max(1.0, d2 / self.gate)
        if scale > 3.0:                                         # 远超门限：拒绝本帧
            self.rejects += 1
            self.P = self.P * self.reject_inflate               # 放大先验不确定度，下一帧更容易接纳新测量
            if self.rejects >= self.reset_after:
                self.c, self.P, self.rejects = z.copy(), R.copy(), 0
                return True, 0.5, "连续多帧与历史不一致，已重新初始化"
            return False, 0.15, "本帧测量与历史不一致，采用预测值"
        S = self.P + R * scale                                  # 超过门限但不太远：放大测量噪声后更新
        K = self.P @ np.linalg.inv(S)
        self.c = self.c + K @ inn
        A = np.eye(len(self.c)) - K
        self.P = A @ self.P @ A.T + K @ (R * scale) @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.rejects = 0
        return True, math.exp(-max(0.0, d2 - 3.0) / self.gate), ""

    # ------------------------------------------------------------------ 失败与输出
    def _hold(self, t: float, reason: str, scan: RowScan | None) -> RoadGeometry:
        if self.c is not None and self.last_t is not None and t - self.last_t <= self.hold_s:
            self.P = self.P + self.Q
            conf = self.last_conf * 0.6 * (1.0 - (t - self.last_t) / (self.hold_s + 1e-9)) + 0.05
            degrees = np.flatnonzero(np.abs(self.c) > 1e-12)
            self.fit_degree = max(1, int(degrees[-1])) if len(degrees) else 1
            parts = {"temporal": 0.0, "fit_degree": self.fit_degree}
            g = self._geometry("hold", reason, conf, parts, scan, None)
            # A held curve is still constrained by this frame's pavement;
            # loss of geometry must not draw yesterday's bend over grass.
            return self._limit_to_observed(g, scan, None) if scan is not None else g
        self.reset()
        g = RoadGeometry(status="fail", reason=reason, unit=self.cam.unit)
        if scan is not None and scan.ok:
            g.rows_v, g.left_u, g.right_u = scan.rows_v, scan.left_u, scan.right_u
            g.left_ok, g.right_ok, g.mid_u, g.row_w = scan.left_ok, scan.right_ok, scan.mid_u, scan.weight
        return g

    def _geometry(self, status, reason, conf, parts, scan, coef_raw) -> RoadGeometry:
        hs, c = self.cam.height_m, self.c
        width = self.width if self.width is not None else 4.0
        ref = c.copy()
        x_near = self.x_near if np.isfinite(self.x_near) else self.x_min
        x_far = self.x_far if np.isfinite(self.x_far) else self.preview
        # Distribute points by inverse depth: close bends need more samples
        # in the image than equally spaced distant ground points.
        xs = 1. / np.linspace(1./max(x_near, .05), 1./max(x_far, .06), 64)
        # 参考路径使用当前扫描行的局部路宽。固定的近端路宽在路口/透视
        # 变化时会把远端参考路径推到人行道，不能整条曲线平移同一距离。
        width_coef = np.array([width, 0.0])
        boundary_left = boundary_right = None
        if scan is not None and scan.ok:
            valid = ((scan.weight > 0) & (scan.left_ok | scan.right_ok)
                     & np.isfinite(scan.left_u) & np.isfinite(scan.right_u))
            gx, _ = self.cam.image_to_ground(scan.mid_u[valid], scan.rows_v[valid])
            _, ly = self.cam.image_to_ground(scan.left_u[valid], scan.rows_v[valid])
            _, ry = self.cam.image_to_ground(scan.right_u[valid], scan.rows_v[valid])
            gx, wd = gx / hs, (ly - ry) / hs
            keep = np.isfinite(gx) & np.isfinite(wd) & (wd > 0) & (gx >= x_near) & (gx <= x_far)
            if keep.sum() >= 4 and np.ptp(gx[keep]) >= self.min_span:
                wc = _fit_coefficients(gx[keep], wd[keep], scan.weight[valid][keep], 1)
                predicted = polyval(wc, xs)
                if np.all(predicted > 0) and np.all(predicted < 3 * np.max(wd[keep])):
                    width_coef = wc
                # Affine boundaries use the width line directly. Only a bend
                # consumes local width smoothing and interpolated boundaries.
                if self.fit_degree != 1:
                    order = np.argsort(gx[keep])
                    wx, wy = gx[keep][order], wd[keep][order]
                    padded = np.pad(wy, (2, 2), mode="edge")
                    wy = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
                    observed_width = np.interp(xs, wx, wy)
                    boundary_left = np.interp(xs, wx, (ly[keep]/hs)[order])
                    boundary_right = np.interp(xs, wx, (ry[keep]/hs)[order])
                    wc = np.polynomial.polynomial.polyfit(xs, observed_width, min(2, len(c)-1))
                    predicted = polyval(wc, xs)
                    if np.all(predicted > 0) and np.all(predicted < 1.5*max(wy)):
                        width_coef = wc
        ref[:len(width_coef)] -= self.ref_shift * width_coef
        to_out = unit_scale(len(c), hs)                         # h 单位系数 → 输出单位系数
        cy_, ry_ = polyval(c, xs), polyval(ref, xs)
        cu, cv = self.cam.ground_to_image(xs * hs, cy_ * hs)
        ru, rv = self.cam.ground_to_image(xs * hs, ry_ * hs)
        # 偏移路径也必须有当前路面支持；逐步缩小偏移，保留最大的可见偏移。
        # 系数、地面点和图像点同步更新，界面与转向计算使用同一条路径。
        if self.ref_shift and scan is not None and scan.prob_map is not None:
            ph, pw = scan.prob_map.shape
            for factor in np.linspace(1., 0., 17):
                # The first candidate is the full offset projected above.
                if factor < 1.:
                    ref = c.copy()
                    ref[:len(width_coef)] -= factor * self.ref_shift * width_coef
                    ry_ = polyval(ref, xs)
                    ru, rv = self.cam.ground_to_image(xs * hs, ry_ * hs)
                coords = np.column_stack((ru * pw / self.cam.width, rv * ph / self.cam.height))
                finite = np.isfinite(coords).all(1)
                uv = np.where(finite[:, None], coords, -1).round().astype(int)
                inside = finite & (uv[:, 0] >= 0) & (uv[:, 0] < pw) & (uv[:, 1] >= 0) & (uv[:, 1] < ph)
                supported = np.zeros(len(xs), bool)
                supported[inside] = scan.prob_map[uv[inside, 1], uv[inside, 0]] >= self.prob_threshold
                if supported.mean() >= 0.95 or factor == 0.0:
                    # Reduce offset immediately at an edge; restore it over
                    # time so one repaired pixel does not move the whole path.
                    old = self.ref_factor
                    chosen = factor if old is None or factor <= old else min(factor, old+.08*getattr(self,"process_scale",1.))
                    self.ref_factor = chosen
                    if chosen != factor:
                        ref = c.copy()
                        ref[:len(width_coef)] -= chosen * self.ref_shift * width_coef
                        ry_ = polyval(ref, xs)
                        ru, rv = self.cam.ground_to_image(xs * hs, ry_ * hs)
                    if factor < 1.0 and status == "ok":
                        status, reason, conf = "low", "右侧可见路面受限，已缩小参考路径偏移", min(conf, 0.6)
                    break
        if boundary_left is None:
            # The affine reference and corridor must use the same width.
            # Interpolating clipped near rows clamps width at the nearest
            # observed row and flares an otherwise straight corridor.
            local_width = polyval(width_coef, xs)
            boundary_left, boundary_right = cy_+local_width/2, cy_-local_width/2
        g = RoadGeometry(
            status=status, reason=reason, confidence=float(np.clip(conf, 0, 1)),
            conf_parts={**parts, "width_defaulted": float(self.width is None)},
            unit=self.cam.unit, coef=c * to_out, coef_raw=None if coef_raw is None else coef_raw * to_out,
            ref_coef=ref * to_out, x_near=x_near * hs, x_far=x_far * hs, width=width * hs,
            center_px=np.stack([cu, cv], 1), ref_px=np.stack([ru, rv], 1),
            center_ground=np.stack([xs, cy_], 1) * hs, ref_ground=np.stack([xs, ry_], 1) * hs,
            left_ground=np.stack([xs, boundary_left], 1) * hs,
            right_ground=np.stack([xs, boundary_right], 1) * hs,
            support_mask=None if scan is None else scan.mask)
        if scan is not None and scan.ok:
            g.rows_v, g.left_u, g.right_u = scan.rows_v, scan.left_u, scan.right_u
            g.left_ok, g.right_ok, g.mid_u, g.row_w = scan.left_ok, scan.right_ok, scan.mid_u, scan.weight
        return g
