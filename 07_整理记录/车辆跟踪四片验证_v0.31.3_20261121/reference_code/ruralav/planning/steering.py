"""转向参考：道路方向角、预瞄方位角、左转/直行/右转判别；标定后用 Pure Pursuit 计算建议前轮转角。

角度定义（全部为度，左转 / 向左为正）
- 道路方向角 ψ：预瞄距离 x_p 处道路中线切线方向与车头方向（相机光轴经偏航修正后）的夹角，
  ψ = atan(dy/dx |x=x_p)。只与道路走向有关，不受本车在路面上横向位置的影响。
- 预瞄方位角 α：从相机地面投影点看参考路径上预瞄点 (x_p, y_p) 的方位角，α = atan2(y_p, x_p)。
- 建议前轮转角 δ：Pure Pursuit，δ = atan(2·L·sin α_r / L_d)，α_r 为后轴中心看预瞄点的方位角，
  L 为轴距，L_d 为预瞄距离。只在相机标定和车辆参数齐全时输出。
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry.camera import CameraModel
from ..geometry.poly import polyder_val, polyval
from ..types import RoadGeometry, SteeringOutput
from .reference_filter import AngleReferenceFilter

FILTER_REASON = {"warming_up": "等待三帧连续可靠路径", "discontinuity": "时间不连续，等待重新确认",
                 "nonfinite": "角度或时间无效", "constraint_infeasible": "角度约束冲突，等待重新确认"}


class SteeringEstimator:
    def __init__(self, cfg: dict, cam: CameraModel, vehicle: dict | None):
        s = cfg["steering"]
        self.cam = cam
        self.preview_h = float(s["preview_distance_h"])
        self.signal = s["direction_signal"]
        self.enter, self.exit, self.sharp = float(s["straight_enter_deg"]), float(s["straight_exit_deg"]), float(s["sharp_deg"])
        self.debounce = int(s["debounce_frames"])
        self.pp = s["pure_pursuit"]
        self.command_rate_limit = float(s.get("command_rate_limit_deg_s", 45.0))
        self.command_min_conf = float(s.get("command_min_confidence", .65))
        f = s.get("reference_filter", {})
        common = dict(min_cutoff_hz=float(f.get("min_cutoff_hz", 1.)), beta=float(f.get("beta", .12)),
                      derivative_cutoff_hz=float(f.get("derivative_cutoff_hz", 1.)),
                      max_cutoff_hz=float(f.get("max_cutoff_hz", 8.)), max_gap_s=float(f.get("max_gap_s", .25)),
                      deadband_deg=float(f.get("deadband_deg", .15)))
        self.path_filter = AngleReferenceFilter(**common, rate_limit=float(f.get("path_rate_limit_deg_s", 60.)),
            acceleration_limit=float(f.get("path_acceleration_limit_deg_s2", 240.)))
        self.command_filter = AngleReferenceFilter(**common, rate_limit=self.command_rate_limit,
            acceleration_limit=float(s.get("command_acceleration_limit_deg_s2", 180.)))
        self.min_bilateral = float(s.get("reference_min_bilateral", .5))
        self.max_inferred = float(s.get("reference_max_inferred_fraction", .25))
        self.vehicle = vehicle
        self.reset()

    def reset(self) -> None:
        self.label, self.pending, self.count = "straight", None, 0
        self.path_filter.reset()
        self.sample_t = -1. / 16.
        self._reset_command()

    def _reset_command(self) -> None:
        self.command_filter.reset()

    @property
    def command_angle(self):
        return self.command_filter.angle

    def _quality_reason(self, road):
        if road.status != "ok" or not math.isfinite(road.confidence) or road.confidence < self.command_min_conf:
            return "道路路径置信度不足"
        cp = road.conf_parts
        bilateral, inferred = cp.get("bilateral", 1.), cp.get("inferred_fraction", 0.)
        if (not math.isfinite(bilateral) or not math.isfinite(inferred)
                or bilateral < self.min_bilateral or inferred > self.max_inferred or cp.get("motion_guided")):
            return "当前道路边界证据不足"
        return ""

    def _supported(self, road, x):
        if road.support_mask is None:
            return True
        xs = np.linspace(road.x_near, x, 24)
        ys = polyval(road.ref_coef, xs)
        u, v = self.cam.ground_to_image(xs, ys)
        mask = road.support_mask
        finite = np.isfinite(u) & np.isfinite(v)
        ix = np.rint(np.where(finite, u, -1) * mask.shape[1] / self.cam.width).astype(int)
        iy = np.rint(np.where(finite, v, -1) * mask.shape[0] / self.cam.height).astype(int)
        inside = finite & (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
        good = np.zeros(len(xs), bool)
        good[inside] = mask[iy[inside], ix[inside]] > 0
        return good.mean() >= .85

    def _stable_label(self, ang: float) -> str:
        a = abs(ang)
        side = "left" if ang > 0 else "right"
        if self.label == "straight":
            want = side if a > self.enter else "straight"
        else:
            want = "straight" if a < self.exit else side
        if want == self.label:
            self.pending, self.count = None, 0
        elif want == self.pending:
            self.count += 1
            if self.count >= self.debounce:
                self.label, self.pending, self.count = want, None, 0
        else:
            self.pending, self.count = want, 1
        return self.label

    def update(self, road: RoadGeometry, speed_mps: float, t_s: float | None = None) -> SteeringOutput:
        out = SteeringOutput(mode="calibrated" if self.cam.calibrated else "reference")
        out.command_reason = "未标定相机与车辆参数"
        if road.usable and road.path_model=='polyline':
            return self._polyline_reference(road,out)
        if not road.usable or road.ref_coef is None:
            self.reset()
            out.note = "中线不可用，不输出角度"
            out.reference_reason = out.note
            return out
        c, r = road.coef, road.ref_coef
        if (not np.isfinite(c).all() or not np.isfinite(r).all()
                or not math.isfinite(road.x_near) or not math.isfinite(road.x_far)
                or not 0 <= road.x_near < road.x_far):
            self.reset()
            out.reference_reason = out.note = "路径系数或可见范围无效"
            return out
        self.sample_t = self.sample_t + 1./16. if t_s is None else float(t_s)
        xp = self.preview_h * self.cam.height_m
        if np.isfinite(road.x_far) and road.x_far < xp:
            out.note = "可见路面短于预瞄距离，按最远可见处计算"
            xp = max(road.x_far, road.x_near if np.isfinite(road.x_near) else road.x_far)
        if np.isfinite(road.x_near) and xp < road.x_near:
            xp = road.x_near
            out.note = "近处路面不可见，按最近可见处计算"
        out.preview_x = xp
        out.road_heading_deg = math.degrees(math.atan(float(polyder_val(c, xp))))
        yp = float(polyval(r, xp))
        out.preview_bearing_deg = math.degrees(math.atan2(yp, xp))
        pu, pv = self.cam.ground_to_image([xp], [yp])
        if np.isfinite(pu[0]) and np.isfinite(pv[0]):
            out.preview_point_px = (float(pu[0]), float(pv[0]))
        reason = self._quality_reason(road)
        if not reason and not self._supported(road, xp):
            reason = "预瞄路径缺少当前路面支持"
        if reason:
            self.path_filter.reset()
            self._reset_command()
            out.reference_reason = out.command_reason = reason
            out.note = reason + "，不输出前轮转角建议"
        else:
            filtered = self.path_filter.update(out.preview_bearing_deg, self.sample_t)
            out.path_reference_deg = filtered.value
            out.reference_status, out.reference_segment = filtered.status, filtered.segment
            out.reference_reason = "" if filtered.valid else FILTER_REASON.get(filtered.status, "参考暂不可用")
            if self.cam.calibrated:
                self._pure_pursuit(out, r, speed_mps, road, self.sample_t)
        ang = out.road_heading_deg if self.signal == "road_heading" else out.preview_bearing_deg
        out.direction = self._stable_label(ang)
        out.sharp = abs(ang) >= self.sharp
        return out

    def _polyline_reference(self,road,out):
        """Use the actual exported points; never evaluate a fictitious y(x)."""
        points=np.asarray(road.ref_ground,float)
        radius=np.linalg.norm(points,axis=1)
        requested=self.preview_h*self.cam.height_m
        farther=np.flatnonzero(radius>=requested)
        index=int(farther[0]) if len(farther) else len(points)-1
        tangent=np.gradient(points,axis=0)[index]
        point=points[index]
        out.preview_x=float(point[0])
        out.preview_bearing_deg=math.degrees(math.atan2(point[1],point[0]))
        out.road_heading_deg=math.degrees(math.atan2(tangent[1],tangent[0]))
        projection=road.path_camera if road.path_camera is not None else self.cam
        u,v=projection.ground_to_image([point[0]],[point[1]])
        if np.isfinite([u[0],v[0]]).all():out.preview_point_px=(float(u[0]),float(v[0]))
        self.path_filter.reset();self._reset_command()
        reason=('近车参考连接段为路面支持的推算，未输出转向执行建议' if road.conf_parts.get('approach_connector')
                else '仅有当前双侧可见片段，未输出转向执行建议' if road.conf_parts.get('paired_visible')
                else '单侧路缘与历史路宽推算，缺少双侧实测边界')
        out.reference_reason=out.command_reason=out.note=reason
        out.direction=self._stable_label(out.road_heading_deg)
        out.sharp=abs(out.road_heading_deg)>=self.sharp
        return out

    def _pure_pursuit(self, out: SteeringOutput, r: np.ndarray, v: float,
                      road: RoadGeometry, t_s: float | None) -> None:
        veh = self.vehicle
        if not veh or veh.get("missing"):
            self._reset_command()
            out.note = "车辆参数不全（" + "、".join(veh.get("missing", []) if veh else ["vehicle"]) + "），不输出前轮转角"
            out.command_reason = out.note
            return
        try:
            L, back = float(veh["wheelbase_m"]), float(veh["rear_axle_to_camera_m"])
            limit = float(veh.get("max_steer_deg", math.nan))
        except (KeyError, TypeError, ValueError):
            L = back = limit = math.nan
        if (not all(math.isfinite(z) for z in (L, back, limit, v)) or L <= 0 or back < 0
                or not 0 < limit < 90 or v < 0):
            self._reset_command()
            out.command_reason = out.note = "车辆参数或车速无效"
            return
        ld = float(np.clip(self.pp["k_lookahead_s"] * v, self.pp["ld_min_m"], self.pp["ld_max_m"]))
        xs = np.linspace(road.x_near, road.x_far, 257)
        ys = polyval(r, xs)
        d = np.hypot(xs + back, ys)                              # 后轴中心到路径点的距离
        out.requested_lookahead_m = ld
        idx = np.flatnonzero(d >= ld)
        if not len(idx):
            self._reset_command()
            out.command_reason = out.note = "可见参考路径短于 Pure Pursuit 预瞄距离"
            return
        i = int(idx[0])
        x = xs[i]
        if i > 0:
            lo, hi = xs[i-1], x
            for _ in range(32):
                mid = .5*(lo+hi)
                if math.hypot(mid+back, float(polyval(r, mid))) < ld:
                    lo = mid
                else:
                    hi = mid
            x = .5*(lo+hi)
        if not self._supported(road, x):
            self._reset_command()
            out.command_reason = out.note = "Pure Pursuit 路径缺少当前路面支持"
            return
        y = float(polyval(r, x))
        actual_distance = math.hypot(x+back, y)
        kappa = 2.0*y / actual_distance**2
        delta = math.atan(L * kappa)
        out.lookahead_m, out.curvature_1pm = actual_distance, kappa
        out.target_x_m, out.target_y_m = float(x), y
        out.front_wheel_raw_deg = float(np.clip(math.degrees(delta), -limit, limit))
        self.command_filter.angle_limit = limit
        filtered = self.command_filter.update(out.front_wheel_raw_deg, t_s)
        out.front_wheel_deg = filtered.value
        out.front_wheel_rate_deg_s, out.front_wheel_acceleration_deg_s2 = filtered.rate, filtered.acceleration
        out.command_status, out.command_segment = filtered.status, filtered.segment
        out.command_reason = "" if filtered.valid else FILTER_REASON.get(filtered.status, "前轮角参考暂不可用")
        ratio = veh.get("steering_ratio")
        try:
            ratio = float(ratio)
        except (ValueError, TypeError):
            ratio = math.nan
        if math.isfinite(ratio) and ratio > 0:
            out.steering_wheel_deg = out.front_wheel_deg * ratio

    def _smooth_command(self, target: float, t_s: float | None) -> float:
        """Compatibility entry for offline filter experiments."""
        return self.command_filter.update(float(target), float(t_s)).value
