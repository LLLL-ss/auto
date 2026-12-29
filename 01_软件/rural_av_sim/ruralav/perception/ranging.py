"""障碍物接地点的水平测距；参考估计与已验证标定结果分别标记。

保留主相机的 h 单位和 calibrated 状态。自标定高度只用于此显示分支，
不把估计米数写入原有 x_m/y_m，也不改变转向或行为建议的标定状态。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import cv2
import numpy as np

from ..config import ConfigError, validate_reference_scale
from ..types import DISTANCE_ORIGIN_TEXT, DISTANCE_SOURCE_TEXT, Obstacle
from .range_tracking import RangeConsistency
from .passing import registered_component


class GroundContactRanger:
    def __init__(self, cfg, cam, calib=None, selfcal=None):
        self.cam = cam
        opts = cfg.get("obstacles", {}).get("distance", {})
        self.enabled = bool(opts.get("enabled", True))
        self.min_m = self._number(opts.get("min_m", 0.5), "min_m", positive=True)
        self.max_m = self._number(opts.get("max_m", 100.0), "max_m", positive=True)
        self.margin = self._number(opts.get("horizon_margin_px", 8.0), "horizon_margin_px")
        self.min_box_h = self._number(opts.get("min_box_height_px", 12.0), "min_box_height_px")
        self.tau = self._number(opts.get("smoothing_tau_s", 0.2), "smoothing_tau_s")
        if self.max_m <= self.min_m:
            raise ConfigError("obstacles.distance.max_m 必须大于 min_m")
        self.source, self.height_m, self.estimated = "unavailable", None, True
        self.note = "缺少相机高度和地面标定，距离未知"
        if cam.calibrated:
            self.source, self.height_m = "ground_calibrated", cam.height_m
            self.estimated = not bool((calib or {}).get("verified", False))
            self.note = "平地接地点投影" + ("，标定尚未经实测验证" if self.estimated else "，标定已实测验证")
        elif opts.get("camera_height_m") is not None:
            self.height_m = self._number(opts["camera_height_m"], "camera_height_m", positive=True)
            self.source, self.note = "ground_height", "使用配置中的相机高度和平地假设，未经实测验证"
        elif opts.get("use_selfcal_height", True) and selfcal and selfcal.get("accepted_focal"):
            height = selfcal.get("cam_height_m")
            if height is not None and math.isfinite(float(height)) and float(height) > 0:
                self.source, self.height_m = "ground_selfcal", float(height)
                self.note = "使用光流自标定高度和平地假设，未经实测验证"
        offset = opts.get("camera_to_front_m")
        if offset is None:
            offset = ((calib or {}).get("vehicle") or {}).get("camera_to_front_m")
        elif self.source == "ground_calibrated":
            self.estimated = True  # 显示配置覆盖了标定原点，需要重新验证
        self.origin = "vehicle_front" if offset is not None else "camera_ground"
        self.offset = 0.0 if offset is None else self._number(offset, "camera_to_front_m")
        self.hist = {}

    @staticmethod
    def _number(value, name, positive=False):
        try:
            result = float(value)
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"obstacles.distance.{name} 必须为有限数值") from exc
        if not math.isfinite(result) or (result <= 0 if positive else result < 0):
            raise ConfigError(f"obstacles.distance.{name} 必须为{'正数' if positive else '非负数'}")
        return result

    def describe(self):
        return {"enabled": self.enabled, "source": self.source, "source_text": DISTANCE_SOURCE_TEXT[self.source],
                "available": self.enabled and self.height_m is not None,
                "estimated": self.estimated, "camera_height_m": self.height_m,
                "origin": self.origin, "origin_text": DISTANCE_ORIGIN_TEXT[self.origin],
                "camera_to_front_m": self.offset if self.origin == "vehicle_front" else None,
                "definition": "目标接地点到测距原点的水平直线距离，不是光轴深度或目标中心距离",
                "note": self.note, "range_m": [self.min_m, self.max_m]}

    def reset(self):
        self.hist.clear()

    def update(self, obstacles: list[Obstacle], t: float):
        # 复制当帧俯仰，保持与动态地平线一致；主相机的尺度和标定状态不变。
        metric_cam = replace(self.cam, height_m=self.height_m) if self.height_m is not None else None
        for ob in obstacles:
            ob.distance_observation_m = ob.distance_ground_m = math.nan
            ob.distance_ground_depth_relative_error = math.nan
            ob.distance_status = "unavailable"
            ob.distance_m = ob.distance_forward_m = ob.distance_lateral_m = math.nan
            ob.distance_source, ob.distance_estimated = "unavailable", True
            ob.distance_origin = self.origin
            reason = self._invalid_reason(ob, obstacles, metric_cam)
            if reason:
                ob.distance_note = reason
                if ob.track_id is not None:
                    self.hist.pop(ob.track_id, None)
                continue
            x1, _, x2, y2 = ob.box
            xs, ys = metric_cam.image_to_ground([(x1 + x2) / 2], [y2])
            xy = np.array([float(xs[0]) - self.offset, float(ys[0])])
            distance = float(np.linalg.norm(xy))
            if not np.isfinite(xy).all() or xy[0] <= 0:
                ob.distance_note = "接地点无法投影到前方地面"
            elif not self.min_m <= distance <= self.max_m:
                ob.distance_note = f"超出显示测距范围 {self.min_m:g}–{self.max_m:g} m"
            else:
                ob.distance_observation_m = ob.distance_ground_m = distance
                ob.distance_status = "estimated" if self.estimated else "measured"
                if ob.track_id is not None:
                    previous = self.hist.get(ob.track_id)
                    if previous and previous[2] == ob.cls and 0 < t - previous[0] <= 0.5 and self.tau > 0:
                        alpha = 1.0 - math.exp(-(t - previous[0]) / self.tau)
                        xy = previous[1] + alpha * (xy - previous[1])
                    self.hist[ob.track_id] = (t, xy, ob.cls)
                ob.distance_forward_m, ob.distance_lateral_m = map(float, xy)
                ob.distance_m = float(np.linalg.norm(xy))
                ob.distance_source, ob.distance_estimated = self.source, self.estimated
                ob.distance_note = self.note
                continue
            if ob.track_id is not None:
                self.hist.pop(ob.track_id, None)
        self.hist = {key: val for key, val in self.hist.items() if 0 <= t - val[0] <= 0.5}

    def _invalid_reason(self, ob, obstacles, cam):
        if getattr(ob, "wiper_contact_occluded", False):
            return "雨刷遮挡接地点，等待当前可见观测"
        if ob.detection_source == "optical_flow":
            return "遮挡补跟：当前无检测观测，距离待确认"
        if not self.enabled:
            return "测距显示已关闭"
        if cam is None:
            return self.note
        x1, y1, x2, y2 = ob.box
        if not all(math.isfinite(v) for v in ob.box) or x2 <= x1 or y2 <= y1:
            return "检测框无效"
        if y2 >= cam.height - 3:
            return "框底被画面截断，接地点不可见"
        if x1 <= 1 or x2 >= cam.width - 2:
            return "检测框被画面侧边截断"
        if y2 - y1 < self.min_box_h:
            return "目标过小，接地点不可靠"
        if y2 <= cam.horizon_v() + self.margin:
            return "接地点在地平线附近或以上"
        uc = (x1 + x2) / 2
        for other in obstacles:
            if other is ob:
                continue
            a, b, c, d = other.box
            if a + 2 < uc < c - 2 and b < y2 < d - 3:
                return "接地点被另一目标遮挡"
        return ""


@dataclass
class _Estimate:
    xy: np.ndarray
    std: float
    source: str
    note: str
    estimated: bool = True
    quality: float = 1.0
    target: str = "ground_contact"

    @property
    def distance(self):
        return float(np.linalg.norm(self.xy))


class _RangeHistory(NamedTuple):
    t: float
    xy: np.ndarray
    cls: str
    box: tuple
    source: str
    target: str
    rate: float = 0.
    samples: int = 1
    pending: int = 0
    residual: float = 0.
    observations: tuple = ()


class ObstacleRanger(GroundContactRanger):
    """Uncertainty-aware ground/depth fusion with an explicit height baseline.

    GroundContactRanger is kept unchanged for reproducible v0.4.0 comparisons.
    Estimated metres never populate the calibrated planning coordinates.
    """
    def __init__(self, cfg, cam, calib=None, selfcal=None):
        super().__init__(cfg, cam, calib, selfcal)
        opts = cfg.get("obstacles", {}).get("distance", {})
        self.method = opts.get("method", "hybrid")
        self.reference_scale = validate_reference_scale(opts.get("reference_scale", 1.))
        self._reference_raw = {}
        if self.method not in ("ground", "hybrid"):
            raise ConfigError("obstacles.distance.method 必须为 ground 或 hybrid")
        self.pixel_sigma = self._number(opts.get("contact_sigma_px", 2.), "contact_sigma_px", positive=True)
        self.rel_floor = self._number(opts.get("relative_sigma_floor", .08), "relative_sigma_floor", positive=True)
        self.priors = opts.get("height_priors_m", {})
        for name, values in self.priors.items():
            if not isinstance(values, (list, tuple)) or len(values) != 2:
                raise ConfigError(f"height_priors_m.{name} 应为 [高度, 标准差]")
            for value in values:
                self._number(value, f"height_priors_m.{name}", positive=True)
        self.height_fallback = bool(opts.get("height_fallback", True))
        self.near_opts = opts.get("near_vehicle", {})
        self.near_enabled = bool(self.near_opts.get("enabled", True))
        self.edge_margin = self._number(self.near_opts.get("edge_margin_ratio", .01),
                                        "near_vehicle.edge_margin_ratio")
        self.near_height = self._number(self.near_opts.get("min_height_ratio", .25),
                                        "near_vehicle.min_height_ratio", positive=True)
        self.near_bottom = self._number(self.near_opts.get("bottom_ratio", .78),
                                        "near_vehicle.bottom_ratio", positive=True)
        if self.edge_margin > .1 or self.near_height > 1 or self.near_bottom > 1:
            raise ConfigError("near_vehicle 比例超出有效范围")
        self.vehicle_classes = set(cfg.get("obstacles", {}).get("vehicle_classes") or
                                   ("car", "truck", "bus", "motorcycle"))
        self.gap = self._number(opts.get("max_track_gap_s", .35), "max_track_gap_s", positive=True)
        self.height_rel_sigma = .03
        if selfcal and selfcal.get("cam_height_ci95") and self.height_m:
            lo, hi = selfcal["cam_height_ci95"]
            self.height_rel_sigma = max(.03, (hi - lo) / (3.92 * self.height_m))
        # Off unless configured: the per-frame fusion above stays the reproducible baseline.
        self.consistency = RangeConsistency({"enabled": False, **(opts.get("track_consistency") or {})},
                                            self.gap, cam.width, cam.height)
        if self.tau <= 0:
            self.consistency.enabled = False      # smoothing_tau_s: 0 still means unfiltered per-frame output

    def describe(self):
        result = super().describe()
        result.update(method=self.method, uncertainty="heuristic standard deviation; not calibrated coverage",
                      definition="按 distance_target 区分接地点/近侧可见车身的水平参考距离，不是整车净空",
                      height_fallback=self.height_fallback, contact_sigma_px=self.pixel_sigma,
                      near_vehicle_guard=self.near_enabled,
                      cropped_distance="current visible surface depth, or visible ground contact; no stale values",
                      surface_definition="nearest spatially supported visible surface; not vehicle clearance",
                      baseline="GroundContactRanger / method=ground")
        result.update(reference_scale=self.reference_scale,
                      estimated=self.estimated or self.reference_scale != 1.,
                      reference_adjustment="manual; not measured calibration",
                      raw_diagnostics="distance_unadjusted_m and method-specific columns are unadjusted")
        return result

    def reset(self):
        super().reset()
        self._reference_raw.clear()
        self.consistency.reset()

    def set_reference_scale(self, value, obstacles=()):
        self.reference_scale = validate_reference_scale(value)
        self._apply_reference_scale(obstacles)

    def _apply_reference_scale(self, obstacles):
        scaled = ("distance_m", "distance_forward_m", "distance_lateral_m", "distance_std_m",
                  "distance_lower_m", "distance_upper_m")
        for ob in obstacles:
            raw = self._reference_raw.get(id(ob))
            if raw is None:
                continue
            for key, value in raw.items():
                setattr(ob, key, value)
            ob.distance_unadjusted_m = ob.distance_m if ob.distance_valid else math.nan
            ob.distance_scale = self.reference_scale
            if not ob.distance_valid or self.reference_scale == 1.:
                continue
            for key in scaled:
                value = getattr(ob, key)
                if math.isfinite(value):
                    setattr(ob, key, value * self.reference_scale)
            ob.distance_estimated = True
            if ob.distance_status == "measured":
                ob.distance_status = "estimated"
            ob.distance_note += f"；人工校正比例 {self.reference_scale:.2%}，原始估算 {ob.distance_unadjusted_m:.2f} m，未经实测校准"

    def _side_clipped(self, ob):
        margin = max(2., self.edge_margin * self.cam.width)
        return ob.box[0] <= margin or ob.box[2] >= self.cam.width - margin

    def _partial_near_vehicle(self, ob):
        x1, y1, x2, y2 = ob.box
        return (self.near_enabled and ob.cls in self.vehicle_classes and self._side_clipped(ob)
                and (y2 - y1) >= self.near_height * self.cam.height
                and y2 >= self.near_bottom * self.cam.height)

    def _contact(self, ob, obstacles, cam):
        if getattr(ob, "wiper_contact_occluded", False):
            return None, "雨刷遮挡接地点"
        x1, _, x2, y2 = ob.box
        points = np.linspace(x1 + .2 * (x2 - x1), x2 - .2 * (x2 - x1), 11)
        visible = np.ones(len(points), dtype=bool)
        for other in obstacles:
            if other is ob or not all(math.isfinite(v) for v in other.box):
                continue
            a, b, c, d = other.box
            if d > y2 + 3 and b < y2:
                visible &= ~((points > a + 2) & (points < c - 2))
        if visible.sum() < 3:
            return None, "接地点被另一目标遮挡"
        u = float(np.median(points[visible]))
        partial = visible.sum() < len(points) or x1 <= 1 or x2 >= cam.width - 2
        return (u, y2, partial), ""

    def _ground(self, ob, obstacles, cam):
        if cam is None:
            return None, self.note
        x1, y1, x2, y2 = ob.box
        if y2 >= cam.height - 3:
            return None, "框底被画面截断，接地点不可见"
        # A registered component supplies a full-width contact edge even
        # when its height alone is too small for a generic detector box.
        compact = (cam.calibrated and registered_component(ob)
                   and y2-y1 >= 6 and x2-x1 >= self.min_box_h and not self._side_clipped(ob))
        if y2 - y1 < self.min_box_h and not compact:
            return None, "目标过小，接地点不可靠"
        contact, reason = self._contact(ob, obstacles, cam)
        if contact is None:
            return None, reason
        u, v, partial = contact
        # Homographies can have a slanted horizon; do not use the centre row.
        horizon = cam.horizon_v()
        if cam.H is not None and abs(cam.H[2, 1]) > 1e-12:
            horizon = -(cam.H[2, 0] * u + cam.H[2, 2]) / cam.H[2, 1]
        if v <= horizon + self.margin:
            return None, "接地点在地平线附近或以上"
        x, y = cam.image_to_ground([u, u, u, u - 1, u + 1], [v, v - 1, v + 1, v, v])
        xy = np.array([x[0] - self.offset, y[0]], dtype=float)
        if not np.isfinite(xy).all() or xy[0] <= 0:
            return None, "接地点无法投影到前方地面"
        distance = float(np.linalg.norm(xy))
        r = np.hypot(x - self.offset, y)
        if not np.isfinite(r).all():
            return None, "接地点投影对像素变化不稳定"
        derivative = math.hypot((r[2] - r[1]) / 2, (r[4] - r[3]) / 2)
        std = math.hypot(self.pixel_sigma * derivative, self.height_rel_sigma * distance)
        std = max(std, self.rel_floor * distance, .10)
        note = self.note
        if partial:
            std = max(std, .25 * distance)
            note += "；使用可见接地点，存在侧边截断或局部遮挡"
        return _Estimate(xy, std, self.source, note, self.estimated or partial, .6 if partial else 1.), ""

    def _height(self, ob, cam, occluded):
        prior = self.priors.get(ob.cls)
        if not self.height_fallback or prior is None or cam is None or occluded:
            return None
        x1, y1, x2, y2 = ob.box
        if y1 <= 2 or y2 >= cam.height - 3 or y2 - y1 < self.min_box_h or self._side_clipped(ob):
            return None
        # Upright-object rays, corrected for camera pitch. Height is a prior,
        # not a measured property of this particular child/car/truck.
        u = .5 * (x1 + x2)
        us, vs = cam._undistort(np.array([u, u]), np.array([y1, y2]))
        a = (us[1] - cam.cx) / cam.fx
        b = (vs - cam.cy) / cam.fy
        st, ct = math.sin(cam.pitch), math.cos(cam.pitch)
        fwd = ct - b * st
        if np.any(fwd <= 0):
            return None
        slopes = (b * ct + st) / fwd
        delta = slopes[1] - slopes[0]
        if delta <= 1e-6:
            return None
        h, hstd = map(float, prior)
        z = h / delta
        right = a * z / fwd[1]
        sy, cy = math.sin(cam.yaw), math.cos(cam.yaw)
        xy = np.array([cy * z + sy * right - self.offset, sy * z - cy * right])
        d = float(np.linalg.norm(xy))
        std = d * math.sqrt((hstd / h) ** 2 + (.04 ** 2) + (2 * self.pixel_sigma / (y2 - y1)) ** 2)
        return _Estimate(xy, max(std, .25 * d), "height_prior",
                         f"类别高度先验 {h:g}±{hstd:g} m；姿态和个体高度未知，仅供参考", quality=.5)

    def _depth(self, ob, obstacles, cam, depth):
        if cam is None or depth is None or depth.shape != (cam.height, cam.width):
            return None
        x1, y1, x2, y2 = ob.box
        cropped = self._side_clipped(ob) or y2 >= cam.height - 3
        x1, x2 = np.clip([x1, x2], 0, cam.width)
        y1, y2 = np.clip([y1, y2], 0, cam.height)
        # Short contacts require a complete current contour registered on
        # two separate moving baselines. Never enlarge the depth sample.
        if x2 - x1 < 5 or (y2 - y1 < 8 and not (
                cam.calibrated and y2-y1 >= 6 and x2-x1 >= 14 and registered_component(ob))):
            return None
        near_surface = (self.near_enabled and ob.cls in self.vehicle_classes and
                        y2 - y1 >= .20 * cam.height and y2 >= .70 * cam.height)
        # Large nearby vehicles can span several metres along the optical axis.
        # Include the near body, while avoiding the tyre/road and sky corners.
        xlo, xhi, ylo, yhi = (.05, .95, .30, .88) if near_surface else (.25, .75, .25, .75)
        a, c = np.clip([int(x1 + xlo * (x2 - x1)), int(math.ceil(x1 + xhi * (x2 - x1)))], 0, cam.width)
        b, d = np.clip([int(y1 + ylo * (y2 - y1)), int(math.ceil(y1 + yhi * (y2 - y1)))], 0, cam.height)
        if c - a < 3 or d - b < 3:
            return None
        roi = depth[b:d, a:c]
        valid = np.isfinite(roi) & (roi > 0)
        for other in obstacles:
            if other is ob or not all(math.isfinite(v) for v in other.box):
                continue
            p, q, r, s = other.box
            if s > y2 + 3:
                l, rt = max(a, int(p)), min(c, int(math.ceil(r)))
                up, bot = max(b, int(q)), min(d, int(math.ceil(s)))
                if rt > l and bot > up:
                    valid[up - b:bot - b, l - a:rt - a] = False
        values = roi[valid]
        # A near vehicle can remain visible as a narrow strip beside another
        # vehicle. Test its connected depth support before discarding it just
        # because most of the detection box is occluded.
        min_fraction = .04 if near_surface else .25
        if values.size < max(9, min_fraction * roi.size):
            return None
        partial_surface = cropped or (near_surface and values.size < .75 * roi.size)
        if near_surface:
            supported = self._near_surface_support(roi, valid)
            if supported is None:
                return None
            valid = supported
            values = roi[valid]
        z = float(np.median(values))
        spread = 1.4826 * float(np.median(np.abs(values - z)))
        if spread / z > .30:
            return None
        # Optical-axis depth is not Euclidean distance. Convert the actual
        # sampled surface ray through pitch/yaw before taking a ground norm.
        vv, uu = np.nonzero(valid)
        u, v = float(np.median(uu) + a), float(np.median(vv) + b)
        uarr, varr = cam._undistort(np.array([u]), np.array([v]))
        right = (uarr[0] - cam.cx) / cam.fx * z
        down = (varr[0] - cam.cy) / cam.fy * z
        forward = math.cos(cam.pitch) * z - math.sin(cam.pitch) * down
        sy, cy = math.sin(cam.yaw), math.cos(cam.yaw)
        xy = np.array([cy * forward + sy * right - self.offset, sy * forward - cy * right])
        distance = float(np.linalg.norm(xy))
        std = math.hypot(max(spread, .15 * z), .05 * distance)
        note = ("Metric3D 近侧可见车身的连续深度区域；不代表整车最近点或车身净空"
                if near_surface else "Metric3D v2 Small 可见表面中位深度")
        if partial_surface:
            std = max(std, .30 * distance)
            note += "；目标被截断或局部遮挡，使用当前可见表面，不代表不可见的最近点"
        return _Estimate(xy, max(.15, std), "metric3d",
                         note + "；已按焦距去规范化，未经实测验证",
                         quality=.45 if partial_surface else .7 if near_surface else .8,
                         target="visible_surface" if near_surface or cropped else "ground_contact")

    @staticmethod
    def _near_surface_support(roi, valid):
        """Find a connected near depth patch, never a single minimum pixel.

        Tile medians suppress outliers. Require at least three adjacent tiles
        with consistent depth and enough valid support, then use their pixels.
        Foreground boxes have already been removed from `valid` by the caller.
        """
        height, width = roi.shape
        if min(height, width) < 12:
            return None
        ys, xs = np.linspace(0, height, 7, dtype=int), np.linspace(0, width, 7, dtype=int)
        medians = np.full((6, 6), np.nan)
        for row in range(6):
            for col in range(6):
                tile = roi[ys[row]:ys[row + 1], xs[col]:xs[col + 1]]
                mask = valid[ys[row]:ys[row + 1], xs[col]:xs[col + 1]]
                values = tile[mask]
                if values.size < max(9, .6 * tile.size):
                    continue
                z = float(np.median(values))
                mad = 1.4826 * float(np.median(np.abs(values - z)))
                if mad <= .15 * z:
                    medians[row, col] = z
        for z in sorted(medians[np.isfinite(medians)]):
            close = np.isfinite(medians) & (np.abs(medians - z) <= max(.30, .10 * z))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(close.astype(np.uint8), connectivity=4)
            for label in range(1, count):
                if stats[label, cv2.CC_STAT_AREA] < 3:
                    continue
                mask = np.zeros_like(valid)
                for row, col in zip(*np.nonzero(labels == label)):
                    mask[ys[row]:ys[row + 1], xs[col]:xs[col + 1]] = True
                mask &= valid & (np.abs(roi - z) <= max(.30, .15 * z))
                if mask.sum() >= max(27, .04 * roi.size):
                    return mask
        return None

    @staticmethod
    def _select(ground, depth, height):
        if ground is None:
            return depth or height, False
        if depth is None:
            return ground, bool(height and abs(ground.distance - height.distance) >
                                2.5 * math.hypot(ground.std, height.std))
        delta = abs(ground.distance - depth.distance)
        limit = max(.20 * min(ground.distance, depth.distance), 2.5 * math.hypot(ground.std, depth.std))
        if depth.target == "visible_surface":
            # Body surface and box-bottom contact are different physical points.
            # Averaging them can push the visible near body farther away.
            return depth, delta > limit
        if delta > limit:
            # Do not silently average contradictory geometry. Show the more
            # stable estimate with a conflict flag and a spanning interval.
            best = min((ground, depth), key=lambda v: v.std / max(v.distance, .1))
            return replace(best, estimated=True, quality=min(best.quality, .35)), True
        # Conservative mixture variance includes disagreement and does not
        # claim the correlated ground/depth estimates to be independent.
        wg, wd = 1 / ground.std ** 2, 1 / depth.std ** 2
        alpha = wg / (wg + wd)
        xy = alpha * ground.xy + (1 - alpha) * depth.xy
        variance = alpha * ground.std ** 2 + (1 - alpha) * depth.std ** 2 + alpha * (1 - alpha) * delta ** 2
        return _Estimate(xy, math.sqrt(variance), "ground_depth_fused",
                         "地面与 Metric3D 深度一致性加权；不确定度为未校准估计", quality=min(ground.quality, depth.quality)), False

    def _ground_depth_relative_error(self, ground, depth):
        # The scale of these image measurements is set by camera distance.
        # Restore the forward coordinate before computing the horizontal norm.
        # Compare positions so lateral disagreement cannot cancel a range error.
        if (ground is None or depth is None or ground.quality < 1.
                or depth.target != "ground_contact" or min(ground.xy[0], depth.xy[0]) <= 0.
                or not np.isfinite(ground.xy).all() or not np.isfinite(depth.xy).all()):
            return math.nan
        camera_range = math.hypot(ground.xy[0] + self.offset, ground.xy[1])
        return math.hypot(*(ground.xy - depth.xy)) / camera_range

    def _same_track(self, ob, previous, choice, t):
        """Reject recycled IDs in both image axes, while retaining car/truck relabels.

        A change between contact-compatible ground/depth estimators is not a
        new object. A visible body surface or a class-size prior is a different
        observation point/model and must not inherit a contact distance.
        """
        if previous is None or not 0 < t - previous.t <= self.gap or previous.target != choice.target:
            return False
        if previous.source != choice.source and "height_prior" in (previous.source, choice.source):
            return False
        if previous.cls != ob.cls and not ({previous.cls, ob.cls} <= self.vehicle_classes
                                           and choice.source != "height_prior"):
            return False
        old, new = np.asarray(previous.box), np.asarray(ob.box)
        sizes0, sizes1 = old[2:] - old[:2], new[2:] - new[:2]
        ratios = sizes1 / np.maximum(sizes0, 1.)
        if np.any(ratios < .4) or np.any(ratios > 2.5):
            return False
        shift = np.abs((old[:2] + old[2:] - new[:2] - new[2:]) / 2)
        return bool(np.all(shift < np.maximum([.04 * self.cam.width, .04 * self.cam.height],
                                              .8 * np.maximum(sizes0, sizes1))))

    def _filter_current(self, ob, choice, t):
        """Causal range/range-rate filter, corrected only by a current observation.

        The previous display low-pass increased its gain for the largest
        innovations and reset whenever fusion changed source. Both behaviours
        let the noisiest observations through. Predict motion first, then use
        bounded residual corrections. Consistent box expansion supplies early
        closing-rate evidence instead of delaying a fast oncoming vehicle.
        """
        raw = choice.distance
        previous = self.hist.get(ob.track_id) if ob.track_id is not None else None
        if self.tau <= 0 or not self._same_track(ob, previous, choice, t):
            xy, rate, count, pending, residual = choice.xy.copy(), 0., 1, 0, 0.
            observations = ((t, raw),)
        else:
            dt = t - previous.t
            old_distance = float(np.linalg.norm(previous.xy))
            rate = previous.rate
            observations = (*previous.observations[-4:], (t, raw))
            trend_rate = None
            if len(observations) >= 4:
                # Ignore adjacent-frame differences: they amplify alternating
                # pixel/depth noise. Median slopes over a short causal window
                # also follow motion when box dimensions themselves are flat
                # (articulation, a partly cropped body, or a detector resize).
                slopes = np.array([(b[1] - a[1]) / (b[0] - a[0])
                                   for i, a in enumerate(observations)
                                   for b in observations[i + 2:]])
                median = float(np.median(slopes))
                support = np.mean(np.abs(slopes) < 2.) if abs(median) < 2. else np.mean(slopes * median > 0)
                if support >= 2 / 3 and abs(median) <= 70.:
                    trend_rate = median
            old_box, new_box = np.asarray(previous.box), np.asarray(ob.box)
            sizes0, sizes1 = old_box[2:] - old_box[:2], new_box[2:] - new_box[:2]
            # Do not infer motion from a changing crop/occlusion, nor from just
            # one jittering edge. Both dimensions must support the same scale.
            cropped = (self._side_clipped(ob) or new_box[3] >= self.cam.height - 3
                       or old_box[0] <= 2 or old_box[2] >= self.cam.width - 2
                       or old_box[3] >= self.cam.height - 3)
            ratio = sizes0 / np.maximum(sizes1, 1.)
            scale_valid = (not cropped and np.min(sizes0) >= 12 and np.min(sizes1) >= 12
                           and abs(math.log(ratio[0] / ratio[1])) < .08
                           and abs(math.log(float(np.median(ratio)))) < max(.08, 2 * dt))
            if scale_valid:
                scale_rate = old_distance * (float(np.median(ratio)) - 1.) / dt
                # Unreasonably fast scale change is usually a detection box
                # resize or articulation, not a relative vehicle velocity.
                if abs(scale_rate) <= 70.:
                    if trend_rate is not None:
                        if abs(scale_rate) < 2.:
                            scale_rate = trend_rate
                        elif scale_rate * trend_rate >= 0:
                            # Scale and several independent current ranges
                            # agree on direction. Let the measured trend catch
                            # up after braking/grade changes instead of forcing
                            # every vehicle to follow a rigid-size box model.
                            scale_rate = .35 * scale_rate + .65 * trend_rate
                    weight = .55 if previous.samples < 4 else .25
                    rate = (1 - weight) * rate + weight * scale_rate
            elif trend_rate is not None:
                rate = .75 * rate + .25 * trend_rate
            predicted = max(.02, old_distance + rate * dt)
            residual = raw - predicted
            same_residual = residual * previous.residual > 0
            # Only persistent, similarly sized residuals relax the outlier
            # bound; a single depth spike cannot establish a new range-rate.
            coherent = same_residual and abs(residual - previous.residual) <= max(.5, .35 * max(abs(residual), abs(previous.residual)))
            pending = previous.pending + 1 if coherent else 1
            # A huge uncertainty must not grant an uncertain sample arbitrary
            # influence over the prediction. Persistent observations below can
            # relax this bound, while one noisy horizon/depth sample cannot.
            bound = min(max(.20, .035 * predicted, .75 * choice.std), max(.50, .15 * predicted))
            confirmed = pending >= 3 and choice.source == "ground_depth_fused"
            if confirmed:
                bound = max(bound, min(.30 * predicted, abs(residual) * .70))
            elif pending >= 3:
                bound = max(bound, min(.12 * predicted, abs(residual) * .4))
            correction = float(np.clip(residual, -bound, bound))
            tau = self.tau / (1.8 if confirmed else 1.)
            alpha = 1 - math.exp(-dt / tau)
            distance = max(.001, predicted + alpha * correction)
            # Model rate changes stay bounded; scale evidence above permits a
            # genuinely closing object to be followed from the first frames.
            rate += float(np.clip(.10 * correction / dt, -12. * dt, 12. * dt))
            rate = float(np.clip(rate, -70., 70.))
            # Range and bearing are separate: a lateral passing object must
            # follow its current ray, not average two vectors across the road.
            xy = choice.xy * (distance / max(raw, 1e-9))
            count = previous.samples + 1
            if abs(residual) > bound:
                ob.distance_limited = True
                ob.distance_note += "；当前测距突变受限，依据目标运动与连续观测确认"
            elif previous.source != choice.source:
                ob.distance_note += "；测距来源切换，保持同一接地点的运动连续性"
        if ob.track_id is not None:
            self.hist[ob.track_id] = _RangeHistory(t, xy, ob.cls, ob.box, choice.source,
                                                  choice.target, rate, count, pending, residual, observations)
        return xy

    def _scale_measure(self, ob, hidden):
        """Log box height and whether it measures the object's apparent size in this frame."""
        x1, y1, x2, y2 = ob.box
        height = y2-y1
        usable = (ob.detection_source == "detector" and height >= self.min_box_h and y1 > 2.
                  and y2 < self.cam.height-3 and not self._side_clipped(ob) and not hidden
                  and getattr(ob, "wiper_overlap", 0.) <= .10)
        return math.log(max(height, 1.)), usable

    def _consistent(self, ob, obstacles, t, ground, neural, height, reason, hidden, cropped, current_ids):
        """Track-consistent range of one detector observation (see range_tracking)."""
        c = self.consistency
        pair = lambda e: None if e is None else (e.distance, e.std/max(e.distance, 1e-6))
        first = c.absolute(None, ob.cls, pair(ground), pair(neural), pair(height))
        state = c.state_for(ob, t, current_ids, observed=None if first is None else first[0], adopt=first is not None)
        absolute = c.absolute(state, ob.cls, pair(ground), pair(neural), pair(height))
        # The box-bottom contact and the near visible body are different physical
        # points. When the observed point changes and the two readings are far
        # apart, the old level does not describe the new point: start again
        # (the learned method ratios of this object are kept).
        # The near visible body is a different physical point from the box-bottom
        # contact. It is used by itself (no ground contact in the average), but on
        # the scale this object has had so far: when a closing vehicle starts to
        # qualify as "near", its range must not step from the contact reading to
        # the raw depth reading (on the development videos +40 % to +90 %).
        surface = neural is not None and neural.target == "visible_surface"
        surface_basis = None
        if surface:
            ratio, surface_basis = c.observation_ratio(state, ob.cls, "depth", neural.distance)
            if state is None or not (surface_basis == "track" or state.target == "ground_contact"):
                surface_basis = None
                ratio = 0.               # no evidence about this object: the reading as it is
            apart = ground is not None and abs(ground.distance-neural.distance) > max(
                .20*min(ground.distance, neural.distance), 2.5*math.hypot(ground.std, neural.std))
            absolute = (math.log(neural.distance)-ratio, neural.std/max(neural.distance, 1e-6), ("depth",), bool(apart))
        # Snapshot provenance before c.update/c.learn can change the track or pool.
        ratios_used = []
        if absolute is not None:
            for method in absolute[2]:
                if method == "ground":
                    continue
                reading = neural if method == "depth" else height
                basis = (surface_basis if surface else
                         c.observation_ratio(state, ob.cls, method, reading.distance)[1])
                extrapolation = basis in ("pool_extrapolated", "pool_tapered", "prior_far")
                if basis is None or ((surface or "ground" in absolute[2]) and not extrapolation):
                    continue
                basis_text = {"track": "该目标此前比例", "pool": "近期目标比例", "prior": "默认比例",
                              "pool_extrapolated": "近期目标比例（超出近处样本距离，属外推）",
                              "pool_tapered": "逐步减弱的近期目标比例", "prior_far": "默认比例（超出近期样本距离）"}[basis]
                ratios_used.append(("深度" if method == "depth" else "类别高度") + "按" + basis_text + "换算")
        target = "visible_surface" if surface else "ground_contact"
        # A reading beyond the display range that is also far from this object's
        # level is an outlier (a contact at the horizon): not shown, not learned from.
        if (state is not None and absolute is not None and math.exp(absolute[0]) > self.max_m
                and absolute[0]-state.log_d > .4):
            ob.distance_status = "beyond_range"
            ob.distance_note = f"本帧测距超出显示范围 {self.max_m:g} m 且与此前距离不连续，暂不显示"
            return
        # A change of the observed point restarts the level only when this object
        # has no method ratio of its own to connect the two points.
        if (state is not None and absolute is not None and state.target != target
                and abs(absolute[0]-state.log_d) > .35 and c.method_ratio(state, ob.cls, "depth")[1] != "track"):
            ratios = (state.depth_ratio, state.height_ratio if state.cls == ob.cls else None)
            c.tracks.pop(ob.track_id, None)
            state = None
        else:
            ratios = None
        log_h, scale_ok = self._scale_measure(ob, hidden)
        # Use the bearing and provenance of an accepted reading, not a rejected
        # ground candidate merely because it was the first non-empty one.
        methods = () if absolute is None else absolute[2]
        used = [v for name, v in (("ground", ground), ("depth", neural), ("height", height)) if name in methods]
        choice = used[0] if used else None
        unit = None
        if choice is not None and np.isfinite(choice.xy).all() and choice.xy[0] > 0:
            unit = choice.xy/max(choice.distance, 1e-9)
        if absolute is None and state is None:
            ob.distance_status = "near" if cropped == "bottom" else "partial" if cropped else "unavailable"
            if cropped:
                ob.distance_target = "visible_surface"
            ob.distance_note = reason or "没有可用的测距观测"
            self.hist.pop(ob.track_id, None)
            return
        if absolute is None and state.coast+(t-state.t) > c.coast_s:
            # No observation in this frame: nothing is displayed and nothing of
            # the previous range is kept for a later frame.
            ob.distance_note = reason or "没有可用的测距观测"
            ob.distance_status = "near" if cropped == "bottom" else "partial" if cropped else "unavailable"
            if cropped:
                ob.distance_target = "visible_surface"
            c.tracks.pop(ob.track_id, None)
            self.hist.pop(ob.track_id, None)
            return
        state, limited = c.update(ob, state, t, absolute, log_h, scale_ok, unit)
        if ratios is not None:
            state.depth_ratio = ratios[0]
            if ratios[1] is not None:
                state.height_ratio = ratios[1]
        if absolute is not None:
            state.target = target
        c.learn(state, ob.cls, ground.distance if ground is not None else None,
                neural.distance if neural is not None else None,
                height.distance if height is not None else None,
                # Near the horizon one pixel is many metres: such a contact must not
                # define how this object's depth or height reading is converted.
                reliable=(ground is not None and ground.quality >= 1. and not cropped
                          and ground.std <= c.ratio_max_sigma*ground.distance))
        distance = math.exp(state.log_d)
        if absolute is None:
            sigma, methods, conflict = .25, (), False
            ob.distance_source = "track_predicted"
            ob.distance_note = ((reason or "本帧无测距观测")+"；沿用此前距离（检测框尺度可用时随其变化），最长"
                                f"{c.coast_s:g}秒，不是本帧测量")
        else:
            log_observation, sigma, methods, conflict = absolute
            ob.distance_observation_m = math.exp(log_observation)
            ob.distance_conflict, ob.distance_limited = conflict, limited
            ob.distance_source = ("ground_depth_fused" if {"ground", "depth"} <= set(methods) else self.source
                                  if "ground" in methods else "metric3d" if "depth" in methods else "height_prior")
            ob.distance_note = (neural.note if surface else
                                "本帧采纳：" + "、".join({"ground": "地面接地点", "depth": "度量深度", "height": "类别高度"}[m] for m in methods) + "；按同一目标的跟踪历史滤波")
            if ratios_used:
                prefix = ("；" if surface or "ground" in methods else
                          "；本帧接地点不可用，" if ground is None else "；本帧接地点有读数但未采纳，")
                ob.distance_note += prefix + "、".join(ratios_used)
            if ground is not None and "ground" in methods and ground.quality < 1.:
                ob.distance_note += "；使用可见接地点，存在侧边截断或局部遮挡"
            if ground is None and reason:
                ob.distance_note += "；地面法失效：" + reason
        if state.target == "visible_surface":
            ob.distance_target = "visible_surface"
        if cropped:
            ob.distance_note += "；近处截断目标的可见部分参考距离，不代表整车净空"
        if conflict:
            ob.distance_note += "；测距方法存在分歧，未平均冲突读数"
        if limited:
            ob.distance_note += "；当前测距突变受限，依据连续观测确认"
        if distance < self.min_m:
            ob.distance_note += f"；小于常规测距下限 {self.min_m:g} m，仅作近距参考"
        sigma = max(sigma, self.rel_floor)       # correlated methods never claim less than the floor
        ob.distance_std_m = sigma*distance
        ob.distance_lower_m, ob.distance_upper_m = distance*math.exp(-2*sigma), distance*math.exp(2*sigma)
        if limited and absolute is not None:
            # The displayed value was held back from this frame's reading: the interval says so.
            reading = math.exp(absolute[0])
            ob.distance_lower_m = min(ob.distance_lower_m, reading)
            ob.distance_upper_m = max(ob.distance_upper_m, reading, *(v.distance for v in (ground, neural) if v is not None))
        if conflict:
            # Contradictory methods are not averaged away: the interval spans all of them.
            candidates = [v for v in (ground, neural, height) if v is not None]
            ob.distance_lower_m = min(ob.distance_lower_m, *(max(0., v.distance-2*v.std) for v in candidates))
            ob.distance_upper_m = max(ob.distance_upper_m, *(v.distance+2*v.std for v in candidates))
        if not c.visible(state, self.max_m):
            ob.distance_status = "beyond_range"
            ob.distance_note += f"；超出显示测距范围 {self.max_m:g} m"
            return
        xy = state.unit*distance
        ob.distance_forward_m, ob.distance_lateral_m = map(float, xy)
        ob.distance_m = distance
        ob.distance_estimated = bool(absolute is None or cropped or conflict or limited or distance < self.min_m
                                     or any(v.estimated for v in used))
        quality = (.35 if absolute is None or conflict or limited or distance < self.min_m else .45 if cropped
                   else neural.quality if surface else min(choice.quality, 1.) if "ground" in methods else .6)
        if ob.track_id is not None:
            # Same record as the per-frame filter keeps, for diagnostics and the reference-scale control.
            self.hist[ob.track_id] = _RangeHistory(t, xy.copy(), ob.cls, ob.box, ob.distance_source,
                                                  state.target, state.rate, state.samples)
        ob.distance_confidence = float(np.clip(ob.score*quality*math.exp(-3*sigma), 0, 1))
        ob.distance_status = ("partial" if cropped else "conflict" if conflict
                              else "low" if absolute is None or ob.distance_confidence < .45
                              else "estimated" if ob.distance_estimated else "measured")

    def _coast(self, ob, t, current_ids, reason, limit=None):
        """A tracked object without a usable detector observation in this frame (short flow hold, wiper)."""
        c = self.consistency
        limit = c.coast_s if limit is None else limit
        state = c.state_for(ob, t, current_ids, adopt=False)
        if state is None or state.coast+(t-state.t) > limit:
            if state is not None:
                c.tracks.pop(ob.track_id, None)
            return False
        state, _ = c.update(ob, state, t, None, state.log_h, False, None)
        if not c.visible(state, self.max_m):
            return False
        distance = math.exp(state.log_d)
        ob.distance_m = distance
        ob.distance_forward_m, ob.distance_lateral_m = map(float, state.unit*distance)
        ob.distance_source, ob.distance_estimated, ob.distance_status = "track_predicted", True, "low"
        ob.distance_target = state.target
        ob.distance_std_m = .25*distance
        ob.distance_lower_m, ob.distance_upper_m = distance*math.exp(-.5), distance*math.exp(.5)
        ob.distance_confidence = float(np.clip(.35*ob.score, 0, 1))
        ob.distance_note = f"{reason}；沿用此前距离，最长{limit:g}秒，不是本帧测量"
        return True

    def _riders(self, obstacles, t):
        """A rider's ground contact is hidden by the vehicle they sit on: share that vehicle's range.

        Only a person who has no range of their own in this frame takes the
        vehicle's, and the result is written into the person's track state, so
        a later own observation continues from it instead of jumping.
        """
        c = self.consistency
        for ob in obstacles:
            # A held value (no own observation in this frame) gives way to the
            # vehicle's current range; an own observation is kept.
            if (ob.cls != "person" or ob.detection_source != "detector"
                    or (ob.distance_valid and ob.distance_source != "track_predicted")):
                continue
            if ob.distance_status == "beyond_range":
                continue
            x1, y1, x2, y2 = ob.box
            for other in obstacles:
                if other is ob or other.cls not in ("motorcycle", "bicycle") or not other.distance_valid:
                    continue
                a, b, cc, d = other.box
                overlap = min(x2, cc)-max(x1, a)
                if overlap >= .6*(x2-x1) and b < y2 <= d+3 and y1 < b+.6*(d-b):
                    for key in ("distance_m", "distance_forward_m", "distance_lateral_m", "distance_std_m",
                                "distance_lower_m", "distance_upper_m", "distance_origin", "distance_target"):
                        setattr(ob, key, getattr(other, key))
                    ob.distance_source, ob.distance_estimated = other.distance_source, True
                    ob.distance_observation_m, ob.distance_borrowed = math.nan, True
                    ob.distance_conflict, ob.distance_limited = other.distance_conflict, other.distance_limited
                    ob.distance_status = "low" if other.distance_status in ("measured", "estimated") else other.distance_status
                    ob.distance_confidence = min(other.distance_confidence, .45)
                    ob.distance_note = "骑乘者接地点被所骑车辆遮挡，采用该车辆的距离"
                    source = c.tracks.get(other.track_id)
                    if ob.track_id is not None and source is not None:
                        log_h, usable = self._scale_measure(ob, True)
                        mine = c.tracks.get(ob.track_id)
                        if mine is None:
                            c.tracks[ob.track_id] = type(source)(t, ob.box, ob.cls, source.log_d, log_h, False, source.unit)
                        else:
                            mine.t, mine.box, mine.log_d, mine.log_h, mine.scale_ok = t, ob.box, source.log_d, log_h, False
                        mine = c.tracks[ob.track_id]
                        mine.target, mine.unit, mine.coast = source.target, source.unit.copy(), source.coast
                    break

    def update(self, obstacles: list[Obstacle], t: float, depth=None):
        for ob in obstacles:
            ob.distance_conflict = ob.distance_limited = ob.distance_borrowed = False
            ob.distance_observation_m = math.nan
        self._update_raw(obstacles, t, depth)
        if self.method != "ground" and self.consistency.enabled:
            self._riders(obstacles, t)
        fields = ("distance_m", "distance_forward_m", "distance_lateral_m", "distance_std_m",
                  "distance_lower_m", "distance_upper_m", "distance_note", "distance_estimated", "distance_status")
        self._reference_raw = {id(ob): {key: getattr(ob, key) for key in fields} for ob in obstacles}
        self._apply_reference_scale(obstacles)

    def _update_raw(self, obstacles: list[Obstacle], t: float, depth=None):
        if self.method == "ground":
            return super().update(obstacles, t)
        metric_cam = replace(self.cam, height_m=self.height_m) if self.height_m is not None else None
        consistent = self.consistency.enabled
        current_ids = {ob.track_id for ob in obstacles if ob.track_id is not None}
        for ob in obstacles:
            ob.distance_m = ob.distance_forward_m = ob.distance_lateral_m = math.nan
            ob.distance_std_m = ob.distance_lower_m = ob.distance_upper_m = math.nan
            ob.distance_ground_m = ob.distance_depth_m = ob.distance_height_m = math.nan
            ob.distance_ground_depth_relative_error = math.nan
            ob.distance_confidence, ob.distance_status = 0., "unavailable"
            ob.distance_source, ob.distance_estimated, ob.distance_origin = "unavailable", True, self.origin
            ob.distance_target = "ground_contact"
            ob.distance_note = ""
            if ob.detection_source == "optical_flow":
                ob.distance_note = "遮挡补跟：当前无检测观测，距离待确认"
                if not (consistent and self.enabled and self._coast(
                        ob, t, current_ids, "遮挡补跟：当前无检测观测",
                        limit=max(self.consistency.coast_s, self.consistency.flow_coast_s))):
                    self.hist.pop(ob.track_id, None)
                continue
            if getattr(ob, "wiper_overlap", 0.) > .50:
                ob.distance_note = "雨刷遮挡大部分目标，当前距离待确认"
                if not (consistent and self.enabled and self._coast(ob, t, current_ids, "雨刷遮挡大部分目标")):
                    self.hist.pop(ob.track_id, None)
                continue
            x1, y1, x2, y2 = ob.box
            valid_box = (all(math.isfinite(v) for v in ob.box) and x2 > x1 and y2 > y1
                         and x2 > 0 and y2 > 0 and x1 < self.cam.width and y1 < self.cam.height)
            if not self.enabled or not valid_box:
                ob.distance_note = "测距显示已关闭" if not self.enabled else "检测框无效"
                self.hist.pop(ob.track_id, None)
                continue
            bottom_cropped = y2 >= self.cam.height - 3
            partial_near = self._partial_near_vehicle(ob)
            ground, reason = self._ground(ob, obstacles, metric_cam)
            _, hidden = self._contact(ob, obstacles, self.cam)
            height = self._height(ob, self.cam, bool(hidden) or getattr(ob, "wiper_overlap", 0.) > .10)
            neural = self._depth(ob, obstacles, self.cam, depth)
            for value, field in ((ground, "distance_ground_m"), (height, "distance_height_m"), (neural, "distance_depth_m")):
                if value is not None:
                    setattr(ob, field, value.distance)
            if registered_component(ob):
                ob.distance_ground_depth_relative_error = self._ground_depth_relative_error(ground, neural)
            if consistent:
                self._consistent(ob, obstacles, t, ground, neural, height, reason, bool(hidden),
                                 "bottom" if bottom_cropped else "side" if partial_near else "", current_ids)
                continue
            choice, conflict = self._select(ground, neural, height)
            if choice is None or not np.isfinite(choice.xy).all() or choice.xy[0] <= 0:
                ob.distance_status = "near" if bottom_cropped else "partial" if partial_near else "unavailable"
                if bottom_cropped or partial_near:
                    ob.distance_target = "visible_surface"
                ob.distance_note = reason or "没有可用的测距观测"
                self.hist.pop(ob.track_id, None)
                continue
            ob.distance_source, ob.distance_estimated = choice.source, choice.estimated
            ob.distance_target = choice.target
            ob.distance_note = choice.note
            if bottom_cropped or partial_near:
                # Cropping does not invalidate current visible-surface depth or
                # a still-visible contact. Keep its meaning in the diagnostics.
                choice = replace(choice, estimated=True, quality=min(choice.quality, .45))
                ob.distance_estimated = True
                ob.distance_note += "；近处截断目标的可见部分参考距离，不代表整车净空"
            if ground is None and reason:
                ob.distance_note += "；地面法失效：" + reason
            raw = ob.distance_observation_m = choice.distance
            ob.distance_conflict = conflict
            candidates = [v for v in (ground, neural, height) if v is not None]
            lower, upper = max(0., raw - 2 * choice.std), raw + 2 * choice.std
            if conflict:
                lower = min(lower, *(max(0., v.distance - 2 * v.std) for v in candidates))
                upper = max(upper, *(v.distance + 2 * v.std for v in candidates))
                ob.distance_note += "；测距方法存在分歧，需复核"
            ob.distance_lower_m, ob.distance_upper_m = lower, upper
            ob.distance_std_m = choice.std
            if raw > self.max_m:
                ob.distance_status = "beyond_range"
                ob.distance_note += f"；超出显示测距范围 {self.max_m:g} m"
                # An out-of-range sample is not displayed and does not update
                # history. Keep a recent valid state only until its original
                # gap deadline: otherwise one horizon spike resets smoothing
                # and the next noisy sample becomes a new absolute initial.
                continue
            if raw < self.min_m:
                # A positive current observation is still useful nearby. The
                # old display cutoff must not erase it just as it approaches.
                choice = replace(choice, estimated=True, quality=min(choice.quality, .35))
                ob.distance_estimated = True
                ob.distance_note += f"；小于常规测距下限 {self.min_m:g} m，仅作近距参考"
            xy = self._filter_current(ob, choice, t)
            lag = abs(float(np.linalg.norm(xy)) - raw)
            ob.distance_std_m = math.hypot(choice.std, lag)
            ob.distance_lower_m = max(0., min(lower, float(np.linalg.norm(xy)) - 2 * ob.distance_std_m))
            ob.distance_upper_m = max(upper, float(np.linalg.norm(xy)) + 2 * ob.distance_std_m)
            ob.distance_forward_m, ob.distance_lateral_m = map(float, xy)
            ob.distance_m = float(np.linalg.norm(xy))
            ob.distance_confidence = float(np.clip(ob.score * choice.quality * math.exp(-3 * ob.distance_std_m / max(raw, .1)), 0, 1))
            ob.distance_status = ("partial" if bottom_cropped or partial_near else "conflict" if conflict
                                  else "low" if ob.distance_confidence < .45 else "estimated" if choice.estimated else "measured")
        self.hist = {k: v for k, v in self.hist.items() if 0 <= t - v[0] <= self.gap}
        self.consistency.prune(t)
