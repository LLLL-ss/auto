"""Causal constant-speed/constant-yaw prediction, independent of road centre fits.

The band describes camera-ground displacement with an explicit assumed width.
It is neither a road corridor nor a calibrated full vehicle swept envelope.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
import numpy as np

from ..types import PredictionOutput
from .steering_wheel import _ObservedSpeedFilter, SteeringWheelEstimator


def constant_turn(speed_mps, yaw_rate_deg_s, times):
    """Vehicle coordinates: x forward, y left; stable also at zero yaw."""
    times = np.asarray(times, dtype=float)
    theta = math.radians(yaw_rate_deg_s) * times
    distance = speed_mps * times
    x = distance * np.sinc(theta / np.pi)
    y = distance * .5 * theta * np.sinc(theta / (2 * np.pi)) ** 2
    return np.column_stack((x, y)), theta


def _clip_polygon(points, normal, offset):
    """Clip a simple polygon to dot(normal, point) + offset >= 0."""
    points = np.asarray(points, float)
    if not len(points):
        return points.reshape(0, 2)
    distance = points @ normal + offset
    inside = distance >= 0.
    if inside.all():
        return points
    if not inside.any():
        return points[:0]
    # Each edge emits its intersection before its endpoint, including the
    # closing edge. Evaluate the whole projection in NumPy on every frame.
    crossing = inside != np.roll(inside, 1)
    end = np.cumsum(inside.astype(np.intp) + crossing)
    out = np.empty((end[-1], 2), dtype=float)
    out[end[inside]-1] = points[inside]
    i = np.flatnonzero(crossing)
    previous = points[i-1]
    pd = distance[i-1]
    ratio = pd / (pd-distance[i])
    out[end[i]-1-inside[i]] = previous + ratio[:, None]*(points[i]-previous)
    return out


def project_band(polygon_m, cam, metres_per_ground_unit):
    ground = np.asarray(polygon_m, float) / metres_per_ground_unit
    if cam.H is None:
        # A near plane avoids projecting points behind or almost on the camera.
        normal = np.array([math.cos(cam.yaw), math.sin(cam.yaw)]) * math.cos(cam.pitch)
        ground = _clip_polygon(ground, normal, cam.height_m * math.sin(cam.pitch) - .05)
    else:
        inverse = np.linalg.inv(cam.H)
        # H and c*H encode the same map; the clipping tolerance must share
        # that invariance as well as the subsequent perspective division.
        inverse_scale = np.linalg.norm(inverse[2])
        inverse /= inverse_scale
        # The shared camera projector also has a near-zero denominator guard;
        # give it the same normalised map without mutating the camera model.
        cam = replace(cam, H=cam.H * inverse_scale)
        # Homography scale is arbitrary; orient the near plane using visible ground.
        sign = np.sign(inverse[2] @ np.array([10. / metres_per_ground_unit, 0., 1.])) or 1.
        ground = _clip_polygon(ground, sign * inverse[2, :2], sign * inverse[2, 2] - 1e-6)
    if len(ground) < 3:
        return None
    u, v = cam.ground_to_image(ground[:, 0], ground[:, 1])
    pixels = np.column_stack((u, v))
    if not np.isfinite(pixels).all():
        return None
    for normal, offset in (([1., 0.], 0.), ([-1., 0.], cam.width - 1.),
                           ([0., 1.], 0.), ([0., -1.], cam.height - 1.)):
        pixels = _clip_polygon(pixels, np.asarray(normal), offset)
        if len(pixels) < 3:
            return None
    area = abs(np.dot(pixels[:, 0], np.roll(pixels[:, 1], 1)) -
               np.dot(pixels[:, 1], np.roll(pixels[:, 0], 1))) / 2.
    return pixels if area >= 2. else None


class _YawResponse:
    """Use current yaw evidence with a short causal window and fast release.

    A single large innovation cannot bend the band, while persistent near-zero
    evidence can clear the old turn rather than waiting for a second slow
    upstream lowpass. All durations use video timestamps.
    """
    def __init__(self, options):
        self.window = float(options.get("aggregation_window_s", .12))
        self.turn_tau = float(options.get("turn_tau_s", .06))
        self.return_tau = float(options.get("return_tau_s", .04))
        self.straight_rate = float(options.get("straight_rate_deg_s", .25))
        self.straight_confirm = float(options.get("straight_confirm_s", .10))
        self.innovation_gate = float(options.get("innovation_gate_deg_s", 8.))
        self.innovation_confirm = float(options.get("innovation_confirm_s", .06))
        self.guard_gate = float(options.get("wiper_innovation_gate_deg_s", .65))
        self.guard_confirm = float(options.get("wiper_innovation_confirm_s", .10))
        self.guard_window = float(options.get("wiper_aggregation_window_s", .24))
        self.guard_tau = float(options.get("wiper_tau_s", .16))
        self.guard_consensus_span = float(options.get("wiper_consensus_span_s", .10))
        self.guard_consensus_window = float(options.get("wiper_consensus_window_s", .30))
        self.guard_consensus_relative = float(options.get("wiper_consensus_relative_spread", .75))
        self.max_gap = float(options.get("max_gap_s", .35))
        self.reset()

    def reset(self):
        self.t = self.rate = None
        self.accepted_raw = None
        self.observations = deque()
        self.raw_history = deque(maxlen=7)
        self.pending = []
        self.guard_candidates = deque()
        self.used_consensus = False
        self.zero_since = None
        self.zero_count = 0
        self.status = "tracking"

    def _guard_consensus(self, row, gate):
        """Confirm a changing turn from several fresh, contiguous flow fits.

        During a bend the video can alternate two exposure/flow modes while
        the actual yaw is also changing. Requiring every new fit to match one
        old value within a fixed sub-degree gate locks out all later evidence.
        Three recent same-direction fits may instead establish a new envelope;
        zero/large spikes and contradictory directions cannot form consensus.
        This never supplies evidence across a missing observation interval.
        """
        if self.guard_candidates and row[0] > self.guard_candidates[-1][1]+1e-9:
            self.guard_candidates.clear()
        self.guard_candidates.append(row)
        while (self.guard_candidates
               and self.guard_candidates[0][1] < row[1]-self.guard_consensus_window):
            self.guard_candidates.popleft()
        # Use the latest sufficient interval. Keeping an entire old envelope
        # would otherwise reject a genuinely tightening or unwinding bend.
        rows = []
        for sample in reversed(self.guard_candidates):
            rows.append(sample)
            if len(rows) >= 3 and row[1]-sample[1]+1e-9 >= self.guard_consensus_span:
                break
        rows.reverse()
        if len(rows) < 3 or rows[-1][1]-rows[0][1]+1e-9 < self.guard_consensus_span:
            return None
        values = np.asarray([sample[2] for sample in rows])
        same_direction = (np.all(values > self.straight_rate)
                          or np.all(values < -self.straight_rate)
                          or np.all(np.abs(values) <= self.straight_rate))
        spread = max(2.*gate, self.guard_consensus_relative*float(np.mean(np.abs(values))))
        novel = np.count_nonzero(np.abs(values-self.accepted_raw) > gate) if self.accepted_raw is not None else 0
        if not same_direction or np.ptp(values) > spread or novel < 2:
            return None
        return rows

    def update(self, raw, timestamp, observation_dt, noise_std, guarded=False):
        if self.t is not None and timestamp == self.t:
            return self.rate, self.status
        if self.t is not None and (timestamp < self.t or timestamp-self.t > self.max_gap):
            self.reset()
        dt = timestamp-self.t if self.t is not None else observation_dt
        if not math.isfinite(dt) or dt <= 0:
            dt = 0.
        duration = (min(dt, observation_dt) if math.isfinite(observation_dt) and observation_dt > 0 else dt)
        self.t = timestamp
        self.used_consensus = False
        row = (timestamp-duration, timestamp, raw)
        consensus = self._guard_consensus(row, max(self.guard_gate, 3.*noise_std)
            if math.isfinite(noise_std) else self.guard_gate) if guarded else None
        if not guarded:
            self.guard_candidates.clear()
        if self.rate is None:
            self.rate = self.accepted_raw = raw
            self.observations.append(row)
            self.raw_history.append(raw)
            return raw, self.status

        # Near-zero confirmation uses actual observed duration and at least two
        # independent frame observations, so one zero frame cannot clear a turn.
        near_zero = (abs(raw) <= self.straight_rate
                     and (not math.isfinite(noise_std) or noise_std <= max(1., 4.*self.straight_rate)))
        if near_zero and not guarded:
            if self.zero_since is None:
                self.zero_since = timestamp-duration
            self.zero_count += 1
        else:
            self.zero_since, self.zero_count = None, 0
        if (self.zero_since is not None and self.zero_count >= 2
                and timestamp-self.zero_since+1e-9 >= self.straight_confirm):
            self.rate, self.status = 0., "straight"
            self.pending.clear()
            self.observations.clear()
            self.observations.append(row)
            self.raw_history.clear()
            self.raw_history.append(raw)
            self.accepted_raw = raw
            return self.rate, self.status

        gate = max(self.guard_gate if guarded else self.innovation_gate,
                   (3. if guarded else 4.)*noise_std if math.isfinite(noise_std) else 0.)
        if len(self.raw_history) >= 3 and not guarded:
            lower, upper = np.percentile(self.raw_history, [15., 85.])
            gate = max(gate, 2.*(upper-lower))
        if not guarded:
            # Repeated clear-frame modes must remain observable to the robust
            # scale estimate, rather than locking onto the first mode forever.
            self.raw_history.append(raw)
        # A sudden reduction is also an innovation: a single bad zero must not
        # activate the fast return profile. Rejected blade samples never widen
        # the gate or enter the time-weighted observations.
        familiar = False
        if guarded and len(self.raw_history) >= 3:
            lower, upper = np.percentile(self.raw_history, [10., 90.])
            # The camera may already have two alternating, accepted flow
            # modes. Average those modes; do not quarantine one indefinitely.
            familiar = lower-gate <= raw <= upper+gate
        large = abs(raw-self.rate) > gate and abs(raw-self.accepted_raw) > gate and not familiar
        if large and consensus is not None:
            # Only newly confirmed observations enter the aggregate. Accepted
            # rows may also be in the candidate window; never count them twice.
            last = self.observations[-1][1] if self.observations else -math.inf
            fresh = [sample for sample in consensus if sample[1] > last+1e-9]
            self.observations.extend(fresh)
            self.raw_history.extend(sample[2] for sample in fresh[:-1])
            self.pending.clear()
            self.used_consensus = True
        elif large:
            consistent = (self.pending and (raw-self.rate)*(self.pending[0][2]-self.rate) > 0
                          and abs(raw-self.pending[-1][2]) <= gate
                          and row[0] <= self.pending[-1][1]+1e-9)
            if not consistent:
                self.pending = [row]
            else:
                self.pending.append(row)
            confirm = self.guard_confirm if guarded else self.innovation_confirm
            if timestamp-self.pending[0][1]+1e-9 < confirm:
                self.status = "occlusion_filtered" if guarded else "filtered"
                return self.rate, self.status
            self.observations.extend(self.pending)
            self.pending.clear()
        else:
            self.pending.clear()
            self.observations.append(row)
        self.accepted_raw = raw
        if guarded:
            self.raw_history.append(raw)

        start = timestamp-(self.guard_window if guarded else self.window)
        while self.observations and self.observations[0][1] <= start:
            self.observations.popleft()
        weights = [max(0., hi-max(lo, start)) for lo, hi, _ in self.observations]
        covered = sum(weights)
        target = (sum(weight*row[2] for weight, row in zip(weights, self.observations))/covered
                  if covered > 0 else raw)
        returning = abs(target) < abs(self.rate) and target*self.rate >= 0
        tau = self.guard_tau if guarded else self.return_tau if returning else self.turn_tau
        alpha = 1.-math.exp(-dt/max(tau, 1e-6))
        self.rate += alpha*(target-self.rate)
        self.status = "returning" if returning else "tracking"
        return self.rate, self.status


class MotionPredictor:
    def __init__(self, cfg, cam, selfcal=None, vehicle=None):
        self.options = cfg.get("prediction", {})
        self.cam = cam
        self.vehicle = vehicle or {}
        self.response_options = self.options.get("response", {})
        self.response = _YawResponse(self.response_options)
        self.scale = 1. if cam.calibrated else math.nan
        self.scale_source = "camera_calibration" if cam.calibrated else "unavailable"
        height = (selfcal or {}).get("cam_height_m")
        if not cam.calibrated and height is not None and math.isfinite(float(height)) and float(height) > 0:
            self.scale = float(height) / cam.height_m
            self.scale_source = "selfcal_height_estimate"
        self.last_observation_t = self.last_observed_rate = None
        self.last_observed_confidence = 0.
        self.speed_filter = _ObservedSpeedFilter(cfg.get("steering_wheel", {}))
        self.minimum_speed = float(cfg.get("steering_wheel", {}).get("min_speed_mps", 2.))
        self.speed_startup_window = float(cfg.get("steering_wheel", {}).get("model_startup_window_s", 0.))
        self.speed_startup_t = None
        self.speed_startup_rows = deque()
        self.last_wiper_t = self.previous_t = None
        self.last_prediction = None
        self.preview_observations = deque()

    def reset(self):
        self.response.reset()
        self.last_observation_t = self.last_observed_rate = None
        self.last_observed_confidence = 0.
        self.speed_filter.reset()
        self.speed_startup_t = None
        self.speed_startup_rows.clear()
        self.last_wiper_t = self.previous_t = None
        self.last_prediction = None
        self.preview_observations.clear()

    def _condition_speed(self, speed, timestamp, duration, observation_key):
        if self.speed_filter.t is None and self.speed_startup_window > 0:
            self.speed_startup_t = timestamp
            self.speed_startup_rows.clear()
        if self.speed_startup_t is None:
            return self.speed_filter.update(speed, timestamp, observation_key)
        dt = timestamp-self.speed_filter.t if self.speed_filter.t is not None else duration
        if not math.isfinite(dt) or dt <= 0:
            dt = 0.
        if math.isfinite(duration) and duration > 0:
            dt = min(dt, duration)
        self.speed_startup_rows.append((timestamp-dt, timestamp, speed))
        start = timestamp-self.speed_startup_window
        while self.speed_startup_rows and self.speed_startup_rows[0][1] <= start:
            self.speed_startup_rows.popleft()
        weighted = [(row[2], max(0., row[1]-max(start, row[0]))) for row in self.speed_startup_rows]
        total, cumulative, anchor = sum(w for _, w in weighted), 0., speed
        for value, weight in sorted(weighted):
            cumulative += weight
            if cumulative >= total*.5:
                anchor = value
                break
        # Bootstrap a causal robust anchor before ordinary jump confirmation.
        # An erroneous first OCR row must not lock every later angle to itself.
        self.speed_filter.t = timestamp
        self.speed_filter.value = self.speed_filter.previous_observed = anchor
        self.speed_filter.pending = None
        if timestamp-self.speed_startup_t+1e-9 >= self.speed_startup_window:
            self.speed_startup_t = None
            self.speed_startup_rows.clear()
        return anchor, abs(anchor-speed) > 1e-9

    def _low_speed_preview(self, out, half, timestamp, current_observation=True):
        """Show a bounded spatial curvature preview when the timed band is hidden.

        A narrow camera may see ground only beyond the entire three-second
        low-speed displacement. The preview is explicitly separate geometry:
        it does not replace the timed centre/polygon, displacement, horizon or
        obstacle corridor returned by ``predict``.
        """
        options = self.options.get("low_speed_preview", {})
        if not options.get("enabled", True):
            self.preview_observations.clear()
            return
        low, high = float(options.get("min_speed_mps", .8)), float(options.get("max_speed_mps", 2.))
        if (timestamp is None or not math.isfinite(timestamp)
                or not current_observation or out.source != "constant_speed_yaw"
                or out.speed_source not in SteeringWheelEstimator.OBSERVED_SPEED_SOURCES
                or not low < out.raw_speed_mps <= high or not low < out.speed_mps <= high
                or out.confidence < float(options.get("min_confidence", .65))
                or not math.isfinite(out.yaw_rate_std_deg_s)
                or out.yaw_rate_std_deg_s < 0.
                or out.yaw_rate_std_deg_s > float(options.get("max_yaw_std_deg_s", .35))):
            self.preview_observations.clear()
            return
        if self.preview_observations and not 0 < timestamp-self.preview_observations[-1][0] <= .15:
            self.preview_observations.clear()
        self.preview_observations.append((timestamp, out.yaw_rate_deg_s, out.yaw_rate_std_deg_s))
        while self.preview_observations and self.preview_observations[0][0] < timestamp-.30-1e-9:
            self.preview_observations.popleft()
        if (len(self.preview_observations) < 3
                or timestamp-self.preview_observations[0][0]+1e-9 < .12):
            return
        rates = np.asarray([row[1] for row in self.preview_observations])
        central = float(np.median(rates))
        scatter = 1.4826*float(np.median(np.abs(rates-central)))
        limit = max(1., .5*abs(central))
        inliers = np.abs(rates-central) <= limit
        stable = (scatter <= limit and abs(out.yaw_rate_deg_s-central) <= limit
                  and (np.all(inliers[-3:])
                       or np.count_nonzero(inliers) >= max(3, math.ceil(.75*len(rates)))))
        # Turning into or out of a bend changes the mean yaw. Three successive
        # changes in one direction may establish that trend; a fresh isolated
        # spike cannot borrow a flat history to pass this test. Test residuals
        # about a robust trend instead of mistaking a genuine release for noise.
        trending = False
        if len(rates) >= 4:
            steps = np.diff(rates[-4:])
            if np.all(steps > .1) or np.all(steps < -.1):
                times = np.asarray([row[0] for row in self.preview_observations])
                slopes = [(rates[j]-rates[i])/(times[j]-times[i])
                          for i in range(len(rates)) for j in range(i+1, len(rates))]
                slope = float(np.median(slopes))
                intercept = float(np.median(rates-slope*(times-times[-1])))
                residual = rates-(intercept+slope*(times-times[-1]))
                residual_scale = 1.4826*float(np.median(np.abs(residual-np.median(residual))))
                trending = residual_scale <= limit and abs(residual[-1]) <= limit
        if not stable and not trending:
            return
        actual_distance = out.speed_mps*out.horizon_s
        maximum = min(float(options.get("max_distance_m", 10.)),
                      out.speed_mps*float(options.get("max_equivalent_horizon_s", 8.)))
        if abs(out.yaw_rate_deg_s) > 1e-9:
            maximum = min(maximum, out.speed_mps*float(options.get("max_heading_change_deg", 35.))
                          / abs(out.yaw_rate_deg_s))
        if maximum <= actual_distance+.1:
            return
        minimum_visible_height = self.cam.height*float(options.get("min_visible_height_ratio", .08))
        # Choose the shortest useful extension instead of always displaying
        # the longest allowed arc. Exact end points retain the stated limits.
        distances = np.r_[np.arange(actual_distance+.5, maximum, .5), maximum]
        for distance in distances:
            horizon = distance/out.speed_mps
            center, theta = constant_turn(out.speed_mps, out.yaw_rate_deg_s, np.linspace(0., horizon, 121))
            normals = np.column_stack((-np.sin(theta), np.cos(theta)))
            polygon = np.vstack((center+half*normals, (center-half*normals)[::-1]))
            pixels = project_band(polygon, self.cam, self.scale)
            if pixels is None or np.ptp(pixels[:, 1]) < minimum_visible_height:
                continue
            out.corridor_preview_source = "low_speed_curvature_preview"
            out.corridor_preview_distance_m = float(distance)
            out.corridor_preview_horizon_s = float(horizon)
            out.corridor_preview_ground, out.corridor_preview_px = polygon, pixels
            out.corridor_preview_reason = (f"低速空间曲率预览 {distance:.2f} m（等效{horizon:.2f}秒），"
                f"延续当前曲率；不是未来{out.horizon_s:.2f}秒位移、道路识别或障碍物风险走廊")
            return

    def predict(self, motion, speed_mps, speed_source="unavailable", t_s=None, wiper_active=False,
                speed_observation_key=None):
        out = PredictionOutput(speed_source=speed_source, scale_source=self.scale_source,
                               raw_speed_mps=speed_mps)
        responsive = t_s is not None and self.response_options.get("enabled", True)
        observed_rate = (motion.raw_yaw_rate_deg_s
                         if responsive and math.isfinite(motion.raw_yaw_rate_deg_s)
                         else motion.yaw_rate_deg_s)
        if not self.options.get("enabled", True):
            self.reset()
            out.reason = "运动预测已关闭"
            return out, None
        if responsive and not math.isfinite(t_s):
            self.reset()
            out.reason = "帧时间无效，暂停运动预测"
            return out, None
        if t_s is not None and math.isfinite(t_s):
            if self.previous_t is not None:
                if t_s == self.previous_t and self.last_prediction is not None:
                    return self.last_prediction
                if t_s < self.previous_t or t_s-self.previous_t > self.response.max_gap:
                    self.reset()
            self.previous_t = t_s
            self.last_prediction = None
            if wiper_active:
                self.last_wiper_t = t_s
        guarded = (responsive and t_s is not None and self.last_wiper_t is not None
                   and 0 <= t_s-self.last_wiper_t <= float(self.options.get("wiper_recovery_s", .25)))
        out.wiper_guard_active = guarded
        # Missing speed/scale can never be filled from a previous prediction.
        if not math.isfinite(speed_mps) or not 0 <= speed_mps <= 60:
            self.reset()
            out.reason = "当前车速缺失或过期，暂停位移预测"
            return out, None
        if not math.isfinite(self.scale):
            self.reset()
            out.reason = "缺少相机高度尺度，暂停米制位移预测"
            return out, None
        measured = (motion.valid and math.isfinite(observed_rate) and math.isfinite(motion.confidence)
                    and motion.confidence >= float(self.options.get("min_motion_confidence", .45)))
        rate, response_status = float(observed_rate), "tracking"
        rejected = False
        if measured and guarded and wiper_active and self.last_observation_t is None:
            self.preview_observations.clear()
            out.reason = "雨刷遮挡期间缺少可靠运动初值，等待清晰观测"
            return out, None
        if measured and responsive:
            rate, response_status = self.response.update(
                rate, t_s, motion.observation_dt_s, motion.sd_rate_deg_s, guarded=guarded)
            rejected = response_status == "occlusion_filtered"
        bridge_age = (t_s-self.last_observation_t if t_s is not None and self.last_observation_t is not None else math.inf)
        bridge = ((not measured or rejected) and guarded and t_s is not None and math.isfinite(t_s)
                  and 0 < bridge_age <= float(self.options.get("wiper_bridge_max_age_s", .18))
                  and self.last_observed_rate is not None and self.last_observed_confidence >= .60)
        confidence = float(motion.confidence) if measured else 0.
        if bridge:
            # Predict ego motion briefly, without changing the actual invalid
            # motion observation, updating its timestamp, or inventing a target.
            rate = self.last_observed_rate
            confidence = self.last_observed_confidence * max(.60, 1.-bridge_age/.40)
        elif not measured or rejected:
            self.preview_observations.clear()
            if not guarded:
                self.reset()
            elif not rejected:
                # Preserve only the fixed-age anchor and its pending response
                # through a brief recovery. It cannot renew its own lifetime.
                self.response.zero_since, self.response.zero_count = None, 0
            out.reason = "当前运动观测不足或雨刷恢复突变待确认，不沿用过期走廊"
            out.motion_observation_status = "occlusion_rejected" if rejected else "missing"
            return out, None
        if measured and responsive and not rejected:
            self.last_observation_t, self.last_observed_rate = t_s, rate
            self.last_observed_confidence = confidence
        raw_speed, speed_conditioned = speed_mps, False
        speed_floor = float(self.options.get("low_speed_preview", {}).get("min_speed_mps", .8))
        if (responsive and speed_source in SteeringWheelEstimator.OBSERVED_SPEED_SOURCES
                and speed_mps > speed_floor):
            speed_mps, speed_conditioned = self._condition_speed(
                speed_mps, t_s, motion.observation_dt_s, speed_observation_key)
            speed_conditioned = speed_conditioned or abs(speed_mps-raw_speed) > 1e-9
        elif responsive:
            self.speed_filter.reset()
            self.speed_startup_t = None
            self.speed_startup_rows.clear()
        horizon = float(self.options.get("horizon_s", 3.))
        if abs(rate) > 1e-6:
            horizon = min(horizon, float(self.options.get("max_heading_change_deg", 80.)) / abs(rate))
        if speed_mps > 1e-6:
            horizon = min(horizon, float(self.options.get("max_distance_m", 25.)) / speed_mps)
        times = np.linspace(0., horizon, 121)
        center, theta = constant_turn(speed_mps, rate, times)
        actual_width = self.vehicle.get("width_m")
        width = float(actual_width or self.options.get("width_m", 1.8))
        half = width / 2. + float(self.options.get("margin_m", .25))
        normals = np.column_stack((-np.sin(theta), np.cos(theta)))
        polygon = np.vstack((center + half * normals, (center - half * normals)[::-1]))
        reason = "按当前车速与偏航保持不变预测"
        if bridge:
            reason += f"；雨刷遮挡或恢复期，沿{bridge_age:.3f}秒前运动模型短时预测，非当帧光流观测"
        if guarded:
            reason += "；雨刷及恢复期双向突变保护"
        if speed_conditioned:
            reason += "；观测车速跳变确认或平滑中"
        if responsive:
            reason += "；当前偏航短窗响应"
            if response_status == "filtered":
                reason += "；偏航突变待确认"
            elif response_status == "straight":
                reason += "；连续近零偏航确认回正"
            if self.response.used_consensus:
                reason += "；当前多帧运动共识恢复"
        if not actual_width:
            reason += f"；车宽暂按{width:g} m"
        if self.scale_source == "selfcal_height_estimate":
            reason += "；尺度为自标定估计"
        if speed_source == "constant_assumption":
            reason += "；车速为配置假设"
        out = PredictionOutput(True, "wiper_short_motion_prediction" if bridge else "constant_speed_yaw", reason, horizon, speed_mps, rate,
            float(center[-1, 0]), float(center[-1, 1]), float(math.degrees(theta[-1])),
            center, polygon, confidence*(.75 if response_status == "filtered" else 1.), speed_source, self.scale_source,
            width, speed_mps / math.radians(rate) if abs(rate) > 1e-6 else math.inf)
        out.motion_observation_age_s = bridge_age if bridge else 0.
        out.wiper_guard_active = guarded
        out.motion_observation_status = "occlusion_rejected" if rejected else "missing" if bridge else "observed"
        out.raw_speed_mps, out.speed_conditioned = raw_speed, speed_conditioned
        out.yaw_rate_std_deg_s = (float(motion.sd_rate_deg_s)
            if measured and not rejected and not bridge and response_status != "filtered"
            and math.isfinite(motion.sd_rate_deg_s) else math.nan)
        if t_s is not None and math.isfinite(t_s):
            self.last_prediction = out, None
        radius = abs(out.radius_m)
        if speed_mps <= .05:
            self.preview_observations.clear()
            out.polygon_ground = None
            out.reason += "；当前近乎静止"
            return out, None
        if radius <= half:
            self.preview_observations.clear()
            out.polygon_ground = None
            out.reason += "；运动曲率与名义带宽不相容，暂停走廊绘制"
            return out, None
        pixels = project_band(polygon, self.cam, self.scale)
        if pixels is None:
            out.reason += "；预测范围位于当前视野外"
            self._low_speed_preview(out, half, t_s, current_observation=not bridge and response_status != "filtered")
        else:
            self.preview_observations.clear()
        if t_s is not None and math.isfinite(t_s):
            self.last_prediction = out, pixels
        return out, pixels
