"""Current steering-wheel angle from a sensor or a stated kinematic model.

Road tangents and historical yaw integrals are deliberately absent here.  The
kinematic channel estimates an equivalent wheel angle under negligible slip;
it cannot measure a parked vehicle's steering, tyre slip, or steering backlash.
"""
from __future__ import annotations

import csv
import math
from collections import deque
from pathlib import Path

import numpy as np

from ..config import resolve_path
from ..types import VehicleTurn


def steer_basis(result, options: dict, default_ratio: float) -> tuple[float, float] | None:
    """车辆跟的方向盘角（度，左正）和所用的转向比；没有可用于控制的转角时返回 None。

    v0.34.0 从 steer_units 拆出，供车辆记录和窗口显示换算前的角度；选角规则与 v0.33.0 相同。"""
    steering = options["steering"]
    turn = getattr(result, "steering_wheel_turn", None)
    if turn is None:
        return None
    filtered_mode = steering.get("angle", "filtered") == "filtered"
    if not turn.valid:
        # 换向暂停帧（R7-1）：界面不显示旧方向的显示角，车辆跟的滤波目标已经换到新方向一侧。
        changeover = getattr(turn, "vehicle_target_deg", math.nan)
        if (not filtered_mode or "suggested" not in steering["accept"]
                or not isinstance(changeover, (int, float)) or isinstance(changeover, bool)
                or not math.isfinite(changeover)):
            return None
        ratio = turn.steering_ratio if math.isfinite(turn.steering_ratio) and turn.steering_ratio > 0 else default_ratio
        return float(changeover), float(ratio)
    if not math.isfinite(turn.angle_deg) or turn.measurement_kind not in steering["accept"]:
        return None
    angle = turn.angle_deg
    if filtered_mode:
        filtered = getattr(turn, "filter_target_deg", math.nan)
        if isinstance(filtered, (int, float)) and not isinstance(filtered, bool) and math.isfinite(filtered):
            angle = filtered
    ratio = turn.steering_ratio if math.isfinite(turn.steering_ratio) and turn.steering_ratio > 0 else default_ratio
    return float(angle), float(ratio)


def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) and number > 0 else math.nan


class _ObservedSpeedFilter:
    """Reject isolated OCR jumps and bound the propagation of confirmed changes.

    A held value is used only while a NEW valid speed observation exists.  The
    caller rejects missing/stale/too-slow input before reaching this filter.
    This is conditioning of an inverse-model input, not a vehicle speed sensor.
    """
    def __init__(self, options):
        self.tau = float(options.get("model_speed_tau_s", .25))
        self.acceleration = float(options.get("model_max_speed_accel_mps2", 4.))
        self.jump = float(options.get("model_speed_jump_mps", 1.5))
        self.confirm = float(options.get("model_speed_confirm_s", .25))
        self.reset()

    def reset(self):
        self.t = self.value = self.previous_observed = self.pending = None

    def update(self, speed, timestamp, observation_key=None):
        if self.t is None:
            self.t, self.value, self.previous_observed = timestamp, speed, speed
            return speed, False
        dt = max(timestamp-self.t, 1e-6)
        self.t = timestamp
        gate = self.jump+self.acceleration*dt
        abrupt = abs(speed-self.previous_observed) > gate
        limited = False
        if self.pending is not None:
            pending_speed, pending_t, pending_keys = self.pending
            consistent = abs(speed-pending_speed) <= self.jump
            if consistent and pending_keys is not None and observation_key is not None:
                pending_keys.add(observation_key)
            # One CSV/OSD sample may be held over many video frames. It cannot
            # confirm its own anomaly, regardless of elapsed video time. Two
            # independent rows plus elapsed confirmation time are required
            # when the source provides sample identities. Unkeyed callers keep
            # the documented elapsed-time compatibility behaviour.
            independent = pending_keys is None or len(pending_keys) >= 2
            if consistent and independent and timestamp-pending_t >= self.confirm:
                self.previous_observed, self.pending = speed, None
            elif consistent:
                return self.value, True
            else:
                self.pending = None
        if abrupt and self.pending is None and abs(speed-self.previous_observed) > gate:
            self.pending = speed, timestamp, None if observation_key is None else {observation_key}
            return self.value, True
        self.previous_observed = speed
        change = (1.-math.exp(-dt/max(self.tau, 1e-6)))*(speed-self.value)
        bounded = float(np.clip(change, -self.acceleration*dt, self.acceleration*dt))
        limited = abs(bounded-change) > 1e-9 or abs(speed-self.value) > self.jump
        self.value += bounded
        return self.value, limited


class _BoundedAngleTrajectory:
    """Project a model estimate onto explicit rate and acceleration bounds.

    The discrete braking bound avoids driving into a hard angular boundary.
    Limits describe the displayed equivalent estimate, not validated actuation
    or human driving. Sensor measurements bypass this projection.
    """
    def __init__(self, options):
        self.rate_limit = float(options.get("model_rate_limit_deg_s", 45.))
        self.acceleration_limit = float(options.get("model_acceleration_limit_deg_s2", 180.))
        self.angle_limit = float(options.get("max_abs_angle_deg", 1080.))
        self.reset()

    def reset(self):
        self.t = self.angle = None
        self.rate = self.acceleration = 0.

    def update(self, target, timestamp, transition_dt_s=None):
        if self.t is None:
            self.t, self.angle = timestamp, target
            return target, False
        dt = max(timestamp-self.t, 1e-6)
        if transition_dt_s is not None:
            # Missing frames do not accumulate a movement budget. Resume from
            # the last displayed angle using only the current frame interval.
            dt = min(dt, max(transition_dt_s, 1e-6))
        self.t = timestamp
        error, a = target-self.angle, self.acceleration_limit
        brake_rate = math.sqrt((a*dt)**2+2.*a*abs(error))-a*dt
        desired = math.copysign(min(abs(error)/dt, self.rate_limit, brake_rate), error)
        lo = max(-self.rate_limit, self.rate-a*dt)
        hi = min(self.rate_limit, self.rate+a*dt)
        lo = max(lo, -(math.sqrt((a*dt)**2+2*a*max(0., self.angle+self.angle_limit))-a*dt))
        hi = min(hi, math.sqrt((a*dt)**2+2*a*max(0., self.angle_limit-self.angle))-a*dt)
        if lo > hi+1e-9:
            # No feasible continuous transition exists. Do not silently violate
            # a stated bound and report the result as a valid smooth estimate.
            self.reset()
            return math.nan, True
        rate = float(np.clip(desired, lo, hi))
        constrained = abs(rate-desired) > 1e-9 or abs(target-(self.angle+rate*dt)) > .1
        self.acceleration = (rate-self.rate)/dt
        self.angle += rate*dt
        self.rate = rate
        return self.angle, constrained


class _AngleFilter:
    """Time-weighted current observations followed by a causal lowpass.

    Two consistent new observations release the quarantine, so a sustained
    manoeuvre is accepted without imposing a vehicle actuator rate limit.
    There is no three-frame start-up requirement and no extrapolation.
    """
    def __init__(self, options):
        self.low = float(options.get("filter_min_cutoff_hz", .8))
        self.high = float(options.get("filter_max_cutoff_hz", 2.))
        self.beta = float(options.get("filter_beta", .008))
        self.outlier_sigma = float(options.get("outlier_sigma", 5.))
        self.window = float(options.get("aggregation_window_s", .24))
        self.derivative_tau = float(options.get("filter_derivative_tau_s", .20))
        self.quality_floor = float(options.get("filter_quality_floor", .35))
        self.reset()

    def reset(self):
        self.t = self.angle = self.last_raw = self.pending = None
        self.samples = deque(maxlen=7)
        self.observations = deque()
        self.trend = None
        self.derivative = 0.
        self.observation_key = None

    def prime(self, target, timestamp, observations):
        """Initialize from a completed causal observation window, never zero."""
        self.t = timestamp
        self.angle = self.last_raw = self.trend = target
        self.derivative = 0.
        self.pending = None
        self.samples = deque((row[2] for row in observations), maxlen=7)
        self.observations = deque(observations)

    def _append(self, raw, timestamp, duration):
        if duration > 0:
            self.observations.append((timestamp-duration, timestamp, raw))

    def _aggregate(self, timestamp, fallback):
        start = timestamp-self.window
        while self.observations and self.observations[0][1] <= start:
            self.observations.popleft()
        weighted = covered = 0.
        for lo, hi, value in self.observations:
            duration = max(0., hi-max(lo, start))
            weighted += duration*value
            covered += duration
        return weighted/covered if covered > 0 else fallback

    def update(self, raw, timestamp, std, observation_dt_s=math.nan, observation_key=None, quality=1.,
               transition_dt_s=None):
        if observation_key is not None and observation_key == self.observation_key:
            # Repainting the same allowed-age sensor row is not a second
            # independent observation that could confirm a quarantined spike.
            return self.angle, self.pending is not None
        self.observation_key = observation_key
        if self.t is None:
            self.t, self.angle, self.last_raw = timestamp, raw, raw
            self.trend = raw
            self.samples.append(raw)
            if math.isfinite(observation_dt_s) and observation_dt_s > 0:
                self._append(raw, timestamp, min(observation_dt_s, self.window))
            return raw, False
        elapsed_dt = timestamp - self.t
        dt = elapsed_dt if transition_dt_s is None else min(elapsed_dt, max(transition_dt_s, 1e-6))
        self.t = timestamp
        observed_dt = min(elapsed_dt, observation_dt_s) if math.isfinite(observation_dt_s) and observation_dt_s > 0 else dt
        center = float(np.median(self.samples))
        mad = 1.4826 * float(np.median(np.abs(np.asarray(self.samples) - center)))
        # A high/low cadence can have MAD=0 whenever the lower mode has a
        # one-sample majority. Retain ALL current raw evidence in a robust
        # spread estimate, including a quarantined point, to avoid locking
        # permanently onto one phase and biasing the turn's mean amplitude.
        q15, q85 = np.percentile(self.samples, [15., 85.])
        gate = max(12., self.outlier_sigma * min(std, 8.), 4.*mad, 2.*(q85-q15))
        self.samples.append(raw)
        # Parameter uncertainty is systematic, so only random observation noise
        # belongs in this gate. Compare with recent raw evidence rather than a
        # lagging display value to avoid rejecting an ongoing coherent ramp.
        innovation = raw-center
        large = abs(innovation) > gate
        consistent = (self.pending is not None
                      and innovation*(self.pending[0]-center) > 0
                      and abs(raw-self.pending[0]) <= max(gate, .5*abs(innovation)))
        if large and not consistent:
            self.pending = raw, timestamp, observed_dt
            return self.angle, True
        if consistent:
            pending_raw, pending_t, pending_dt = self.pending
            self._append(pending_raw, pending_t, pending_dt)
        self.pending = None
        self._append(raw, timestamp, observed_dt)
        target = self._aggregate(timestamp, raw)
        derivative = (target-self.trend)/max(dt, 1e-6)
        # Smooth the SIGNED derivative before taking its magnitude. Cadence
        # noise alternating high/low must not masquerade as a fast manoeuvre.
        derivative_alpha = 1.-math.exp(-dt/max(self.derivative_tau, 1e-6))
        self.derivative += derivative_alpha*(derivative-self.derivative)
        self.trend = target
        # Uncertain model evidence must not open a high filter bandwidth merely
        # because noise has a large derivative.  A sustained turn still has
        # unit DC gain; quality changes response speed, not its final amplitude.
        quality = float(np.clip(quality, self.quality_floor, 1.))
        cutoff = min(self.high, self.low+self.beta*abs(self.derivative))*quality
        alpha = 1. - math.exp(-2.*math.pi*cutoff*max(dt, 1e-6))
        self.angle += alpha*(target-self.angle)
        self.last_raw = raw
        return self.angle, False


class SteeringWheelEstimator:
    """Prefer a causal sensor CSV; otherwise estimate from current yaw/speed.

    ``sensor_time_offset_s`` adds to CSV timestamps to obtain video time.
    ``sensor_sign`` converts the CSV convention into positive-left angles.
    A configured but absent/stale sensor never silently becomes a model angle.
    Vehicle parameters are never invented in this module: reference defaults,
    if desired, must be explicitly supplied by the application configuration.
    """
    OBSERVED_SPEED_SOURCES = frozenset({
        "osd_csv_causal", "osd_csv", "can", "canbus", "sensor", "vehicle_sensor", "gnss", "measured",
        # 实时模式：操作员按车辆仪表设定的当前车速（不是传感器实测；见 speed.SpeedSource.set_live_kmh）。
        # 录像模式不会产生这个来源。
        "live_operator", "carla_telemetry"})

    def __init__(self, cfg, video_path, vehicle=None):
        self.options = cfg.get("steering_wheel", {})
        o, vehicle = self.options, vehicle or {}
        self.parameters_estimated = bool(o.get("parameters_estimated", False))
        # A measured calibration overrides the application's nominal household
        # vehicle defaults, while explicit non-nominal configuration wins.
        def parameter(key):
            configured, measured = _positive(o.get(key)), _positive(vehicle.get(key))
            if self.parameters_estimated and math.isfinite(measured):
                return measured
            return configured if math.isfinite(configured) else measured
        self.wheelbase = parameter("wheelbase_m")
        self.ratio = parameter("steering_ratio")
        if (self.parameters_estimated and math.isfinite(_positive(vehicle.get("wheelbase_m")))
                and math.isfinite(_positive(vehicle.get("steering_ratio")))):
            self.parameters_estimated = False
        self.max_gap = float(o.get("max_gap_s", .35))
        self.min_speed = float(o.get("min_speed_mps", 2.))
        # Direct callers may opt for immediate initialization; the application
        # configuration enables a .18s bootstrap window explicitly.
        self.startup_window = float(o.get("model_startup_window_s", 0.))
        self.min_confidence = float(o.get("min_motion_confidence", .45))
        self.straight_deg = float(o.get("straight_deg", 2.))
        self.max_angle = float(o.get("max_abs_angle_deg", 1080.))
        self.sensor_age = float(o.get("sensor_max_age_s", .1))
        self.sensor_std = float(o.get("sensor_std_deg", 1.))
        self.sensor_t = self.sensor_angle = None
        self.sensor_error = ""
        self.sensor_configured = bool(o.get("sensor_csv"))
        if self.sensor_configured:
            bound_stem = o.get("sensor_video_stem")
            templated = "{video_stem}" in str(o["sensor_csv"])
            if bound_stem and not templated and str(bound_stem).casefold() != Path(video_path).stem.casefold():
                self.sensor_error = "方向盘传感器日志绑定其他录像；请为当前录像更换日志"
            else:
                self._load_sensor(o["sensor_csv"], video_path)
        self.filter = _AngleFilter(o)
        self.speed_filter = _ObservedSpeedFilter(o)
        self.trajectory = _BoundedAngleTrajectory(o)
        self.reset()

    def _load_sensor(self, path, video_path):
        path = resolve_path(str(path).replace("{video_stem}", Path(video_path).stem))
        try:
            samples = {}
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not {"t_s", "steering_wheel_deg"}.issubset(reader.fieldnames or []):
                    self.sensor_error = "方向盘传感器CSV须含t_s和steering_wheel_deg列"
                    return
                offset = float(self.options.get("sensor_time_offset_s", 0.))
                sign = float(self.options.get("sensor_sign", 1.))
                for row in reader:
                    try:
                        timestamp = float(row["t_s"]) + offset
                        angle = float(row["steering_wheel_deg"]) * sign
                    except (TypeError, ValueError, KeyError):
                        continue
                    if math.isfinite(timestamp) and math.isfinite(angle):
                        samples[timestamp] = angle
            if samples:
                self.sensor_t, self.sensor_angle = np.asarray(sorted(samples.items()), float).T
            else:
                self.sensor_error = "方向盘传感器CSV无有效观测"
        except (OSError, UnicodeError, csv.Error) as exc:
            self.sensor_error = f"方向盘传感器CSV读取失败：{exc}"

    def reset(self):
        self.filter.reset()
        self.speed_filter.reset()
        self.trajectory.reset()
        self.previous_t = self.last_observation_t = None
        self.startup_first_t = None
        self.startup_observations = deque()
        self.source = None
        self.last_result = VehicleTurn()

    def _empty(self, reason, source=None):
        self.last_result = VehicleTurn(
            source=source or ("steering_wheel_sensor" if self.sensor_configured else "steering_wheel_kinematic"),
            measurement_kind="unavailable", note=reason, status="unavailable",
            wheelbase_m=self.wheelbase, steering_ratio=self.ratio)
        return self.last_result

    def update(self, motion, t_s, speed_mps=math.nan, speed_source="unavailable", speed_observation_key=None):
        if not self.options.get("enabled", True):
            return self._empty("方向盘转角识别已关闭")
        if not math.isfinite(t_s):
            self.reset()
            return self._empty("帧时间无效")
        frame_dt = None
        if self.previous_t is not None:
            gap = t_s-self.previous_t
            frame_dt = gap
            if gap == 0:
                return self.last_result
            if gap < 0 or gap > self.max_gap:
                self.reset()
        self.previous_t = t_s
        if self.last_observation_t is not None and t_s-self.last_observation_t > self.max_gap:
            self.filter.reset()
            self.speed_filter.reset()
            self.trajectory.reset()
            self.startup_first_t = None
            self.startup_observations.clear()
            self.last_observation_t = None
        if self.sensor_configured:
            if self.sensor_t is None:
                return self._empty(self.sensor_error or "等待方向盘传感器观测")
            # Decimal CSV timestamps plus an offset can differ from the video
            # timestamp by a floating-point ulp (e.g. 1.1-1 versus .1). This
            # nanosecond tolerance is numerical, not nearest/future sampling.
            index = int(np.searchsorted(self.sensor_t, t_s+1e-9, side="right"))-1
            if index < 0 or t_s-self.sensor_t[index] > self.sensor_age+1e-9:
                return self._empty("当前方向盘传感器数据缺失或过期；不沿用旧角度")
            raw, std = float(self.sensor_angle[index]), self.sensor_std
            random_std = std
            age = max(0., t_s-float(self.sensor_t[index]))
            source, kind = "steering_wheel_sensor", "measured"
            confidence = .98*math.exp(-.4*age/max(self.sensor_age, 1e-6))
            note = f"方向盘传感器实测；样本时差{age:.3f}秒；左正右负"
            yaw = math.nan
            observation_key = float(self.sensor_t[index])
            filtered_speed = math.nan
            filter_raw, quality, speed_limited = raw, 1., False
        else:
            observation_key = None
            if not math.isfinite(self.wheelbase) or not math.isfinite(self.ratio):
                return self._empty("缺少轴距或方向盘转向比；请配置车辆参数或导入实测转角CSV")
            if (not math.isfinite(speed_mps) or speed_mps <= self.min_speed
                    or speed_source not in self.OBSERVED_SPEED_SOURCES):
                return self._empty("缺少可靠当前车速或车速过低；运动模型无法辨识方向盘角")
            yaw = motion.raw_yaw_rate_deg_s
            if not math.isfinite(yaw):
                yaw = motion.yaw_rate_deg_s
            if (not motion.valid or not math.isfinite(yaw) or not math.isfinite(motion.confidence)
                    or motion.confidence < self.min_confidence):
                return self._empty("当前视觉运动观测不足；不依赖道路边界，也不沿用旧角度")
            z = self.wheelbase*math.radians(yaw)/speed_mps
            raw = self.ratio*math.degrees(math.atan(z))
            filtered_speed, speed_limited = self.speed_filter.update(speed_mps, t_s, speed_observation_key)
            filter_z = self.wheelbase*math.radians(yaw)/filtered_speed
            filter_raw = self.ratio*math.degrees(math.atan(filter_z))
            yaw_std = motion.sd_rate_deg_s if math.isfinite(motion.sd_rate_deg_s) else .5
            speed_std = max(.2, .05*speed_mps)
            yaw_term = self.ratio*self.wheelbase/speed_mps/(1.+z*z)*max(.05, yaw_std)
            speed_term = self.ratio*math.degrees(z/speed_mps/(1.+z*z))*speed_std
            # Parameter/model terms are heuristic, not calibrated confidence
            # bounds. Nominal household parameters receive broader uncertainty.
            parameter_fraction = .20 if self.parameters_estimated else .05
            random_std = math.sqrt(yaw_term*yaw_term+speed_term*speed_term+2.**2)
            std = math.sqrt(random_std**2+(parameter_fraction*raw)**2)
            quality = (min(1., max(.0, motion.confidence))
                       * min(1., filtered_speed/3.)
                       / math.sqrt(1.+(random_std/12.)**2))
            source, kind = "steering_wheel_kinematic", "estimated"
            confidence = min(.85, motion.confidence)*math.exp(-std/120.)
            note = "当前视觉偏航＋观测车速的低侧滑运动模型；方向盘转角估计"
            if self.parameters_estimated:
                note += "；家用车参考参数，未经本车标定"
            note += "；不确定度为启发式估计"
        if not math.isfinite(raw) or abs(raw) > self.max_angle:
            return self._empty("当前方向盘角超出配置范围，等待可靠观测", source)
        if self.source != source:
            self.filter.reset()
            self.trajectory.reset()
        self.source = source
        observation_dt = motion.observation_dt_s if kind == "estimated" else math.nan
        primed = False
        if kind == "estimated" and self.filter.t is None and self.startup_window > 0:
            if self.startup_first_t is None:
                self.startup_first_t = t_s
            duration = observation_dt if math.isfinite(observation_dt) and observation_dt > 0 else 0.
            if self.startup_observations and duration <= 0:
                duration = t_s-self.startup_observations[-1][1]
            # Keep the literal yaw and speed observations until initialization.
            # Anchoring the speed conditioner to the first OCR row would make
            # one bad low value poison every angle in this bootstrap window.
            self.startup_observations.append((t_s-duration, t_s, yaw, speed_mps))
            start = t_s-self.startup_window
            while self.startup_observations and self.startup_observations[0][1] <= start:
                self.startup_observations.popleft()
            weights = [max(0., row[1]-max(row[0], start)) for row in self.startup_observations]
            covered = sum(weights)
            self.last_observation_t = t_s
            if t_s-self.startup_first_t+1e-9 < self.startup_window or covered < .8*self.startup_window:
                self.last_result = VehicleTurn(
                    valid=False, raw_angle_deg=raw, source=source, status="warming_up",
                    measurement_kind="unavailable", uncertainty_deg=std,
                    note="方向盘运动估计启动观测中；保留原始值，尚不显示估计角",
                    yaw_rate_deg_s=yaw, speed_mps=speed_mps, filtered_speed_mps=filtered_speed,
                    wheelbase_m=self.wheelbase, steering_ratio=self.ratio)
                return self.last_result
            # Initialize speed from a time-weighted median of current/past
            # observations, not a rate-limited first-sample prior. From here
            # on the ordinary causal jump confirmation and slew limits apply.
            cumulative = 0.
            for speed, weight in sorted((row[3], weight) for row, weight in zip(self.startup_observations, weights)):
                cumulative += weight
                if cumulative >= .5*covered:
                    filtered_speed = speed
                    break
            self.speed_filter.value = filtered_speed
            self.speed_filter.previous_observed = filtered_speed
            self.speed_filter.t = t_s
            self.speed_filter.pending = None
            speed_limited = abs(filtered_speed-speed_mps) > self.speed_filter.jump
            observations = [(lo, hi, self.ratio*math.degrees(
                math.atan(self.wheelbase*math.radians(yaw_observed)/filtered_speed)))
                for lo, hi, yaw_observed, _ in self.startup_observations]
            filter_target = sum(weight*row[2] for weight, row in zip(weights, observations))/covered
            self.filter.prime(filter_target, t_s, observations)
            self.startup_observations.clear()
            primed, rejected = True, False
        resume_dt = frame_dt if kind == "estimated" and not self.last_result.valid else None
        if not primed:
            filter_target, rejected = self.filter.update(filter_raw, t_s, random_std, observation_dt,
                                                         observation_key, quality, resume_dt)
        rate = acceleration = math.nan
        constrained = False
        angle = filter_target
        if kind == "estimated":
            angle, constrained = self.trajectory.update(filter_target, t_s, resume_dt)
            rate, acceleration = self.trajectory.rate, self.trajectory.acceleration
            if not math.isfinite(angle):
                return self._empty("估计转角连续约束不可行，等待下一次可靠观测", source)
        self.last_observation_t = t_s
        if rejected:
            confidence *= .5
            std = max(std, abs(raw-angle))
            note += "；单帧突变待连续观测确认"
        if speed_limited:
            confidence *= .75
            note += "；观测车速跳变确认或平滑中"
        if constrained:
            note += "；估计角速度与角加速度约束中"
        direction = "straight" if abs(angle) <= self.straight_deg else "left" if angle > 0 else "right"
        self.last_result = VehicleTurn(
            valid=True, angle_deg=angle, raw_angle_deg=raw, direction=direction,
            confidence=float(np.clip(confidence, 0., 1.)), source=source,
            measurement_kind=kind, uncertainty_deg=std,
            status="filtered" if rejected else "stabilized" if speed_limited or constrained else "tracking",
            note=note, yaw_rate_deg_s=yaw, speed_mps=speed_mps,
            wheelbase_m=self.wheelbase, steering_ratio=self.ratio,
            filtered_speed_mps=filtered_speed, angle_rate_deg_s=rate,
            angle_acceleration_deg_s2=acceleration, filter_target_deg=filter_target)
        return self.last_result
