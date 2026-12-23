"""A steering-wheel recommendation derived from the predicted corridor.

The prediction's metre coordinates are treated as a local vehicle frame. Its
camera-ground origin approximates the rear axle, except for a marked lane
with a configured camera-to-axle distance. Pure Pursuit
and the steering ratio are low-slip reference models, not a measured wheel
angle or a vehicle actuator command.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from ..types import VehicleTurn
from .verge_confidence import _grade as evidence_grade, assess as assess_verge
from .steering_wheel import _BoundedAngleTrajectory, _positive, SteeringWheelEstimator


class CorridorSteeringEstimator:
    """Use the actual predicted centre points, with a faster return profile.

    Small straight-road corrections are zeroed before the bounded trajectory;
    the unmodified geometry angle remains available as raw_angle_deg.
    Missing geometry never falls back to visual-yaw
    inversion. A short missing interval is blank, then resumes with only the
    current frame's movement budget; a long one resets the reference.
    """
    SOURCE = "steering_wheel_corridor"

    def __init__(self, cfg, video_path=None, vehicle=None):
        # Also accept the former evaluator's (cfg, vehicle) call signature.
        if isinstance(video_path, dict) and vehicle is None:
            vehicle = video_path
        wheel = cfg.get("steering_wheel", {})
        self.options = wheel.get("corridor_control", {})
        o, vehicle = self.options, vehicle or {}
        self.enabled = bool(wheel.get("enabled", True)) and bool(o.get("enabled", True))
        self.single_verge_evidence_score = bool(o.get("single_verge_evidence_score", True))
        self.parameters_estimated = bool(wheel.get("parameters_estimated", False))

        def parameter(key):
            configured, measured = _positive(wheel.get(key)), _positive(vehicle.get(key))
            if self.parameters_estimated and math.isfinite(measured):
                return measured
            return configured if math.isfinite(configured) else measured

        back = _positive(vehicle.get("rear_axle_to_camera_m"))
        self.camera_offset = back if math.isfinite(back) else 0.
        self.wheelbase, self.ratio = parameter("wheelbase_m"), parameter("steering_ratio")
        if (self.parameters_estimated and math.isfinite(_positive(vehicle.get("wheelbase_m")))
                and math.isfinite(_positive(vehicle.get("steering_ratio")))):
            self.parameters_estimated = False
        self.lookahead_time = float(o.get("lookahead_time_s", 1.))
        self.min_lookahead = float(o.get("min_lookahead_m", 3.))
        self.max_lookahead = float(o.get("max_lookahead_m", 12.))
        self.min_speed = float(o.get("min_speed_mps", wheel.get("min_speed_mps", 2.)))
        self.min_confidence = float(o.get("min_confidence", .45))
        low = o.get("low_speed", {})
        self.low_enabled = bool(low.get("enabled", True))
        self.low_min_speed = float(low.get("min_speed_mps", .8))
        self.low_confidence = float(low.get("min_confidence", .65))
        self.low_max_uncertainty = float(low.get("max_uncertainty_deg", 20.))
        self.low_confirm = float(low.get("confirm_s", .12))
        self.low_window = float(low.get("window_s", .30))
        self.low_tau = float(low.get("tracking_tau_s", .25))
        self.low_speed_std = float(low.get("speed_std_mps", .14))
        self.max_gap = float(o.get("max_gap_s", wheel.get("max_gap_s", .35)))
        self.max_angle = float(o.get("max_abs_angle_deg", wheel.get("max_abs_angle_deg", 1080.)))
        self.tracking_tau = float(o.get("tracking_tau_s", .08))
        self.return_tau = float(o.get("return_tau_s", .05))
        self.turn_rate = float(o.get("turn_rate_limit_deg_s", 45.))
        self.turn_acceleration = float(o.get("turn_acceleration_limit_deg_s2", 180.))
        self.return_rate = float(o.get("return_rate_limit_deg_s", 120.))
        self.return_acceleration = float(o.get("return_acceleration_limit_deg_s2", 720.))
        self.guard_release = float(o.get("wiper_release_s", .25))
        self.straight_enter = float(o.get("straight_enter_deg", 10.))
        self.straight_exit = float(o.get("straight_exit_deg", 8.))
        self.straight_zero = bool(o.get("straight_zero_enabled", True))
        self.corroborate = bool(o.get("corroborated_bend", False))
        self.straight_confirm = float(o.get("straight_zero_confirm_s", .12))
        # Bend handling (see _fuse): the road preview cannot represent a bend that
        # leaves the camera's narrow view, so the measured turn takes over there.
        fusion = o.get("bend_fusion", {}) or {}
        self.fusion_enabled = bool(fusion.get("enabled", True))
        self.fusion_band = math.radians(float(fusion.get("band_deg", 4.)))
        self.fusion_hold = float(fusion.get("motion_hold_s", .4))
        self.fusion_window = float(fusion.get("motion_median_window_s", 0.))
        self.fusion_floor = float(fusion.get("turn_floor", 0.))
        self.release_window = float(fusion.get("release_window_s", 0.))
        self.release_ratio = float(fusion.get("release_ratio", .85))
        self.release_confirm = bool(fusion.get("release_confirm", True))
        self.release_guard = float(fusion.get("release_guard_s", 0.))
        self.release_persist = float(fusion.get("release_persist_s", 2.*self.release_window))
        self.return_median_window = float(o.get("return_median_window_s", 0.))
        self.release_gated = bool(o.get("return_requires_release", False))
        self.fusion_min_speed = float(fusion.get("min_speed_mps", 2.))
        self.fusion_half_width = float(fusion.get("band_half_width_m", 1.15))
        self.median_window = float(o.get("target_median_window_s", 0.))
        self.confidence_window = float(o.get("confidence_window_s", 0.))
        # Support of the displayed angle by the vehicle's own measured turn (see _motion_support).
        support = o.get("motion_support", {}) or {}
        self.support_enabled = bool(support.get("enabled", False))
        self.support_window = float(support.get("window_s", .3))
        self.support_agree = (float(support.get("agree_deg", 3.)), float(support.get("agree_share", .10)))
        self.support_disagree = (float(support.get("disagree_deg", 12.)), float(support.get("disagree_share", .40)))
        self.support_sigmas = float(support.get("noise_sigmas", 2.))
        self.support_guarded_max = float(support.get("guarded_max", .60))
        # Corridor line (see _line): the weights are those of the drawn corridor.
        anchor = (cfg.get("road_guidance", {}) or {}).get("vehicle_anchor", {}) or {}
        self.line_weight = (float(anchor.get("motion_weight", 0.))
                            if (o.get("corridor_line", {}) or {}).get("enabled", False) else 0.)
        self.line_full = float(anchor.get("motion_full_until_m", 12.))
        self.line_zero = float(anchor.get("motion_zero_at_m", 30.))
        self.start_confirm = bool(o.get("start_confirm", False))
        # Bend entry (see _entry): the mirror image of the release above.
        entry = o.get("entry", {}) or {}
        self.entry_enabled = bool(entry.get("enabled", False))
        self.entry_window = float(entry.get("window_s", .2))
        self.entry_guard = float(entry.get("guard_s", self.entry_window))
        self.entry_floor = float(entry.get("floor", .8))
        self.entry_median_window = float(entry.get("median_window_s", .2))
        self.entry_tau = float(entry.get("tau_s", .12))
        self.entry_rate = float(entry.get("rate_limit_deg_s", 75.))
        self.entry_acceleration = float(entry.get("acceleration_limit_deg_s2", 360.))
        self.view_half_angle = None      # set by the pipeline from the camera (radians)
        self.trajectory = _BoundedAngleTrajectory({"max_abs_angle_deg": self.max_angle})
        self.reset()

    def reset(self):
        self.trajectory.reset()
        self.previous_t = self.last_valid_t = None
        self.last_guard_t = None
        self.filtered_target = None
        self.direction = "straight"
        self.low_observations = deque()
        self.last_low_t = None
        self.last_result = VehicleTurn(source=self.SOURCE)
        self.input_source = None
        self.turn_target_active = None
        self.turn_target_sign = None
        self.turn_candidate = None
        self.targets = deque()
        self.paint_rise = deque(maxlen=3)
        self.small_since = self.small_seen = self.exit_since = self.exit_seen = None
        self.small_count = self.exit_count = self.small_side = 0
        self.small_last = self.exit_last = -math.inf
        self.road_targets = deque()
        self.scores = deque()
        self.motions = deque()
        self.last_motion = None
        self.observations = deque()
        self.releasing = self.measured_now = self.release_persistent = False
        self.steady = (0., 0.)
        self.unobserved_t = None
        self.entering = None

    def _measured(self, prediction, t_s):
        """Steering-wheel angle and curvature implied by the measured yaw rate and speed.

        Only a current observation counts (not a wiper/model bridge). The last
        one is kept for ``motion_hold_s`` so that a single unobserved frame in
        a bend does not drop the angle back to the view-limited road preview.
        """
        p = prediction
        if (p is not None and p.valid and p.source == "constant_speed_yaw"
                and p.motion_observation_status == "observed" and not p.wiper_guard_active
                and math.isfinite(p.yaw_rate_deg_s) and math.isfinite(p.speed_mps)
                and p.speed_mps > self.fusion_min_speed
                and math.isfinite(p.confidence) and p.confidence >= self.min_confidence):
            curvature = math.radians(p.yaw_rate_deg_s)/p.speed_mps
            if self.motions and t_s-self.motions[-1][0] > self.max_gap:
                self.motions.clear()
            self.motions.append((t_s, curvature))
            self.last_motion = t_s
        else:
            self.unobserved_t = t_s
        while self.motions and self.motions[0][0] < t_s-max(self.fusion_window, self.fusion_hold)-1e-9:
            self.motions.popleft()
        if self.motions and self.last_motion is not None and 0. <= t_s-self.last_motion <= self.fusion_hold:
            # The frame-to-frame yaw estimate alternates by several deg/s inside a
            # steady bend; the median of the recent observations is what is used.
            recent = [c for t, c in self.motions if t >= t_s-self.fusion_window-1e-9]
            curvature = float(np.median(recent)) if recent else self.motions[-1][1]
            # Leaving a bend, the long median keeps reporting the bend for half its
            # window after the vehicle has straightened. When the last quarter
            # second is clearly below it (or already turns the other way), the turn
            # is unwinding and the short window is used: slow to rise, quick to fall.
            self.releasing, self.measured_now = False, True
            self.steady = (self.ratio*math.degrees(math.atan(self.wheelbase*curvature)), curvature)
            self.release_persistent = False
            # Frames without a usable motion observation next to a sudden fall mean
            # the motion estimate is struggling (云E29729_1 frames 9141-9159: no
            # observation, 0 deg/s, no observation, -16 deg/s ...), not that the
            # vehicle has straightened. No release until it has been steady again.
            guarded = (self.unobserved_t is not None and t_s-self.unobserved_t <= self.release_guard)
            if self.release_window > 0. and not guarded:
                latest = [c for t, c in self.motions if t >= t_s-self.release_window-1e-9]
                if len(latest) >= 2:
                    short = float(np.median(latest))
                    if short*curvature < 0. or abs(short) < self.release_ratio*abs(curvature):
                        curvature, self.releasing = short, True
                        longer = [c for t, c in self.motions if t >= t_s-self.release_persist-1e-9]
                        middle = float(np.median(longer))
                        self.release_persistent = (len(longer) >= 2*len(latest)-1 and
                                                   (middle*self.steady[1] < 0. or abs(middle) < self.release_ratio*abs(self.steady[1])))
            return self.ratio*math.degrees(math.atan(self.wheelbase*curvature)), curvature
        self.releasing = False
        return None

    def _paint_entry(self, guidance, prediction, raw, t_s):
        """A rising, pavement-checked bend and current yaw must agree."""
        if not (self.entry_enabled and self.measured_now and self.last_motion == t_s
                and not self.releasing and prediction.motion_observation_age_s == 0.
                and guidance.vehicle_anchored and not guidance.pavement_unverified
                and guidance.observation_age_s == 0. and guidance.confidence >= self.low_confidence
                and self.straight_enter < abs(raw) <= self.max_angle
                and raw * prediction.yaw_rate_deg_s > 0.):
            self.paint_rise.clear()
            return False
        self.paint_rise.append((t_s, raw))
        if len(self.paint_rise) < 3:
            return False
        (first, a), (_, b), (_, c) = self.paint_rise
        return (0. < t_s-first <= self.entry_window and a*b > 0. and b*c > 0.
                and abs(a) < abs(b) < abs(c))

    def _entry(self, t_s):
        """Measured turn that is building up faster than the long median reports.

        Entering a bend whose road preview is still short or nearly straight,
        the 1 s motion median, the 0.5 s target median and the three-frame
        straight-zero confirmation each add delay, and the wheel stays at zero
        while the vehicle is already turning. When every motion observation of
        the last ``window_s`` (at least three, none missing nearby) has the same
        sign, their median is beyond the straight threshold and above the long
        median, the turn is established by the vehicle itself. Returns that
        short-window steering angle, or None. A single deviating frame, a
        struggling motion estimate or an unwinding turn never qualify.
        """
        if (not self.entry_enabled or self.entry_window <= 0. or not self.measured_now or self.releasing
                or self.last_motion != t_s):
            return None
        if self.unobserved_t is not None and t_s-self.unobserved_t <= self.entry_guard:
            return None
        latest = [c for t, c in self.motions if t >= t_s-self.entry_window-1e-9]
        if len(latest) < 3 or min(latest)*max(latest) <= 0.:
            return None
        short = float(np.median(latest))
        angle = self.ratio*math.degrees(math.atan(self.wheelbase*short))
        weakest = self.ratio*math.degrees(math.atan(self.wheelbase*min(latest, key=abs)))
        if (abs(angle) <= self.straight_enter or abs(weakest) <= self.straight_exit
                or short*self.steady[1] < 0. or abs(short) <= abs(self.steady[1])):
            return None
        return angle

    def _fuse(self, raw, lookahead, source, measured):
        """Blend the road-preview angle with the measured turn where the bend exceeds the view.

        A point at chord distance L on an arc of curvature k lies at bearing
        asin(k*L/2). When the arc the vehicle is actually driving puts that
        point outside the camera's horizontal view (minus the band's half
        width), the road reference inside the image is necessarily straighter
        than the bend and its angle is too small. The weight of the road
        preview falls linearly to zero over ``band_deg`` before that limit.
        Returns (angle, road weight).
        """
        if (not self.fusion_enabled or measured is None or self.view_half_angle is None
                or source not in ("visible_road_guidance", "wiper_road_guidance")
                or not math.isfinite(lookahead) or lookahead <= .5):
            return raw, 1.
        angle, curvature = measured
        bearing = math.asin(min(1., abs(curvature)*lookahead/2.))
        limit = self.view_half_angle-math.atan(self.fusion_half_width/lookahead)
        weight = float(np.clip((limit-bearing)/max(self.fusion_band, 1e-6), 0., 1.))
        fused = weight*raw+(1.-weight)*angle
        # Inside a bend the vehicle is demonstrably driving, a road preview far
        # below the measured turn would not get it round. The preview may ask
        # for more (anticipation) or for the opposite direction (S-bend), but
        # not for less than ``turn_floor`` of the turn in progress.
        # While the turn is unwinding the floor does not apply: the road ahead is
        # what the wheel should follow out of the bend.
        if (self.fusion_floor > 0. and not self.releasing and abs(angle) >= self.straight_enter
                and fused*angle >= 0. and abs(fused) < self.fusion_floor*abs(angle)):
            share = abs(fused)/max(self.fusion_floor*abs(angle), 1e-9)
            fused, weight = self.fusion_floor*angle, min(weight, share)
        return fused, weight

    def _line(self, raw, distance, source, measured):
        """Angle of the target taken on the line the drawn corridor follows.

        The drawn corridor leans the near part of the road path on the arc the
        vehicle is measurably driving and keeps the road geometry far ahead
        (road_guidance.vehicle_anchor.motion_*). The steering target used to lie
        on the bare road reference, whose direction wanders by a few degrees on
        a straight: the suggestion then showed a turn that the corridor on the
        screen did not. Pure pursuit is nearly linear in the lateral position
        of its target at a given distance, so the corridor's weights applied to
        the measured angle and the road angle give the angle of the target on
        the blended line. Motion-derived sources already are that arc.
        Returns (angle, share of the road geometry in it).
        """
        if (self.line_weight <= 0. or measured is None or not math.isfinite(distance)
                or source not in ("visible_road_guidance", "wiper_road_guidance")):
            return raw, 1.
        share = self.line_weight*float(np.clip((self.line_zero-distance)/max(self.line_zero-self.line_full, 1e-6), 0., 1.))
        return share*measured[0]+(1.-share)*raw, 1.-share

    def _road_only(self, value, t_s):
        """Median of the road target before the measured turn is blended in (None without the corridor line).

        Used for the pause after a change of direction: see the end of ``update``.
        """
        if self.line_weight <= 0.:
            return None
        if self.road_targets and t_s-self.road_targets[-1][0] > self.max_gap:
            self.road_targets.clear()
        self.road_targets.append((t_s, value))
        while self.road_targets and self.road_targets[0][0] < t_s-self.median_window-1e-9:
            self.road_targets.popleft()
        return float(np.median([v for _, v in self.road_targets]))

    def _median(self, value, t_s):
        """Short robust window on the target: one or two deviating frames cannot move the wheel."""
        if self.median_window <= 0.:
            return value
        if self.targets and t_s-self.targets[-1][0] > self.max_gap:
            self.targets.clear()
        self.targets.append((t_s, value))
        while self.targets and self.targets[0][0] < t_s-self.median_window-1e-9:
            self.targets.popleft()
        value = float(np.median([v for _, v in self.targets]))
        if self.return_median_window > 0.:
            # A target that is coming down is followed over a shorter window than
            # one that is going up: a spike cannot raise the wheel, but the wheel
            # is not held in the bend while the road ahead is already straight.
            latest = [v for t, v in self.targets if t >= t_s-self.return_median_window-1e-9]
            if len(latest) >= 2 and (self.releasing or not self.release_gated or not self.measured_now):
                short = float(np.median(latest))
                if short*value < 0. or abs(short) < abs(value):
                    value = short
        if self.entering is not None and self.entry_median_window > 0.:
            # Entering a bend the roles are reversed: the vehicle's own turn has
            # confirmed the rise, so the recent targets are followed.
            latest = [v for t, v in self.targets if t >= t_s-self.entry_median_window-1e-9]
            if len(latest) >= 2:
                short = float(np.median(latest))
                if short*self.entering > 0. and (short*value < 0. or abs(short) > abs(value)):
                    value = short
        return value

    def _confidence(self, score, t_s):
        """Confidence of the displayed angle: the evidence of the frames it was built from.

        The angle follows the median of the last targets through a filter. One frame with weak evidence
        neither moves it nor makes it unreliable, and one good frame does not make a poorly supported
        angle reliable: the middle evidence score of the same span is reported.
        """
        if self.confidence_window <= 0.:
            return score
        if self.scores and not 0. < t_s-self.scores[-1][0] <= self.max_gap:
            self.scores.clear()
        self.scores.append((t_s, score))
        while self.scores[0][0] < t_s-self.confidence_window-1e-9:
            self.scores.popleft()
        return float(np.median([value for _, value in self.scores]))

    def _observe(self, prediction, t_s):
        """Keep the motion observations of the last ``motion_support.window_s`` (see _motion_support)."""
        p = prediction
        if not self.support_enabled or self.support_window <= 0.:
            return
        if self.observations and not 0. < t_s-self.observations[-1][0] <= self.max_gap:
            self.observations.clear()
        if (p is not None and p.valid and p.source == "constant_speed_yaw"
                and p.motion_observation_status == "observed"
                and (not p.wiper_guard_active or self.support_guarded_max > 0.)
                and math.isfinite(p.yaw_rate_deg_s) and math.isfinite(p.speed_mps)
                and p.speed_mps > self.fusion_min_speed
                and math.isfinite(p.confidence) and p.confidence >= self.min_confidence):
            self.observations.append((t_s, math.radians(p.yaw_rate_deg_s)/p.speed_mps, bool(p.wiper_guard_active)))
        while self.observations and self.observations[0][0] < t_s-self.support_window-1e-9:
            self.observations.popleft()

    def _motion_support(self, angle, prediction, t_s):
        """Evidence that the displayed angle is the turn the vehicle is measurably making.

        The road evidence grades how well this frame's road target was observed. Where a bend leaves the
        camera's view, on the near part of the corridor line and on a corridor drawn from the measured
        motion, the displayed angle is the measured turn instead, and that grade says nothing about it:
        the low-confidence notice stayed on through most bends while the angle shown was the one being
        driven. The displayed angle is therefore also compared with the median measured turn of the last
        ``window_s``, on the 0.75 .. 0.30 scale of the road evidence: 0.75 within ``agree_deg`` (or
        ``agree_share`` of the angle, whichever is larger), 0.30 from ``disagree_deg`` (``disagree_share``)
        on. ``noise_sigmas`` times the noise of the measurement (yaw-rate deviation and speed
        quantisation, as a steering-wheel angle) counts as disagreement, and the score never exceeds the
        confidence of the motion observation itself.

        Only motion observed in the frames themselves counts, never a wiper or model bridge and never a
        held value: at least three observations in the window, one of them in this frame. One deviating
        value cannot move their median. An observation made while the wiper passes or during its recovery
        window is a measurement too, and the angle is not built from it (see _measured), so its agreement
        is independent; it counts, but a window containing one is limited to ``guarded_max``.
        Returns (score, measured angle, noise, limited) or None.
        """
        p = prediction
        yaw_std = getattr(p, "yaw_rate_std_deg_s", math.nan)
        if (len(self.observations) < 3 or self.observations[-1][0] != t_s
                or not math.isfinite(yaw_std) or yaw_std < 0.):
            return None
        z = self.wheelbase*float(np.median([curvature for _, curvature, _ in self.observations]))
        measured = self.ratio*math.degrees(math.atan(z))
        noise = math.hypot(self.ratio*self.wheelbase/p.speed_mps/(1.+z*z)*yaw_std,
                           self.ratio*math.degrees(abs(z)/p.speed_mps/(1.+z*z))*self.low_speed_std)
        size = max(abs(angle), abs(measured))
        score = min(p.confidence, evidence_grade(abs(angle-measured)+self.support_sigmas*noise,
                                                 max(self.support_agree[0], self.support_agree[1]*size),
                                                 max(self.support_disagree[0], self.support_disagree[1]*size)))
        limited = any(guarded for _, _, guarded in self.observations)
        if limited:
            score = min(score, self.support_guarded_max)
        return float(np.clip(score, 0., 1.)), measured, noise, limited

    def _empty(self, reason, vehicle_target=math.nan):
        self.turn_candidate = None
        self.small_since = self.small_seen = self.exit_since = self.exit_seen = None
        self.last_result = VehicleTurn(source=self.SOURCE, status="unavailable", note=reason,
                                       wheelbase_m=self.wheelbase, steering_ratio=self.ratio,
                                       corridor_source=self.input_source or "unavailable",
                                       vehicle_target_deg=vehicle_target)
        return self.last_result

    def _changeover_target(self, new, raw=None):
        """换向暂停帧里给车辆的滤波目标（R7-1）。暂停条件按显示角判断，而车辆跟的是滤波目标：滤波目标
        过零比显示角按限速降下来早约 0.7 s。对滤波目标套用同一个暂停条件，不成立就把它交给车辆；仍成立
        （滤波目标也还在旧方向上）时返回 NaN，车辆照旧保持上一条转向指令。"""
        f = self.filtered_target
        if f is None or not math.isfinite(f):
            return math.nan
        still_old = new*f < 0 and abs(f) > self.straight_exit
        if raw is not None:
            still_old = still_old and abs(f)-abs(raw) > self.straight_enter
        return math.nan if still_old else float(f)

    def _near_zero_evidence(self, p, g, raw, road_angle, t):
        """Two separate temporal tests. Holding an old corridor cannot start
        a bend or confirm an exit. Only the video clock advances these gates.
        """
        shown = self.trajectory.angle or 0.
        if not self.corroborate or not self.straight_zero:
            return False, False
        fresh = (g is not None and g.valid and g.source != 'wiper_road_guidance'
                 and not g.pavement_unverified and g.observation_age_s == 0.)
        observed = (p is not None and p.valid and p.source == 'constant_speed_yaw'
                    and p.motion_observation_status == 'observed' and p.motion_observation_age_s == 0.
                    and p.speed_source in SteeringWheelEstimator.OBSERVED_SPEED_SOURCES
                    and p.speed_mps > self.min_speed and p.confidence >= .65
                    and math.isfinite(p.yaw_rate_std_deg_s) and p.yaw_rate_std_deg_s >= 0.)
        yaw = p.yaw_rate_deg_s if observed else math.nan
        angle = (self.ratio*math.degrees(math.atan(self.wheelbase*math.radians(yaw)/p.speed_mps))
                 if math.isfinite(yaw) else math.nan)
        sign = 1 if raw > 0. else -1
        same = (observed and yaw*sign > max(.65, 2*p.yaw_rate_std_deg_s)
                and angle*sign >= 3. and abs(raw) >= 3.)
        # Guarded but actually observed motion can maintain an established
        # direction; a guarded observation can neither open nor reverse it.
        established = self.small_seen is not None and self.small_seen[1] == sign and t-self.small_seen[0] <= .25
        if same and (not p.wiper_guard_active or established):
            if self.small_since is None or self.small_side != sign or t-self.small_last > .14:
                self.small_since, self.small_count = t, 0
            self.small_side, self.small_last = sign, t
            self.small_count += 1
            if fresh and self.small_count >= 4 and t-self.small_since >= .30:
                self.small_seen = (t, sign)
        else:
            self.small_since, self.small_count = None, 0
        if self.small_seen and (raw*self.small_seen[1] < 2.5 or (observed and yaw*self.small_seen[1] < .35)):
            self.small_seen = None
        small = self.small_seen is not None and t-self.small_seen[0] <= .25
        # Near-zero *current* road target and current vehicle rotation both
        # have to persist. A yaw dropout or a mere change of source is not an exit.
        unwinding = (fresh and g.source == 'visible_road_guidance' and observed
                     and not p.wiper_guard_active and abs(yaw)+2*p.yaw_rate_std_deg_s < 1. and abs(angle)<4.
                     and abs(raw)<3. and abs(road_angle)<self.straight_exit)
        if unwinding:
            if self.exit_since is None or t-self.exit_last > .14:
                self.exit_since, self.exit_count = t, 0
            self.exit_last = t
            self.exit_count += 1
            if self.exit_count >= 3 and t-self.exit_since >= .11 and abs(shown) > 2.:
                self.exit_seen = t
        else:
            self.exit_since, self.exit_count = None, 0
        if abs(raw)>self.straight_exit or observed and abs(angle)>5.:
            self.exit_seen = None
        return small, self.exit_seen is not None and t-self.exit_seen <= .30

    def _condition_straight(self, raw, timestamp, guarded=False, small=False):
        """Suppress straight-road chatter without rewriting the observed angle.

        Once centred, demand three consistent observations before leaving the
        zero band. A sustained bend keeps its full gain; the existing bounded
        trajectory handles both entry and return instead of snapping a display.
        With ``start_confirm`` the same holds for a road target after a start, a
        jump in the video or an interruption: until the observations agree the
        result is None and no angle is shown, instead of taking the first frame
        at its word. A road target is the estimate of one frame; a motion
        prediction is only valid after several agreeing observations of its own
        and keeps the first-observation rule.
        """
        if not self.straight_zero:
            return raw
        size = abs(raw)
        sign = 1 if raw > 0 else -1
        if small and size >= 2.5 and self.small_seen[1] == sign:
            self.turn_target_active, self.turn_target_sign, self.turn_candidate = True, sign, None
            return raw
        if (self.turn_target_active is None and self.start_confirm
                and self.input_source in ("visible_road_guidance", "wiper_road_guidance", "visual_fork")):
            if size <= self.straight_enter:
                self.turn_target_active = False
            elif self.entering is not None and not guarded and raw*self.entering > 0.:
                self.turn_target_active, self.turn_target_sign, self.turn_candidate = True, sign, None
            else:
                if guarded:
                    self.turn_candidate = None
                elif self.turn_candidate is None or self.turn_candidate[0] != sign:
                    self.turn_candidate = (sign, timestamp, 1)
                else:
                    self.turn_candidate = (sign, self.turn_candidate[1], self.turn_candidate[2]+1)
                if (self.turn_candidate is None or self.turn_candidate[2] < 3
                        or timestamp-self.turn_candidate[1]+1e-9 < self.straight_confirm):
                    return None
                self.turn_target_active, self.turn_target_sign, self.turn_candidate = True, sign, None
        if self.turn_target_active is None:
            self.turn_target_active = size > self.straight_enter
            self.turn_target_sign = sign if self.turn_target_active else None
        if self.turn_target_active and self.turn_target_sign != sign:
            self.turn_target_active = False
            self.turn_candidate = None
        if size <= self.straight_exit:
            self.turn_target_active = False
            self.turn_target_sign = None
            self.turn_candidate = None
        elif not self.turn_target_active:
            if (self.entering is not None and not guarded and raw*self.entering > 0.):
                # The measured turn has already supplied the consistent observations.
                self.turn_target_active = True
                self.turn_target_sign = sign
                self.turn_candidate = None
            elif size <= self.straight_enter or guarded:
                self.turn_candidate = None
            else:
                if self.turn_candidate is None or self.turn_candidate[0] != sign:
                    self.turn_candidate = (sign, timestamp, 1)
                else:
                    self.turn_candidate = (sign, self.turn_candidate[1], self.turn_candidate[2]+1)
                if (self.turn_candidate[2] >= 3
                        and timestamp-self.turn_candidate[1]+1e-9 >= self.straight_confirm):
                    self.turn_target_active = True
                    self.turn_target_sign = sign
                    self.turn_candidate = None
        return raw if self.turn_target_active else 0.

    def _is_low_speed(self, prediction):
        return (prediction.speed_mps <= self.min_speed
                or math.isfinite(prediction.raw_speed_mps) and prediction.raw_speed_mps <= self.min_speed)

    def _target(self, prediction):
        if prediction is None or not prediction.valid:
            return None, "当前行驶走廊预测不可用"
        if not math.isfinite(prediction.speed_mps) or prediction.speed_mps <= 0:
            return None, "当前车速缺失或车辆静止，无法辨识建议转角"
        if (math.isinf(prediction.raw_speed_mps) or math.isfinite(prediction.raw_speed_mps)
                and prediction.raw_speed_mps <= self.low_min_speed):
            return None, "当前原始车速低于低速建议角范围，不能沿用平滑后的行驶速度"
        if self._is_low_speed(prediction) and (not self.low_enabled or prediction.speed_mps <= self.low_min_speed):
            return None, "当前车速低于低速建议转角的有效范围"
        if not math.isfinite(prediction.confidence) or prediction.confidence < self.min_confidence:
            return None, "走廊运动观测置信度不足"
        if prediction.polygon_ground is None:
            return None, "当前预测无有效行驶走廊带宽"
        polygon = np.asarray(prediction.polygon_ground, float)
        points = np.asarray(prediction.center_ground, float)
        if (polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3
                or not np.isfinite(polygon).all()
                or points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 2
                or not np.isfinite(points).all()):
            return None, "预测走廊几何无效"
        # A local path must start at the assumed control origin. Silently
        # subtracting an arbitrary origin would hide a missing calibration.
        if np.linalg.norm(points[0]) > .05:
            return None, "预测中心线原点与控制原点不一致"
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if lengths[-1] < .2:
            return None, "当前预测走廊长度不足"
        requested = float(np.clip(prediction.speed_mps*self.lookahead_time,
                                  self.min_lookahead, self.max_lookahead))
        distance = min(requested, float(lengths[-1]))
        unique = np.r_[True, np.diff(lengths) > 1e-9]
        x = float(np.interp(distance, lengths[unique], points[unique, 0]))
        y = float(np.interp(distance, lengths[unique], points[unique, 1]))
        squared_distance = x*x+y*y
        if x <= .05 or squared_distance < .04:
            return None, "预瞄目标不在车辆前方"
        curvature = 2.*y/squared_distance
        raw = self.ratio*math.degrees(math.atan(self.wheelbase*curvature))
        if not math.isfinite(raw) or abs(raw) > self.max_angle:
            return None, "走廊建议转角超出配置范围"
        return (raw, curvature, distance, x, y), ""

    def _low_speed_target(self, prediction, target, timestamp, low):
        """Admit low-speed geometry only with fresh, precise motion evidence.

        Yaw noise is amplified roughly by wheelbase/speed. Confidence alone
        cannot bound that amplification, so require a measured yaw deviation
        and include the speed quantisation term. Three contiguous samples
        establish a robust short window; a missing/rejected observation clears
        it and cannot refresh a former suggestion.
        """
        raw, curvature, *_ = target
        yaw_std = getattr(prediction, "yaw_rate_std_deg_s", math.nan)
        accepted = (prediction.source == "constant_speed_yaw"
                    and prediction.motion_observation_status == "observed"
                    and prediction.speed_source in SteeringWheelEstimator.OBSERVED_SPEED_SOURCES
                    and math.isfinite(yaw_std) and yaw_std >= 0.
                    and prediction.confidence >= self.low_confidence)
        if low and (not math.isfinite(prediction.raw_speed_mps)
                    or prediction.raw_speed_mps <= self.low_min_speed):
            self.low_observations.clear()
            return None, math.nan, "当前原始车速低于低速建议角范围，不能沿用平滑后的行驶速度"
        if not accepted:
            self.low_observations.clear()
            return None, math.nan, "低速建议角需要当前可靠运动、实测车速及有限运动不确定度"
        z = self.wheelbase*curvature
        yaw_term = self.ratio*self.wheelbase/prediction.speed_mps/(1.+z*z)*yaw_std
        speed_std = math.hypot(self.low_speed_std, abs(prediction.raw_speed_mps-prediction.speed_mps)) if low else self.low_speed_std
        speed_term = self.ratio*math.degrees(abs(z)/prediction.speed_mps/(1.+z*z))*speed_std
        random_std = math.hypot(yaw_term, speed_term)
        if not math.isfinite(random_std) or random_std > self.low_max_uncertainty:
            self.low_observations.clear()
            return None, random_std, "低速运动或车速不确定度放大，建议转角暂不可用"
        if (self.low_observations and timestamp-self.low_observations[-1][0] > self.max_gap):
            self.low_observations.clear()
        self.low_observations.append((timestamp, raw, random_std))
        while self.low_observations and self.low_observations[0][0] < timestamp-self.low_window-1e-9:
            self.low_observations.popleft()
        values = np.asarray([row[1] for row in self.low_observations])
        central = float(np.median(values))
        # MAD alone is zero for a three-vs-two alternating mode. The IQR also
        # detects those incompatible modes while retaining single-spike
        # resistance once the normal short window is populated.
        scatter = max(1.4826*float(np.median(np.abs(values-central))),
                      float(np.ptp(np.percentile(values, [25., 75.])))/1.349)
        observed_std = math.hypot(random_std, scatter)
        if observed_std > self.low_max_uncertainty and len(values) >= 4:
            # A real turn entry/exit is not constant over this window. Fit its
            # robust current trend before judging disagreement as noise. A
            # majority of pairwise slopes must agree, preventing alternating
            # high/low estimates from manufacturing a manoeuvre.
            times = np.asarray([row[0]-timestamp for row in self.low_observations])
            slopes = np.asarray([(values[j]-values[i])/(times[j]-times[i])
                for i in range(len(values)) for j in range(i+1, len(values))
                if times[j]-times[i] > 1e-9])
            slope = float(np.median(slopes)) if len(slopes) else 0.
            if (np.mean(slopes*slope > 0.) >= .8
                    and np.all(np.diff(values[-4:])*slope > 0.)):
                intercept = float(np.median(values-slope*times))
                residuals = values-(intercept+slope*times)
                trend_scatter = 1.4826*float(np.median(np.abs(residuals-np.median(residuals))))
                trend_std = math.hypot(random_std, trend_scatter)
                if trend_std <= self.low_max_uncertainty:
                    # Never extrapolate beyond the currently observed angle
                    # envelope. The downstream rate/acceleration profile still
                    # limits the displayed recommendation during a fast turn.
                    central = float(np.clip(intercept, np.min(values), np.max(values)))
                    scatter, observed_std = trend_scatter, trend_std
        if observed_std > self.low_max_uncertainty:
            return None, observed_std, "低速转角当前连续观测分歧过大，等待确认"
        uncertainty = math.hypot(observed_std, (.20 if self.parameters_estimated else .05)*central)
        if low and (len(values) < 3 or timestamp-self.low_observations[0][0]+1e-9 < self.low_confirm):
            return None, uncertainty, "低速建议转角正在确认连续观测"
        return central, uncertainty, ""

    def _direction(self, angle):
        if self.straight_zero:
            # The target latch already applies enter/exit hysteresis. During
            # a bounded entry or return, do not label a nonzero transition
            # "straight" merely because the displayed angle crosses 8..10°.
            if not self.turn_target_active and abs(angle) < .005:
                self.direction = "straight"
            elif self.turn_target_active and (abs(angle) < .005 or angle*self.turn_target_sign >= 0.):
                self.direction = "left" if self.turn_target_sign > 0 else "right"
            else:
                self.direction = "left" if angle > 0 else "right"
            return self.direction
        size = abs(angle)
        candidate = "left" if angle > 0 else "right"
        if size <= self.straight_exit:
            self.direction = "straight"
        elif size > self.straight_enter:
            self.direction = candidate
        elif self.direction not in ("straight", candidate):
            self.direction = "straight"
        return self.direction

    def update(self, prediction, t_s, guidance=None):
        if not math.isfinite(t_s):
            self.reset()
            return self._empty("帧时间无效")
        # Lost paint requires fresh confirmation. A late obstacle can also
        # invalidate any other band for this same exposure. Remember the veto
        # until a new frame so replaying the clear result cannot undo it.
        if (guidance is not None and not guidance.valid
                and (guidance.source == "painted_lane" or guidance.enabled and t_s == self.previous_t)):
            self.reset()
            self.previous_t = t_s
            self.input_source = guidance.source
            return self._empty(guidance.reason)
        # Paint and junction connectors may start beyond a near gap.
        # Check fresh support before the duplicate-clock shortcut so a
        # new veto cannot be hidden by a previously accepted angle.
        if (guidance is not None and guidance.enabled and guidance.valid
                and 0. <= guidance.speed_mps <= self.low_min_speed
                and not (guidance.source in ("visible_road_guidance", "painted_lane", "visual_fork")
                         and guidance.restart_path_verified and guidance.vehicle_anchored
                         and not guidance.pavement_unverified and guidance.observation_age_s == 0.
                         and math.isfinite(guidance.confidence) and guidance.confidence >= self.min_confidence)):
            self.reset()
            self.previous_t = t_s
            self.input_source = guidance.source
            return self._empty("车头至预瞄点的可通行路面待确认")
        dt = None
        if self.previous_t is not None:
            dt = t_s-self.previous_t
            if dt == 0:
                return self.last_result
            if dt < 0 or dt > self.max_gap:
                self.reset()
                dt = None
        self.previous_t = t_s
        self.releasing = self.measured_now = False      # set again by _measured for this frame
        self.entering = None
        if self.last_valid_t is not None and t_s-self.last_valid_t > self.max_gap:
            self.trajectory.reset()
            self.filtered_target = None
            self.direction = "straight"
            self.last_valid_t = None
            self.turn_target_active = None
            self.turn_target_sign = None
            self.turn_candidate = None
            self.targets.clear()
        if not self.enabled:
            return self._empty("走廊引导方向盘建议已关闭")
        if not math.isfinite(self.wheelbase) or not math.isfinite(self.ratio):
            return self._empty("缺少轴距或转向比，无法换算方向盘建议角")
        road_guided = guidance is not None and guidance.enabled
        source = guidance.source if road_guided else "motion_prediction"
        # All guidance branches below are observations of the same current
        # road corridor.  A marked lane is a stronger near-field observation,
        # while visible-road and motion-supported branches may extend it.  Do
        # not treat a branch change between these sources as a new start.  The
        # old list omitted ``painted_lane`` and consequently cleared the
        # already-confirmed bend whenever lane markings disappeared for one
        # analysis frame.
        supported_sources = ("painted_lane", "visual_fork", "visible_road_guidance",
                             "pavement_supported_motion_preview",
                             "wiper_road_guidance", "motion_trend_guidance")
        same_guidance_family = source in supported_sources and self.input_source in supported_sources
        if self.input_source is not None and source != self.input_source and not same_guidance_family:
            self.trajectory.reset()
            self.targets.clear()
            self.road_targets.clear()
            self.filtered_target = None
            self.last_valid_t = None
            self.low_observations.clear()
            self.scores.clear()
            self.turn_target_active = None
            self.turn_target_sign = None
            self.turn_candidate = None
        self.input_source = source
        paint_entry = False
        if source != "painted_lane":
            self.paint_rise.clear()
        road_only = None
        road_angle = math.nan
        if road_guided:
            if not guidance.valid:
                return self._empty(guidance.reason)
            x, y = guidance.target_x_m, guidance.target_y_m
            if (not math.isfinite(x) or not math.isfinite(y) or x <= .2
                    or not math.isfinite(guidance.speed_mps) or guidance.speed_mps < 0.):
                return self._empty("道路预瞄目标或车速无效")
            # Marking fits are in camera-ground coordinates. Pure pursuit starts at the rear axle.
            forward = x + self.camera_offset if source in ("painted_lane", "visual_fork") else x
            curvature = 2.*y/(forward*forward+y*y)
            raw = self.ratio*math.degrees(math.atan(self.wheelbase*curvature))
            road_angle = raw
            road_only = self._road_only(raw, t_s)
            measured = self._measured(prediction, t_s)
            self._observe(prediction, t_s)
            if self.releasing and self.release_confirm:
                # The yaw estimate itself drops out for a few frames now and then
                # (云E29729_1 frame 9144: 0 deg/s between -16 and -19 deg/s). A fall
                # of the measured turn counts as leaving the bend only when the road
                # ahead agrees (a road source), or when it has lasted twice the
                # release window (a motion-only source has no second opinion).
                steady = self.steady[0]
                if source in ("visible_road_guidance", "wiper_road_guidance"):
                    confirmed = raw*steady <= 0. or abs(raw) < self.release_ratio*abs(steady)
                else:
                    confirmed = self.release_persistent
                if not confirmed:
                    self.releasing, measured = False, self.steady
            raw, geometry_share = self._line(raw, x, source, measured)
            raw, road_weight = self._fuse(raw, guidance.lookahead_m, source, measured)
            if source == "painted_lane":
                paint_entry = self._paint_entry(guidance, prediction, raw, t_s)
            else:
                self.entering = self._entry(t_s)
            if self.entering is not None:
                # Only while the suggestion is behind the turn in progress, and
                # only when this frame's road target points the same way.
                shown = self.trajectory.angle if self.trajectory.angle is not None else 0.
                wanted = self.entry_floor*self.entering
                if raw*self.entering <= 0. or shown*self.entering >= wanted*self.entering:
                    self.entering = None
                elif abs(raw) < abs(wanted):
                    raw = wanted
            target = (raw, curvature, guidance.lookahead_m, x, y)
            reason = "" if abs(raw) <= self.max_angle else "道路建议角超出配置范围"
            if reason:
                target = None
        else:
            target, reason = self._target(prediction)
        if target is None:
            self.low_observations.clear()
            return self._empty(reason)
        raw, curvature, distance, x, y = target
        if not road_guided:
            road_weight = geometry_share = 1.
        observed = raw                       # this frame's target, kept for audit
        small, settled = self._near_zero_evidence(prediction, guidance if road_guided else None, raw, road_angle, t_s)
        if road_guided:
            raw = self._median(raw, t_s)
            if settled:
                raw = 0.
        low = guidance.speed_mps <= self.min_speed if road_guided else self._is_low_speed(prediction)
        if road_guided:
            low_target, uncertainty, low_reason = raw, math.nan, ""
        else:
            low_target, uncertainty, low_reason = self._low_speed_target(prediction, target, t_s, low)
        if low:
            if low_reason:
                return self._empty(low_reason)
            self.last_low_t = t_s
        else:
            uncertainty = math.nan
        if source == "wiper_road_guidance" or getattr(prediction, "wiper_guard_active", False):
            self.last_guard_t = t_s
        protected = (self.last_guard_t is not None and 0 <= t_s-self.last_guard_t <= self.guard_release)
        low_protected = (not road_guided and self.last_low_t is not None
                         and 0 <= t_s-self.last_low_t <= self.low_window)
        initialized = self.trajectory.angle is not None
        # Fresh road evidence can establish a bend even while optical flow is
        # recovering. Only transported road or guarded motion is not new turn
        # evidence; its short bridge must not manufacture an entry from zero.
        entry_guarded = protected and (not road_guided or source == "wiper_road_guidance")
        filter_raw = self._condition_straight(low_target if low else raw, t_s, entry_guarded, small and not low and not settled)
        if filter_raw is None:
            candidate = self.turn_candidate
            result = self._empty("起步、跳转或观测中断后，正在确认连续同向观测")
            self.turn_candidate = candidate
            return result
        returning = (not protected and not low_protected and initialized and abs(filter_raw) < abs(self.trajectory.angle)
                     and (filter_raw*self.trajectory.angle >= 0 or abs(filter_raw) <= self.straight_exit))
        # The quick return profile is for leaving a bend. Inside a bend the target
        # also dips for a few frames (a source change, a short road reference);
        # following those dips quickly is what made the wheel swing. With
        # ``release_gated`` the quick profile needs the measured turn to be
        # unwinding; otherwise a dip is followed like any other change.
        # Without a measured turn in this frame there is nothing to gate on: the
        # target coming down is then the only evidence, and it is followed quickly.
        quick = returning and (settled or self.releasing or not self.release_gated or not self.measured_now)
        entering = (self.entering is not None and not protected and not low_protected and not returning
                    and filter_raw*self.entering > 0.)
        tau = (max(self.tracking_tau, .16) if protected else self.return_tau if quick
               else min(self.tracking_tau, self.entry_tau) if entering else self.tracking_tau)
        # Reduce lag only. Do not change the measured target, median,
        # straight-ahead gate, slew limits or actuator range.
        if (paint_entry and not protected and not returning and not low
                and filter_raw*observed > 0. and abs(filter_raw) <= abs(observed)):
            tau = min(tau, self.entry_tau)
        if low_protected:
            tau = max(tau, self.low_tau)
        if self.filtered_target is None:
            self.filtered_target = filter_raw
        else:
            self.filtered_target += (1.-math.exp(-max(dt or 0., 0.)/max(tau, 1e-6)))*(filter_raw-self.filtered_target)
        rate_limit = self.return_rate if quick else max(self.turn_rate, self.entry_rate) if entering else self.turn_rate
        self.trajectory.rate_limit = max(rate_limit, abs(self.trajectory.rate))
        acceleration = (self.return_acceleration if quick else
                        max(self.turn_acceleration, self.entry_acceleration) if entering
                        else self.turn_acceleration)
        if self.entry_enabled and initialized and acceleration < self.trajectory.acceleration_limit:
            # A rate built up under a faster profile (quick return, bend entry)
            # cannot be stopped at the target with the slower one: the wheel
            # would swing past it. Keep the faster deceleration until it can.
            error, rate = self.filtered_target-self.trajectory.angle, self.trajectory.rate
            if rate*error <= 0. and abs(rate) > 1e-6 or rate*rate > 2.*acceleration*abs(error):
                acceleration = self.trajectory.acceleration_limit
        self.trajectory.acceleration_limit = acceleration
        # The cap may temporarily exceed the turn profile while decelerating
        # out of a faster return. The old rate must never be clipped instantly.
        resume_dt = dt if not self.last_result.valid else None
        angle, constrained = self.trajectory.update(self.filtered_target, t_s, resume_dt)
        if not math.isfinite(angle):
            self.filtered_target = None
            return self._empty("建议转角连续约束不可行")
        self.last_valid_t = t_s
        # Smoothness must not keep a stale turn marked usable after current
        # road observations require the opposite direction. Keep advancing
        # the bounded trajectory, but hide that conflicting intermediate angle.
        if road_guided and raw*angle < 0 and abs(raw) > self.straight_enter and abs(angle) > self.straight_exit:
            return self._empty("当前道路已换向，旧方向建议暂停，等待平稳收敛", self._changeover_target(raw))
        # On the corridor line the target leans on the turn being driven and changes side later than the
        # road ahead does. An angle still coming down from the old turn (well above its target) is not
        # shown either once the road itself asks for the other side, as before the corridor line.
        if (road_only is not None and road_only*angle < 0 and abs(road_only) > self.straight_enter
                and abs(angle) > self.straight_exit and abs(angle)-abs(raw) > self.straight_enter):
            return self._empty("当前道路已换向，旧方向建议暂停，等待平稳收敛", self._changeover_target(road_only, raw))
        note = ("依据本帧路面约束道路走廊预瞄点计算方向盘建议；近车不可见段不外推"
                if road_guided else "依据预测行驶走廊预瞄曲率计算方向盘建议转角；相机地面原点近似控制原点")
        if self.parameters_estimated:
            note += "；家用车参考参数，未经本车标定"
        if protected:
            note += "；雨刷遮挡或恢复期平稳跟踪"
        gentle = bool(small and self.turn_target_active and abs(observed) <= self.straight_enter and angle*observed > 0.)
        if gentle:
            note += "；同向运动持续，轻弯不归零"
        if settled:
            note += "；当前道路与运动连续支持回正"
        if self.straight_zero and not self.turn_target_active:
            note += "；直行零位抑制，原始建议角另存"
        if low and not road_guided:
            note += "；低速当前观测确认与稳健曲率滤波；不确定度为模型估计"
        if getattr(prediction, "speed_conditioned", False):
            note += "；观测车速稳定处理中"
        if road_weight < .5:
            note += "；弯道超出相机视野，按实测转向曲率"
        if entering:
            note += "；实测转向已建立，入弯加快跟随"
        if returning:
            note += "；出弯回正"
        elif constrained:
            note += "；连续转动约束中"
        confidence = guidance.confidence if road_guided else prediction.confidence
        confidence_reason = ""
        if (self.single_verge_evidence_score and road_guided and source == "visible_road_guidance"
                and guidance.verge_evidence is not None):
            confidence, confidence_reason, details = assess_verge(guidance, self.wheelbase, self.ratio, road_weight,
                                                                 geometry_share)
            note += f"；单侧路缘证据分 {confidence:.2f}（非概率），限制项：{confidence_reason}；{details}"
        road_evidence = evidence = float(np.clip(confidence, 0., 1.))
        support = self._motion_support(angle, prediction, t_s) if road_guided else None
        if support is not None and support[0] > road_evidence:
            # Either kind of evidence is enough: a well observed road target, or a measured turn that
            # agrees with the angle shown. The limiting factor of the road evidence stays on record.
            evidence = support[0]
            limited = f"；含雨刷经过或恢复期内的观测，上限 {self.support_guarded_max:.2f}" if support[3] else ""
            note += (f"；实测转向印证分 {evidence:.2f}（非概率，道路证据分 {road_evidence:.2f}）：显示角与近"
                     f"{self.support_window:g}秒实测转向 {support[1]:+.1f}° 相差 {abs(angle-support[1]):.1f}°，"
                     f"测量噪声约 {support[2]:.1f}°{limited}")
        self.last_result = VehicleTurn(
            valid=True, angle_deg=angle, direction=self._direction(angle), gentle_bend=gentle,
            confidence=self._confidence(evidence, t_s), confidence_reason=confidence_reason,
            evidence_score=evidence, road_evidence_score=road_evidence,
            motion_support_score=math.nan if support is None else support[0], source=self.SOURCE,
            measurement_kind="suggested", raw_angle_deg=observed, uncertainty_deg=uncertainty,
            status=("straight_zero" if self.straight_zero and not self.turn_target_active and abs(angle) < .005 else
                    "low_speed_tracking" if low else "occlusion_guarded" if protected else
                    "returning" if returning else "stabilized" if constrained else "tracking"),
            note=note, preview_bearing_deg=math.degrees(math.atan2(y, x)),
            yaw_rate_deg_s=math.nan if road_guided else prediction.yaw_rate_deg_s,
            speed_mps=guidance.speed_mps if road_guided else prediction.speed_mps,
            filtered_speed_mps=guidance.speed_mps if road_guided else prediction.speed_mps,
            wheelbase_m=self.wheelbase, steering_ratio=self.ratio,
            filter_target_deg=self.filtered_target, angle_rate_deg_s=self.trajectory.rate,
            angle_acceleration_deg_s2=self.trajectory.acceleration,
            corridor_curvature_1pm=curvature, corridor_lookahead_m=distance, road_preview_weight=road_weight,
            corridor_target_x_m=x, corridor_target_y_m=y, corridor_source=source)
        return self.last_result
