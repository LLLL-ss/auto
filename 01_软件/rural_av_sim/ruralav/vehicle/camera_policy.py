"""Headless camera safety policy. All methods run under the owning link's lock.

Only the adapter validates its protocol, source and feedback lifetime. This
policy operates on the same visual evidence for every camera. A later status
can veto motion, never create a new visual observation or release a stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..planning.advisory import SignalRestart, can_approach_stop, stop_approach
from ..planning.camera_decision import MAX_CAMERA_AGE_S
from .controller import DriveTarget, VehicleController
from .mapping import MOVING_MODES, STOPPED_KMH, recorded_speed_kmh

BRAKE_SPEED_KMH = 16.
START_SIGNAL_HOLD = "起步信号待确认，等待当前画面确认绿灯或人工接管"


@dataclass(frozen=True)
class CameraFeedback:
    """Validated own-vehicle measurement or a veto from the transport adapter."""
    speed_kmh: float | None = None
    source: str | None = None
    valid_until: float | None = None
    veto: str = ""
    observed_at: float | None = None


def _start_speed_kmh(result):
    from ..planning.steering_wheel import SteeringWheelEstimator
    speed = recorded_speed_kmh(result)
    source = getattr(result.prediction, 'speed_source', None)
    if source in SteeringWheelEstimator.OBSERVED_SPEED_SOURCES and 0. <= speed < math.inf:
        return speed
    return math.nan


class CameraPolicy:
    def __init__(self, cfg: dict, controller: VehicleController, camera_control: bool):
        self.controller = controller
        self.camera_control = camera_control
        self._outage = False
        signal = cfg.get('advisory', {}).get('signal') or {}
        self._signal_limits = dict(moving=float(signal.get('moving_speed_mps', .8)),
                                   reaction=float(signal.get('reaction_s', 1.)),
                                   decel=float(signal.get('comfort_decel_mps2', 2.5)),
                                   signal_near=float(signal.get('stop_within_m', 25.)))
        self._rolling_only = False
        self._restart_blocked = False
        self._obstacle_stop = False
        self._occupied = False
        self._clear_exposure = None
        self._unverified_rolling_frame = False
        self._crosswalk_only = False
        self._visible_limit_kmh = math.inf
        self._passage_feedback = False
        self._approach_signal = None
        self.approach = None
        self._awaiting_green_start = False
        self._restart = SignalRestart(int(cfg.get('advisory', {}).get('release_frames', 8)))
        self._latest_exposure = -math.inf
        self._stop_exposure = -math.inf  # 最近一次映射为停车的相机曝光，独立于后续的路面确认

    @property
    def start_signal_pending(self):
        return self._restart.pending

    @property
    def amber_clear_frames(self):
        amber = self._restart.amber
        return amber.count if amber.last is not None else None

    @property
    def rolling_only(self):
        return self._rolling_only

    def interrupt(self):
        """Account for a veto between exposures, including during gear preparation."""
        self._clear_exposure = None
        if self._occupied and self.controller.engaged:
            self._obstacle_stop = True
        if self._approach_signal is not None:
            self._restart.require_green()
            self._approach_signal = self.approach = None

    def superseded_cruise(self, result, target, current, now):
        """Ignore an older all-clear without refreshing the newer caution's deadline."""
        stamp = getattr(result, 'lane_capture_time', None)
        signal = getattr(result, 'signal', None)
        return (target.mode == 'cruise' and current.mode in ('slow', 'coast')
                and self.controller.motion == 'rolling' and not self.controller.stopping(now)
                and current.valid_until is not None and now <= current.valid_until
                and type(stamp) in (float, int) and 0. <= now - stamp <= MAX_CAMERA_AGE_S
                and stamp <= self._latest_exposure
                and getattr(signal, 'state', 'none') == getattr(signal, 'raw_state', 'none') == 'none'
                and not getattr(getattr(result.advisory, 'decision', None), 'constraints', ())
                and not getattr(result.road_guidance, 'restart_path_blocked', False))

    def evaluate(self, result, target, now, *, fresh, outage, feedback):
        self._outage = outage
        captured = getattr(result, "lane_capture_time", None)
        current_exposure = type(captured) in (int, float) and 0. <= now - captured <= MAX_CAMERA_AGE_S
        if current_exposure and target.mode not in MOVING_MODES:
            self._stop_exposure = max(self._stop_exposure, captured)
        if target.mode in MOVING_MODES and (self.camera_control or captured is not None):
            target = self._camera_target(result, target, now)
        speed_kmh = feedback_source = None
        if target.mode in MOVING_MODES and feedback is not None:
            if feedback.veto:
                target = DriveTarget('hold', None, feedback.veto)
            elif (target.valid_until is None or feedback.valid_until is None
                  or not now <= feedback.valid_until or feedback.speed_kmh is None
                  or not 0. <= feedback.speed_kmh < math.inf or not feedback.source):
                target = DriveTarget('hold', None, '车辆反馈缺失或过期')
            elif feedback.speed_kmh >= BRAKE_SPEED_KMH:
                target = DriveTarget('hold', None, '实测车速限速制动')
            else:
                target = replace(target, valid_until=min(target.valid_until, feedback.valid_until))
                speed_kmh, feedback_source = feedback.speed_kmh, feedback.source
        self.approach = None
        was_approaching = self._approach_signal is not None
        self._approach_signal = None
        self._crosswalk_only = False
        limit = getattr(getattr(result.advisory, 'decision', None), 'visible_braking_speed_mps', None)
        self._visible_limit_kmh = (3.6*limit if limit is not None and 0. <= limit < math.inf else math.inf)
        self._restart_blocked = bool(getattr(result.road_guidance, 'restart_path_blocked', False))
        self._unverified_rolling_frame = (speed_kmh is not None and recorded_speed_kmh(result) >= STOPPED_KMH
                                          and not getattr(result.road_guidance, 'restart_path_verified', False))
        decision = getattr(result.advisory, 'decision', None)
        guide = result.road_guidance
        signal = getattr(result, 'signal', None)
        # Use the speed error only on a fresh, independently measured roll
        # after the detector has cleared. A dial, a new start, an unresolved
        # contact or any other restriction keeps the original pedal bound.
        self._passage_feedback = bool(
            target.mode == 'slow' and self.camera_control and current_exposure and fresh and not outage
            and getattr(decision, 'constraints', ()) == ('passage',) and decision.initial_state == 'CRUISE'
            and self.controller.motion == 'rolling' and not self.controller.stopping(now)
            and not self._restart.pending and not was_approaching and not self._obstacle_stop
            and guide is not None and guide.enabled and guide.valid and guide.vehicle_anchored
            and guide.restart_path_verified and not self._restart_blocked and not guide.pavement_unverified
            and guide.observation_age_s == 0. and result.calibrated
            and signal is not None and signal.enabled and signal.state == signal.raw_state == 'none'
            and signal.stop is None and not signal.turning
            and speed_kmh is not None and feedback_source == getattr(result.prediction, 'speed_source', None)
            and feedback_source not in ('live_operator', 'osd_csv', 'osd_csv_causal', 'constant_assumption')
            and feedback.observed_at is not None and 0. <= now-feedback.observed_at <= MAX_CAMERA_AGE_S
            and 0. <= _start_speed_kmh(result) < math.inf and 0. < self._visible_limit_kmh <= 3.6)
        if self._passage_feedback:
            speed_kmh = max(speed_kmh, recorded_speed_kmh(result))
        if target.mode in MOVING_MODES and target.valid_until is not None:
            target = self._camera_speed_target(result, target, speed_kmh, feedback_source)
        if target.mode in MOVING_MODES and 'approaching_hazard' in getattr(decision, 'constraints', ()):
            # A tentative track can reduce throttle only. Never let SLOW
            # request a new start while the candidate is unresolved.
            if self.controller.motion == 'rolling' and not self.controller.stopping(now):
                target = replace(target, mode='coast', reason=result.advisory.reason)
            else:
                target = DriveTarget('hold', None, '起步等待通道内路面目标复核')
        target = self._guard_rolling_only(result, target, speed_kmh)
        # A new frame ID can refer to another analysis of the same exposure.
        # It can still veto motion but cannot undo a more recent signal stop.
        if self.camera_control or captured is not None:
            if current_exposure:
                fresh = fresh and captured > self._latest_exposure
                self._latest_exposure = max(self._latest_exposure, captured)
            else:
                fresh = False
        target = self._guard_start_signal(result, target, was_approaching, now, fresh)
        return self._guard_obstacle_restart(result, target, now, fresh, feedback)

    def _guard_obstacle_restart(self, result, target, now, fresh, feedback):
        """A disappearing close detection cannot release a path stop on its first miss."""
        c = self.controller
        decision = getattr(result.advisory, 'decision', None)
        occupied = 'occupied_near_path' in getattr(decision, 'constraints', ())
        stamp = getattr(result, 'lane_capture_time', None)
        if c.motion == 'rolling' and self._clear_exposure is not None:
            # START actually went out. Gear / steering preparation alone is insufficient.
            self._obstacle_stop = False
            self._clear_exposure = None
        if not c.engaged or not (self.camera_control or stamp is not None):
            self._clear_exposure = None
            return target
        # A later feedback veto or watchdog may stop the car on the same
        # occupied exposure. Observe the transition before replacing it.
        if ((occupied or self._occupied) and (target.mode not in MOVING_MODES
                                              or c.motion != 'rolling' or c.stopping(now))):
            self._obstacle_stop = True
        if fresh or occupied:
            self._occupied = occupied
        if not self._obstacle_stop:
            return target
        if target.mode not in MOVING_MODES:
            self._clear_exposure = None
            return target
        guide = result.road_guidance
        after = c.last_brake_at
        # A newer status message for a repeated speed sample is not new evidence.
        # Without a separate adapter require a measured speed on this exposure.
        if feedback is not None:
            measured = (feedback.observed_at is not None and after < feedback.observed_at <= now
                        and feedback.source == getattr(result.prediction, 'speed_source', None))
        else:
            measured = (math.isfinite(_start_speed_kmh(result)) and result.prediction.speed_source in
                        ('sensor', 'vehicle_sensor', 'can', 'canbus', 'gnss', 'measured'))
        if (not occupied and fresh and not self._outage and measured and stamp > after
                and c.motion in ('braked', 'estop') and not c.stopping(now)
                and getattr(guide, 'restart_path_verified', False) and not self._restart_blocked
                and guide.vehicle_anchored and not self._rolling_only):
            previous, self._clear_exposure = self._clear_exposure, stamp
            if previous is not None and after < previous and 0. < stamp - previous <= MAX_CAMERA_AGE_S:
                return target
        else:
            self._clear_exposure = None
        return DriveTarget('hold', None, '近处占道停车后，等待制动后测速和连续两帧可通行路面')

    def _camera_target(self, result, target, now):
        """Use the timestamp of the evidence, even when the UI carries a band forward."""
        from ..planning.corridor_steering import CorridorSteeringEstimator
        captured = getattr(result, 'lane_capture_time', None)
        guidance = getattr(result, 'road_guidance', None)
        # Telemetry can establish standstill but cannot supply a path for
        # starting. A steering sample alone may outlive a lost corridor.
        if guidance is None and getattr(result.prediction, "raw_speed_mps", None) == 0.:
            return DriveTarget('hold', None, '起步等待本帧视觉走廊')
        # A turn computed before a road or speed dropout may still look
        # valid. Releasing a brake requires both inputs on this exposure.
        if self.controller.engaged and self.controller.motion in ('braked', 'estop'):
            if not getattr(guidance, 'enabled', False):
                return DriveTarget('hold', None, '起步等待本帧视觉走廊')
            if not math.isfinite(_start_speed_kmh(result)):
                return DriveTarget('hold', None, '起步等待本帧有效车速')
        age = getattr(guidance, 'observation_age_s', 0.)
        turn = getattr(result, 'steering_wheel_turn', None)
        # steer_basis accepts the current filtered changeover target even
        # when the display is waiting for the old angle to cross zero.
        if (not isinstance(captured, (float, int)) or not isinstance(age, (float, int))
                or not 0. <= age <= MAX_CAMERA_AGE_S or not 0. <= now - captured <= MAX_CAMERA_AGE_S - age
                or getattr(turn, 'source', None) != CorridorSteeringEstimator.SOURCE
                or target.steer_units is None or not math.isfinite(target.steer_units)
                or (guidance is not None and not guidance.valid)):
            return DriveTarget('hold', None, '等待新鲜视觉转向建议')
        # A result can arrive during the send or just after it. Its image
        # may still predate the brake even if it meets the normal age limit.
        observed = captured - age
        if self.controller.stopping(now) or observed <= self.controller.last_rolling_brake_at:
            return DriveTarget('hold', None, '等待制动指令发出后的新画面')
        # 换了帧号的旧曝光仍可要求急停，但不能在制动指令发出前撤销停车建议。
        if captured <= self._stop_exposure:
            return DriveTarget('hold', None, '停车后等待新的相机画面')
        if captured <= self._latest_exposure:
            return DriveTarget('hold', None, '相机曝光重复或乱序，等待新画面')
        if (getattr(guidance, 'restart_path_blocked', False)
                and (self.controller.motion != 'rolling' or recorded_speed_kmh(result) < STOPPED_KMH)):
            return DriveTarget('hold', None, '停车后等待本帧近处路面确认')
        return replace(target, valid_until=observed + MAX_CAMERA_AGE_S)

    def _camera_speed_target(self, result, target, speed_kmh, feedback_source):
        """Apply the same stop envelope to new feedback without promoting a WAIT or STOP."""
        if speed_kmh is not None and self._restart_needs_road(speed_kmh):
            return DriveTarget('hold', None, '停车后等待本帧近处路面确认')
        signal = getattr(result, 'signal', None)
        stop = getattr(signal, 'stop', None)
        if (result.advisory.state == 'SLOW' and not getattr(result.advisory, 'crosswalk_only', False)
                and getattr(signal, 'state', None) in ('red', 'yellow')
                and (getattr(stop, 'kind', None) in ('stop_line', 'crosswalk', 'lead_vehicle')
                     or getattr(stop, 'approach', False))):
            # A setpoint, recording or throttle estimate is not live vehicle
            # feedback. Only a matched speed adapter supplies speed_kmh.
            if speed_kmh is None or getattr(result.prediction, 'speed_source', None) != feedback_source:
                return DriveTarget('hold', None, '红黄灯前缺少实测车速，停车等待')
            guide = result.road_guidance
            verified = (result.calibrated and guide is not None and guide.valid and guide.vehicle_anchored
                        and guide.polygon_ground is not None and not guide.pavement_unverified
                        and guide.observation_age_s == 0.)
            speeds = (recorded_speed_kmh(result), speed_kmh)
            bounds = [stop_approach(signal, speed/3.6, verified_path=verified, **self._signal_limits)
                      for speed in speeds]
            if self.controller.motion != 'rolling' or None in bounds:
                return DriveTarget('hold', None, '红黄灯前缓行条件不足，停车等待')
            self._approach_signal = signal
            self.approach = min(bounds, key=lambda b: b.remaining_m)
            # Rolling permission and the pedal command are separate. The
            # deadline-bound command below applies both speed limits once.
            mode = 'coast' if target.mode == 'coast' or any(b.coast_only for b in bounds) else 'slow'
            return self.limit_throttle(replace(target, mode=mode, reason=result.advisory.reason), max(speeds))
        if speed_kmh is None:
            # The on-frame reading can restrict propulsion without becoming
            # an independent speed adapter or authorising a signal restart.
            return self._limit_visible_drive(target, _start_speed_kmh(result))
        # A matched chassis speed can only limit the target. A zebra
        # alone can limit gas, but never substitutes for the stop-bar checks.
        zebra = target.mode == 'slow' and getattr(result.advisory, 'crosswalk', False)
        self._crosswalk_only = zebra and getattr(result.advisory, 'crosswalk_only', False)
        floor = 219 if zebra and not self._crosswalk_only else 0
        return self.limit_throttle(replace(target, reason=result.advisory.reason, throttle_floor=floor), speed_kmh)

    def _limit_visible_drive(self, target, speed_kmh):
        limit = self._visible_limit_kmh
        if target.mode not in ('cruise', 'slow') or target.valid_until is None or not math.isfinite(limit):
            return target
        if not 0. <= speed_kmh < limit:
            return replace(target, mode='coast', reason='按近处可见路面预留制动距离')
        # Bound pedal travel from the first command after START. In a short
        # span, waiting for half the limit can consume the entire budget
        # before the next speed sample. Subsequent feedback only tightens it.
        demand = self.controller.throttle_for[target.mode]
        available = min(1., 2.*(1.-speed_kmh/limit), limit / (9. if target.mode == 'slow' else 12.))
        if self._passage_feedback and target.mode == 'slow':
            # Bound the proportional correction to a quarter of the crawl
            # request. Taper before the cap, without integrating lost travel
            # or changing the retained speed limit or the exposure deadline.
            fraction = speed_kmh / limit
            available = min(available*1.25, limit/9.*max(0., 1.5-1.6*fraction))
        if available < 1.:
            floor = self.controller.released - int((self.controller.released-demand)*available)
            if floor >= self.controller.released:
                return replace(target, mode='coast', reason='可见距离不足以继续给油')
            return replace(target, throttle_floor=max(target.throttle_floor, floor))
        return target

    def limit_throttle(self, target, speed_kmh):
        """A speed update can reduce drive on this exposure, never restore it."""
        target = self._limit_visible_drive(target, speed_kmh)
        if target.mode not in ('cruise', 'slow') or target.valid_until is None:
            return target
        if self._approach_signal is not None:
            bound = stop_approach(self._approach_signal, speed_kmh/3.6, verified_path=True,
                                  **self._signal_limits)
            if bound is None:
                return DriveTarget('hold', None, '红黄灯前缓行条件不足，停车等待')
            cap = 3.6*min(bound.throttle_limit_mps, self.approach.throttle_limit_mps)
            if bound.coast_only or speed_kmh >= cap:
                return replace(target, mode='coast')
            if cap < 5.5:
                # Fade the pedal as the remaining distance becomes binding.
                # Preserve any stricter near-field or earlier chassis limit.
                release = self.controller.released
                demand = self.controller.throttle_for[target.mode]
                floor = release - int((release-demand)*min(1., 2.*(1.-speed_kmh/cap)))
                if floor >= release:
                    return replace(target, mode='coast')
                return replace(target, throttle_floor=max(target.throttle_floor, floor))
            return target
        if self._crosswalk_only and speed_kmh < 11.:
            floor = round(max(204., min(233., 219. + 3.*(speed_kmh-7.))))
            return replace(target, throttle_floor=max(target.throttle_floor, floor))
        if speed_kmh >= (9. if target.mode == 'slow' else 12.):
            return replace(target, mode='coast', reason='实测车速限速')
        return target

    def _restart_needs_road(self, speed_kmh):
        # A post-brake image may have used the last rolling speed. A halt
        # reported before or after analysis must veto the same pending start.
        # 'rolling' describes commands, not motion. A live standstill may
        # arrive before the next exposure or even before its analysis ends.
        return speed_kmh < STOPPED_KMH and (
            self._restart_blocked or (self._unverified_rolling_frame
                                      and self.controller.motion in ('braked', 'estop')))

    def _guard_rolling_only(self, result, target, speed_kmh):
        """A held display corridor may bridge a short gap, never authorize a restart."""
        guidance = getattr(result, 'road_guidance', None)
        self._rolling_only = bool(target.valid_until is not None and guidance is not None and
                                  (guidance.pavement_unverified or guidance.observation_age_s > 0.))
        if not self._rolling_only:
            return target
        c = self.controller
        braking = c._pending is not None and c._pending.command.kind in ('brake', 'estop')
        # Initial gear and motion are unknown until the mandatory brake was
        # sent. Check again before issuing a command, including during setup.
        stopped = (c.motion in ('braked', 'estop') or (c.motion != 'rolling' and c.gear == 'D')
                   or recorded_speed_kmh(result) < STOPPED_KMH
                   or (speed_kmh is not None and speed_kmh < STOPPED_KMH))
        if stopped or braking:
            return DriveTarget('hold', None, '起步等待本帧路面确认')
        return target

    def feedback_veto(self, speed_kmh):
        # Between images the chassis can veto an already verified approach.
        # Feedback alone must never refresh the exposure or permit a start.
        if not 0. <= speed_kmh < math.inf:
            return '车辆反馈缺失或过期'
        if speed_kmh >= BRAKE_SPEED_KMH:
            return '实测车速限速制动'
        if self._rolling_only and speed_kmh < STOPPED_KMH:
            return '起步等待本帧路面确认'
        if self._restart_needs_road(speed_kmh):
            return '停车后等待本帧近处路面确认'
        if self._approach_signal is not None and not can_approach_stop(
                self._approach_signal, speed_kmh/3.6, verified_path=True, **self._signal_limits):
            return '红黄灯前缓行条件不足，停车等待'
        return ''

    def _review_conditions(self, result, target, now, fresh, first):
        c = self.controller
        captured = getattr(result, 'lane_capture_time', None)
        guide = getattr(result, 'road_guidance', None)
        speed = _start_speed_kmh(result)
        if c.remote or c.estop_latched or target.mode == 'estop':
            return dict(review=False, stationary=False, clear=False, allow_amber=False)
        current = (self.camera_control and fresh and not self._outage and not c.link_down
                   and math.isfinite(speed) and type(captured) in (float, int)
                   and 0. <= now - captured <= MAX_CAMERA_AGE_S)
        post_brake = current and captured > c.last_rolling_brake_at
        verified = (post_brake and guide is not None and guide.enabled and guide.valid and guide.vehicle_anchored
                    and guide.restart_path_verified and not guide.restart_path_blocked
                    and not guide.pavement_unverified and guide.observation_age_s == 0.)
        ready = verified and c.motion in ('unknown', 'braked') and not c.stopping(now)
        signal = getattr(result, 'signal', None)
        # A stop-colour vote can arrive after the camera has measured
        # standstill but before the controller finishes a pending restart.
        # Remember a weak, unresolved candidate in that interval. Release
        # still requires subsequent verified frames with the brake applied.
        candidate_at_rest = (first and verified and 0. <= speed <= .03 * 3.6
                             and (getattr(signal, 'unresolved_amber', False)
                                  or getattr(signal, 'amber_panel_at', None) is not None)
                             and getattr(result.advisory, 'blocker_index', None) is None
                             and not c.stopping(now))
        # The operator's zero setting independently holds the car. Finish
        # a stationary panel review while that veto still applies. Never
        # turn the hold into a movement request or count a rolling image.
        panel_at_rest = (ready and c.motion == 'braked' and target.mode == 'hold' and speed == 0.
                         and getattr(result.prediction, 'speed_source', None) == 'live_operator'
                         and getattr(signal, 'amber_panel_verified', False)
                         and result.advisory.state in ('CRUISE', 'SLOW')
                         and getattr(result.advisory, 'blocker_index', None) is None)
        return dict(
            review_fresh=current,
            # A road or obstacle veto can outlast an isolated lamp vote.
            # Only register on a measured standstill over a verified print.
            # Neither the vetoed frame nor the prior print grants a vote.
            measured_stop=(post_brake and c.motion == 'braked' and not c.stopping(now)
                           and 0. <= speed <= .03 * 3.6 and result.prediction.speed_source != 'live_operator'),
            stationary=(ready and speed < STOPPED_KMH) or candidate_at_rest,
            clear=ready,
            allow_amber=panel_at_rest or (target.mode in MOVING_MODES and target.valid_until is not None))

    def _guard_start_signal(self, result, target, was_approaching, now, fresh):
        """Veto a new start during a stop-colour vote. Never issue a movement command."""
        signal = getattr(result, "signal", None)
        decision = getattr(result.advisory, 'decision', None)
        must_wait = bool(getattr(decision, 'waiting_for_green', False))
        planned_hold = must_wait or bool(getattr(decision, 'signal_pending', False))
        # A WAIT frame can carry the only stop-colour observation. Latch
        # it even when another gate already vetoed motion. A green can
        # clear it only after age, pause, route, steering and obstacle gates.
        if planned_hold and target.mode in MOVING_MODES:
            target = DriveTarget('hold', None, START_SIGNAL_HOLD)
        moving_target = target.mode in MOVING_MODES
        # A stop for a car can coincide with the last sighting of a signal.
        # The controller still reports rolling until the brake is sent.
        stopped = (not moving_target or self.controller.motion != 'rolling'
                   or self.controller.stopping(now))
        # A watchdog brake or intervening obstacle may catch the light
        # above the image. Require a new green before moving off again.
        if must_wait or (was_approaching and stopped):
            self._restart.require_green()
        # A green can permit shifting or steering without sending START.
        # Recheck every new image until the controller actually starts.
        if self._awaiting_green_start and self.controller.motion != 'rolling':
            self._restart.require_green()
        was_pending = self._restart.pending
        # A single unresolved red/yellow pixel can appear long after an
        # unrelated obstacle or road-quality stop. It must not create a new
        # start veto once the braking event is over. Keep the conservative
        # behavior for an active/recent brake, an explicit planner stop, or an
        # already latched signal. Confirmed red/yellow states still go through
        # pending_start_signal unchanged.
        pending_signal = signal
        after_non_signal_stop = False
        if (signal is not None and not was_pending and not planned_hold
                and getattr(signal, 'state', 'none') == 'none'
                and getattr(signal, 'raw_state', 'none') in ('red', 'yellow')
                and getattr(signal, 'stop', None) is None):
            last_brake = getattr(self.controller, 'last_rolling_brake_at', -math.inf)
            recent_brake = (self.controller.stopping(now)
                            or (math.isfinite(last_brake) and 0. <= now-last_brake <= MAX_CAMERA_AGE_S))
            cold_start = not math.isfinite(last_brake)
            advisory_state = getattr(getattr(result, 'advisory', None), 'state', '')
            after_non_signal_stop = bool(recent_brake and advisory_state not in ('WAIT', 'STOP'))
            if not recent_brake and not cold_start and advisory_state not in ('WAIT', 'STOP'):
                pending_signal = replace(signal, raw_state='none')
        conditions = self._review_conditions(result, target, now, fresh, first=not was_pending)
        self._awaiting_green_start = self._restart.update(
            pending_signal, getattr(result, 'lane_capture_time', None), stopped=stopped,
            fresh=fresh, can_release=moving_target, after_non_signal_stop=after_non_signal_stop,
            **conditions)
        # A dropped first vote cannot become a permission on the next blank frame.
        if planned_hold and not self._restart.pending:
            self._restart.require_green()
        if not moving_target or not self._restart.pending:
            return target
        return DriveTarget("hold", None, START_SIGNAL_HOLD)
