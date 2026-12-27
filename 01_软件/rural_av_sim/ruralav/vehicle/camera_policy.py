"""Headless camera safety policy. All methods run under the owning link's lock.

Only the adapter validates its protocol, source and feedback lifetime. This
policy operates on the same visual evidence for every camera. A later status
can veto motion, never create a new visual observation or release a stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..planning.advisory import AmberRecheck, can_approach_stop, pending_start_signal
from .controller import DriveTarget, VehicleController
from .mapping import MOVING_MODES, STOPPED_KMH, recorded_speed_kmh

# Includes analysis, result queue and any prior exposure used for guidance.
MAX_CAMERA_AGE_S = .6
START_SIGNAL_HOLD = "起步信号待确认，等待当前画面确认绿灯或人工接管"


@dataclass(frozen=True)
class CameraFeedback:
    """Validated own-vehicle measurement or a veto from the transport adapter."""
    speed_kmh: float | None = None
    source: str | None = None
    valid_until: float | None = None
    veto: str = ""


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
        self._unverified_rolling_frame = False
        self._approach_signal = None
        self._start_signal_pending = False
        self._awaiting_green_start = False
        self._amber = AmberRecheck(int(cfg.get('advisory', {}).get('release_frames', 8)))
        self._latest_exposure = -math.inf
        self._stop_exposure = -math.inf  # 最近一次映射为停车的相机曝光，独立于后续的路面确认

    @property
    def start_signal_pending(self):
        return self._start_signal_pending

    @property
    def amber_clear_frames(self):
        return self._amber.count if self._amber.last is not None else None

    @property
    def rolling_only(self):
        return self._rolling_only

    def interrupt_approach(self):
        if self._approach_signal is not None:
            self._start_signal_pending = True
            self._approach_signal = None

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
            elif feedback.speed_kmh >= 16.:
                target = DriveTarget('hold', None, '实测车速限速制动')
            else:
                target = replace(target, valid_until=min(target.valid_until, feedback.valid_until))
                speed_kmh, feedback_source = feedback.speed_kmh, feedback.source
        was_approaching = self._approach_signal is not None
        self._approach_signal = None
        self._unverified_rolling_frame = (speed_kmh is not None and recorded_speed_kmh(result) >= STOPPED_KMH
                                          and not getattr(result.road_guidance, 'restart_path_verified', False))
        if target.mode in MOVING_MODES and target.valid_until is not None:
            target = self._camera_speed_target(result, target, speed_kmh, feedback_source)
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
        return target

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
        if (self.controller.camera_stop_pending(now) or self.controller.brake_in_flight
                or observed <= self.controller.last_rolling_brake_at):
            return DriveTarget('hold', None, '等待制动指令发出后的新画面')
        # 换了帧号的旧曝光仍可要求急停，但不能在制动指令发出前撤销停车建议。
        if captured <= self._stop_exposure:
            return DriveTarget('hold', None, '停车后等待新的相机画面')
        if captured <= self._latest_exposure:
            return DriveTarget('hold', None, '相机曝光重复或乱序，等待新画面')
        if self.controller.motion != 'rolling' and getattr(guidance, 'restart_path_blocked', False):
            return DriveTarget('hold', None, '停车后等待本帧近处路面确认')
        return replace(target, valid_until=observed + MAX_CAMERA_AGE_S)

    def _camera_speed_target(self, result, target, speed_kmh, feedback_source):
        """Apply the same stop envelope to new feedback without promoting a WAIT or STOP."""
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
            if (self.controller.motion != 'rolling'
                    or not all(can_approach_stop(signal, speed/3.6, verified_path=verified, **self._signal_limits)
                               for speed in speeds)):
                return DriveTarget('hold', None, '红黄灯前缓行条件不足，停车等待')
            self._approach_signal = signal
            coast_only = math.isfinite(getattr(stop, 'coast_range_m', math.nan))
            mode = 'coast' if coast_only or speed_kmh >= 5.5 or target.mode == 'coast' else 'slow'
            return replace(target, mode=mode, reason=result.advisory.reason)
        if speed_kmh is None:
            return target
        if self._restart_needs_road(speed_kmh):
            return DriveTarget('hold', None, '停车后等待本帧近处路面确认')
        # A matched chassis speed can only limit the target. A zebra
        # alone can limit gas, but never substitutes for the stop-bar checks.
        zebra = target.mode == 'slow' and getattr(result.advisory, 'crosswalk', False)
        if zebra and speed_kmh < 11. and getattr(result.advisory, 'crosswalk_only', False):
            floor = round(max(204., min(233., 219. + 3.*(speed_kmh-7.))))
            return replace(target, reason=result.advisory.reason, throttle_floor=floor)
        if speed_kmh >= (9. if target.mode == 'slow' else 12.):
            return replace(target, mode='coast', reason='实测车速限速')
        return replace(target, reason=result.advisory.reason, throttle_floor=219 if zebra else 0)

    def _restart_needs_road(self, speed_kmh):
        # A post-brake image may have used the last rolling speed. A halt
        # reported before or after analysis must veto the same pending start.
        return (self._unverified_rolling_frame and self.controller.motion in ('braked', 'estop')
                and speed_kmh < STOPPED_KMH)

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
        if self._rolling_only and speed_kmh < STOPPED_KMH:
            return '起步等待本帧路面确认'
        if self._restart_needs_road(speed_kmh):
            return '停车后等待本帧近处路面确认'
        if self._approach_signal is not None and not can_approach_stop(
                self._approach_signal, speed_kmh/3.6, verified_path=True, **self._signal_limits):
            return '红黄灯前缓行条件不足，停车等待'
        return ''

    def _recheck_yellow(self, result, target, now, fresh, first):
        c = self.controller
        captured = getattr(result, 'lane_capture_time', None)
        guide = getattr(result, 'road_guidance', None)
        speed = _start_speed_kmh(result)
        if c.remote or c.estop_latched or target.mode == 'estop':
            self._amber.reset()
            return False
        current = (self.camera_control and fresh and not self._outage and not c.link_down
                   and math.isfinite(speed) and type(captured) in (float, int)
                   and 0. <= now - captured <= MAX_CAMERA_AGE_S)
        verified = (current and captured > c.last_rolling_brake_at
                    and guide is not None and guide.enabled and guide.valid and guide.vehicle_anchored
                    and guide.restart_path_verified and not guide.restart_path_blocked
                    and not guide.pavement_unverified and guide.observation_age_s == 0.)
        ready = (verified and c.motion in ('unknown', 'braked') and not c.brake_in_flight
                 and not c.camera_stop_pending(now))
        signal = getattr(result, 'signal', None)
        # A stop-colour vote can arrive after the camera has measured
        # standstill but before the controller finishes a pending restart.
        # Remember a weak, unresolved candidate in that interval. Release
        # still requires subsequent verified frames with the brake applied.
        candidate_at_rest = (first and verified and 0. <= speed <= .03 * 3.6
                             and getattr(signal, 'unresolved_amber', False)
                             and getattr(result.advisory, 'blocker_index', None) is None
                             and not c.brake_in_flight and not c.camera_stop_pending(now))
        return self._amber.observe(
            signal, captured, first=first, fresh=current,
            stationary=(ready and speed < STOPPED_KMH) or candidate_at_rest,
            clear=ready,
            allowed=target.mode in MOVING_MODES and target.valid_until is not None)

    def _guard_start_signal(self, result, target, was_approaching, now, fresh):
        """Veto a new start during a stop-colour vote. Never issue a movement command."""
        signal = getattr(result, "signal", None)
        # A WAIT frame can carry the only stop-colour observation. Latch
        # it even when another gate already vetoed motion. A green can
        # clear it only after age, pause, route, steering and obstacle gates.
        moving_target = target.mode in MOVING_MODES
        # A stop for a car can coincide with the last sighting of a signal.
        # The controller still reports rolling until the brake is sent.
        stopped = (not moving_target or self.controller.motion != 'rolling'
                   or self.controller.brake_in_flight or self.controller.camera_stop_pending(now))
        # A watchdog brake or intervening obstacle may catch the light
        # above the image. Require a new green before moving off again.
        if was_approaching and stopped:
            self._start_signal_pending = True
            self._amber.reset()
        # A green can permit shifting or steering without sending START.
        # Recheck every new image until the controller actually starts.
        was_pending = self._start_signal_pending or (
            self._awaiting_green_start and self.controller.motion != 'rolling')
        # A single unresolved red/yellow pixel can appear long after an
        # unrelated obstacle or road-quality stop. It must not create a new
        # start veto once the braking event is over. Keep the conservative
        # behavior for an active/recent brake, an explicit planner stop, or an
        # already latched signal. Confirmed red/yellow states still go through
        # pending_start_signal unchanged.
        pending_signal = signal
        after_non_signal_stop = False
        if (signal is not None and not was_pending and not self._start_signal_pending
                and getattr(signal, 'state', 'none') == 'none'
                and getattr(signal, 'raw_state', 'none') in ('red', 'yellow')
                and getattr(signal, 'stop', None) is None):
            last_brake = getattr(self.controller, 'last_rolling_brake_at', -math.inf)
            recent_brake = (self.controller.brake_in_flight
                            or self.controller.camera_stop_pending(now)
                            or (math.isfinite(last_brake) and 0. <= now-last_brake <= MAX_CAMERA_AGE_S))
            cold_start = not math.isfinite(last_brake)
            advisory_state = getattr(getattr(result, 'advisory', None), 'state', '')
            after_non_signal_stop = bool(recent_brake and advisory_state not in ('WAIT', 'STOP'))
            if not recent_brake and not cold_start and advisory_state not in ('WAIT', 'STOP'):
                pending_signal = replace(signal, raw_state='none')
        self._start_signal_pending = pending_start_signal(
            pending_signal, was_pending, stopped=stopped, can_release=moving_target and fresh,
            after_non_signal_stop=after_non_signal_stop)
        self._awaiting_green_start = was_pending and not self._start_signal_pending
        if not self._start_signal_pending:
            self._amber.reset()
        elif self._recheck_yellow(result, target, now, fresh, first=not was_pending):
            self._start_signal_pending = False
            self._amber.reset()
        if not moving_target or not self._start_signal_pending:
            return target
        return DriveTarget("hold", None, START_SIGNAL_HOLD)
