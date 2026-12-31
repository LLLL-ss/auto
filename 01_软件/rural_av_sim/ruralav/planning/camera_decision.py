"""Combine the vision behavior and its independent constraints on one exposure."""
from __future__ import annotations

import math
from dataclasses import replace

from ..types import Advisory, CameraDecision
from .advisory import SEVERITY
from .braking import MAX_CAMERA_AGE_S


def camera_decision(advice: Advisory, guidance, turn, *, opening='', route_note='',
                    crosswalk=False, unverified_surface='', signal_pending=False,
                    waiting_for_green=False, occupied_near_path=False, approaching=False,
                    visible_braking_speed_mps=None, passing_low=False) -> Advisory:
    """Keep stronger stops and report all vetoes, even when they coincide."""
    constraints = []
    state, reason = advice.state, advice.reason

    def require(name, severity, note):
        nonlocal state, reason
        constraints.append(name)
        if SEVERITY[severity] > SEVERITY[state]:
            state, reason = severity, note

    if advice.blocker_index is not None:
        constraints.append('blocker')
    # The obstacle can be a SLOW in isolation yet be the reason the current
    # full-width corridor was truncated. Preserve that evidence for restart.
    if occupied_near_path:
        constraints.append('occupied_near_path')
    if approaching:
        require('approaching_hazard', 'SLOW', '通道内路面目标连续接近，松油门复核')
    if signal_pending or waiting_for_green:
        require('signal_restart', 'WAIT', '起步信号待确认，等待当前画面确认绿灯')
    if opening:
        require('opening', 'WAIT', f'疑似{opening}侧路口，路径待确认')
    if unverified_surface:
        require('surface', 'WAIT', unverified_surface)
    if guidance.enabled:
        if not guidance.valid:
            require('path', 'WAIT', guidance.reason)
        elif not turn.valid and not math.isfinite(turn.vehicle_target_deg):
            require('steering', 'WAIT', turn.note)
    if route_note:
        require('route', 'SLOW', route_note)
    # The contact can leave the camera before the rear wheels reach it.
    # Keep the same speed regime across that transition, including while
    # other vetoes prevent motion. Never use passage to clear a stop.
    if passing_low:
        if not (visible_braking_speed_mps is not None and 0. < visible_braking_speed_mps < math.inf):
            require('passage', 'WAIT', '低矮目标通过限速不可用，停车等待复核')
        else:
            require('passage', 'SLOW', '低矮目标尚未通过后轴，保持低速')
    crosswalk_only = crosswalk and state == 'CRUISE'
    if crosswalk:
        require('crosswalk', 'SLOW', '前方斑马线，减速观察行人')
    decision = CameraDecision(advice.state, advice.reason, tuple(constraints),
                              signal_pending, waiting_for_green, visible_braking_speed_mps)
    return replace(advice, state=state, reason=reason, crosswalk=crosswalk,
                   crosswalk_only=crosswalk_only, decision=decision)


def execution_advice(advice, target):
    """Reflect a sender veto in the live view without changing the planner's input."""
    if (target is None or getattr(target, 'mode', '') != 'hold'
            or advice.state not in ('CRUISE', 'SLOW', 'PASS')):
        return advice
    reason = target.reason or '车辆控制条件待确认'
    return replace(advice, state='WAIT', reason=reason, tip='停车等待',
                   tip_detail=reason, tip_level='stop')
