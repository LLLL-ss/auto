"""Track-consistent obstacle range: one scale per object, continuous through source changes.

Three per-frame range observations exist for a detected object: the ground
contact of the box bottom, the metric depth network, and a class-height
prior. They disagree systematically (on the development videos the depth
network reads about 1.2-1.3 times the ground-contact range), and which of
them is available changes from frame to frame (the contact gets hidden, the
box gets cropped, the horizon is near). Displaying whichever is available
therefore makes the range of one object step by tens of percent although the
object keeps closing.

This module keeps, per tracked object:

* **Method ratios.** While two methods are available together, the ratio
  depth/ground and height/ground of this object is learned (median of the
  recent frames). When only one method remains it is converted with that ratio
  to the ground-contact scale. Before an object has its own ratio, the running
  ratio over recent objects (per class for the height prior) is used. Before that, a configured prior is used.
  Out-of-range pool use is flagged; an offline experiment optionally fades it.
* **A range that follows the box scale.** Between frames the range of a rigid
  object changes inversely to its apparent size; the box height is measured
  with far less frame-to-frame noise than any absolute range. The filter
  predicts with the box-height change and corrects the level slowly and with
  bounded steps toward the absolute observations. When the box scale is not
  usable (cropped, occluded, a detector resize) a plain range/range-rate
  prediction is used instead.

No ground truth is involved: the ground-contact scale is a convention, the
ratios describe disagreement between methods, not accuracy.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

VEHICLE_FAMILY = {"car", "bus", "truck"}


def family(name):
    return "vehicle" if name in VEHICLE_FAMILY else name


@dataclass
class TrackRange:
    t: float
    box: tuple
    cls: str
    log_d: float                 # displayed range (ground-contact scale), natural log of metres
    log_h: float                 # log box height in pixels at the last update
    scale_ok: bool               # box height was usable as a scale measure at the last update
    unit: np.ndarray             # bearing (unit vector on the ground) of the last update
    rate: float = 0.             # d(log range)/dt, 1/s
    samples: int = 1
    pending: int = 0             # consecutive frames whose level innovation exceeded the clip, same sign
    pending_sign: int = 0
    shown: bool = True
    coast: float = 0.            # seconds since the last absolute observation
    target: str = "ground_contact"   # what the level refers to: box-bottom contact or the near visible body
    bias: float = 0.             # low-passed disagreement between the box-scale prediction and the readings
    free_until: float = -math.inf    # until then the box scale is not trusted for this object
    log_hf: float = math.nan     # low-passed log box height used for the scale step
    depth_ratio: deque = field(default_factory=lambda: deque(maxlen=24))
    height_ratio: deque = field(default_factory=lambda: deque(maxlen=24))
    contact_steps: int = 0
    fixed_scale: bool = False


class RangeConsistency:
    def __init__(self, options, gap_s, frame_width, frame_height):
        o = options or {}
        self.enabled = bool(o.get("enabled", True))
        self.depth_prior = math.log(float(o.get("depth_ratio_prior", 1.)))
        self.ratio_min_samples = int(o.get("ratio_min_samples", 4))
        self.global_min_samples = int(o.get("global_min_samples", 40))
        self.ratio_max_sigma = float(o.get("ratio_max_ground_sigma", .15))
        self.ratio_max_range = float(o.get("ratio_max_ground_m", 45.))
        self.taper_borrowed_depth = bool(o.get("taper_borrowed_depth", False))
        self.level_tau = float(o.get("level_tau_s", 1.0))
        self.free_tau = float(o.get("free_tau_s", .35))
        self.clip = float(o.get("level_clip", .10))
        self.persist = int(o.get("persist_frames", 5))
        self.scale_jump = float(o.get("max_scale_step", .12))
        self.scale_tau = max(float(o.get("scale_tau_s", .15)), 1e-3)
        self.bias_tau = max(float(o.get("scale_bias_tau_s", 1.)), 1e-3)
        self.bias_gate = float(o.get("scale_bias_gate", math.inf))   # off: a net loss on the four development videos
        self.bias_hold = float(o.get("scale_bias_hold_s", 1.))
        self.coast_s = float(o.get("coast_s", 0.))
        # Only for a box that optical flow is following between detections:
        # its range continues from the same target's own scale history.
        self.flow_coast_s = float(o.get("flow_coast_s", 0.))
        self.hysteresis = float(o.get("range_hysteresis", .06))
        self.adopt_distance = float(o.get("adopt_centre_ratio", .6))
        self.adopt_log = float(o.get("adopt_max_log_difference", .3))
        self.gap = float(gap_s)
        self.width, self.height = frame_width, frame_height
        self.reset()

    def reset(self):
        self.tracks = {}
        self.depth_global = deque(maxlen=600)
        self.height_global = {}

    # ----------------------------------------------------------------- ratios
    def learn(self, state, cls, ground, depth, height, reliable):
        """Record method ratios of this frame (ground must be a clean contact)."""
        # Far away the contact row is a few pixels from the horizon and the two
        # methods drift apart (on the development videos depth/ground falls from
        # about 1.25 below 60 m to 0.4 beyond 150 m). Ratios are learned only where
        # the contact is well conditioned.
        if ground is None or not reliable or ground > self.ratio_max_range:
            return
        if depth is not None:
            value = math.log(depth/ground)
            if abs(value) < .9:
                state.depth_ratio.append(value)
                self.depth_global.append(value)
        if height is not None:
            value = math.log(height/ground)
            if abs(value) < 1.2:
                state.height_ratio.append(value)
                self.height_global.setdefault(cls, deque(maxlen=300)).append(value)

    def method_ratio(self, state, cls, method):
        """Return the correction and where it actually came from, before learning this frame."""
        if method == "depth":
            own = state.depth_ratio if state is not None else ()
            pool, prior = self.depth_global, self.depth_prior
        elif method == "height":
            own = state.height_ratio if state is not None and state.cls == cls else ()
            pool, prior = self.height_global.get(cls, ()), 0.
        else:
            raise ValueError(f"unknown range method: {method}")
        if len(own) >= self.ratio_min_samples:
            return float(np.median(own)), "track"
        if len(pool) >= self.global_min_samples:
            return float(np.median(pool)), "pool"
        return prior, "prior"

    def observation_ratio(self, state, cls, method, metres):
        """Flag extrapolation, and optionally taper pooled depth outside its support."""
        ratio, basis = self.method_ratio(state, cls, method)
        if method != "depth" or basis != "pool":
            return ratio, basis
        # Both candidate interpretations must be on the same (ground) scale as
        # the learning limit. Never assume the network's raw metres are that scale.
        prior = self.depth_prior
        span = abs(ratio - prior)
        far_log = math.log(metres) - min(ratio, prior)
        excess = far_log - math.log(self.ratio_max_range)
        if excess <= 0. or span == 0.:
            return ratio, basis
        if not self.taper_borrowed_depth:
            return ratio, "pool_extrapolated"
        if excess >= 2. * span:
            return prior, "prior_far"
        # A ramp twice as wide as the correction caps its log-log slope at
        # +/-0.5: the adjusted distance stays continuous AND strictly increasing.
        weight = 1. - excess / (2. * span)
        return prior + weight * (ratio - prior), "pool_tapered"

    def depth_ratio(self, state, metres):
        value, basis = self.observation_ratio(state, None, "depth", metres)
        return value, basis == "track"

    def height_ratio(self, state, cls):
        value, basis = self.method_ratio(state, cls, "height")
        return value, basis == "track"

    # ------------------------------------------------------------ association
    def _same_object(self, state, ob):
        """The tracker may reuse an id for another object: check size and position.

        The class label is not checked here. On the development videos the label
        of one continuously tracked box flips between frames (person/cow,
        truck/person, motorcycle/person); the box, not the label, says whether
        it is still the same object. A class-height reading of a relabelled
        object is tied to its class through the per-class ratios.
        """
        old, new = np.asarray(state.box, float), np.asarray(ob.box, float)
        sizes0, sizes1 = old[2:]-old[:2], new[2:]-new[:2]
        ratios = sizes1/np.maximum(sizes0, 1.)
        if np.any(ratios < .4) or np.any(ratios > 2.5):
            return False
        shift = np.abs((old[:2]+old[2:]-new[:2]-new[2:])/2.)
        return bool(np.all(shift < np.maximum([.04*self.width, .04*self.height], .8*np.maximum(sizes0, sizes1))))

    def state_for(self, ob, t, current_ids, observed=None, adopt=True):
        """This track's state, or that of a just-vanished track it evidently continues.

        The tracker hands out a new id when a fast near object is re-acquired or
        when a provisional near detection is taken over. The range history must
        not restart there.
        """
        state = self.tracks.get(ob.track_id) if ob.track_id is not None else None
        if state is not None and 0. < t-state.t <= self.gap and self._same_object(state, ob):
            return state
        if state is not None:
            self.tracks.pop(ob.track_id, None)
        if not adopt:
            return None
        box = np.asarray(ob.box, float)
        centre, size = .5*(box[:2]+box[2:]), box[2:]-box[:2]
        best, best_key = None, None
        for key, other in self.tracks.items():
            if key in current_ids or not 0. < t-other.t <= self.gap or family(other.cls) != family(ob.cls):
                continue
            old = np.asarray(other.box, float)
            old_size = old[2:]-old[:2]
            ratio = size/np.maximum(old_size, 1.)
            if np.any(ratio < .5) or np.any(ratio > 2.):
                continue
            # A neighbour's history must not be taken over: this frame's own
            # observation has to agree with it.
            if observed is not None and abs(observed-other.log_d) > self.adopt_log:
                continue
            distance = float(np.linalg.norm(centre-.5*(old[:2]+old[2:])))/max(float(np.max(np.maximum(size, old_size))), 1.)
            if distance <= self.adopt_distance and (best is None or distance < best):
                best, best_key = distance, key
        if best_key is None:
            return None
        if ob.track_id is None:
            # A detection shown before the tracker has numbered it: use the history
            # in place so that the tracker's id can take it over on the next frame.
            return self.tracks[best_key]
        state = self.tracks.pop(best_key)
        self.tracks[ob.track_id] = state
        return state

    # ------------------------------------------------------------------ filter
    def absolute(self, state, cls, ground, depth, height):
        """Combine this frame's methods on the ground-contact scale.

        Each argument is (range in metres, relative sigma) or None. Returns
        (log range, relative sigma, names of the methods used, conflict flag).
        """
        items = []
        if ground is not None:
            items.append(("ground", math.log(ground[0]), max(ground[1], .05)))
        if depth is not None:
            ratio, own = self.depth_ratio(state, depth[0])
            items.append(("depth", math.log(depth[0])-ratio, math.hypot(max(depth[1], .12), 0. if own else .12)))
        if height is not None:
            ratio, own = self.height_ratio(state, cls)
            # A class height is only trusted once it has been tied to this object
            # (or nothing else is available).
            if own or not items:
                items.append(("height", math.log(height[0])-ratio, .12 if own else .30))
        if not items:
            return None
        conflict = False
        if len(items) >= 2:
            values = np.array([v for _, v, _ in items])
            if np.ptp(values) > .35:
                conflict = True
                reference = state.log_d if state is not None else None
                if reference is not None:
                    items = [min(items, key=lambda item: abs(item[1]-reference))]
                else:
                    items = [min(items, key=lambda item: item[2])]
        weights = np.array([1./s**2 for _, _, s in items])
        value = float(np.sum(weights*np.array([v for _, v, _ in items]))/weights.sum())
        sigma = float(1./math.sqrt(weights.sum()))
        if len(items) >= 2:
            sigma = math.hypot(sigma, float(np.std([v for _, v, _ in items])))
        return value, sigma, tuple(name for name, _, _ in items), conflict

    def update(self, ob, state, t, absolute, log_h, scale_ok, unit):
        """Advance one object. Returns (state, innovation limited flag) or (None, False) when no range exists."""
        if state is None:
            if absolute is None:
                return None, False
            state = TrackRange(t, ob.box, ob.cls, absolute[0], log_h, scale_ok, unit)
            if ob.track_id is not None:
                self.tracks[ob.track_id] = state
            return state, False
        dt = max(t-state.t, 1e-3)
        raw_step = log_h-state.log_h
        by_scale = scale_ok and state.scale_ok and abs(raw_step) <= self.scale_jump*max(1., dt*16.)
        # The box height itself jitters by a few percent per frame. A short low-pass
        # keeps its trend (a constant lag does not change the step) and removes
        # most of that jitter from the displayed range.
        previous = state.log_hf if by_scale and math.isfinite(state.log_hf) else state.log_h
        filtered = previous+(1.-math.exp(-dt/self.scale_tau))*(log_h-previous) if by_scale else log_h
        step = filtered-previous
        if absolute is not None and by_scale and "ground" in absolute[2]:
            # A box whose size stays the same while a clean ground contact keeps
            # moving (a detector that holds the box, an articulated or partly
            # hidden body) must not pin the range. Only a well-conditioned
            # contact reading that disagrees with the box-scale prediction in one
            # direction for about a second releases the scale; a depth-only or
            # horizon reading never does.
            error = float(np.clip(absolute[0]-(state.log_d-step), -.3, .3)) if absolute[1] <= .12 else 0.
            state.bias += (1.-math.exp(-dt/self.bias_tau))*(error-state.bias)
            if abs(state.bias) > self.bias_gate:
                state.free_until = t+self.bias_hold
        # Some trackers translate a rigid rectangle without resizing
        # it. Repeated motion of a well-observed ground contact then
        # carries information that the constant scale cannot supply.
        fixed = (by_scale and absolute is not None and absolute[2] == ("ground",)
                 and not absolute[3] and absolute[1] <= self.ratio_max_sigma
                 and state.cls == ob.cls and ob.detection_source == "detector"
                 and abs(raw_step) < 1e-6
                 and abs((ob.box[2]-ob.box[0])-(state.box[2]-state.box[0])) < .01)
        if fixed:
            dy = ob.box[3]-state.box[3]
            direction = 1 if dy > .25 else -1 if dy < -.25 else 0
            state.contact_steps = (state.contact_steps+direction if state.contact_steps*direction > 0
                                   else direction)
            if abs(state.contact_steps) >= 4:
                state.fixed_scale = True
            if state.fixed_scale:
                by_scale = False
                if direction == 0:
                    # The contact has stopped. Do not extrapolate past it.
                    state.rate = 0.
        else:
            state.contact_steps = 0
            state.fixed_scale = False
        if t < state.free_until:
            by_scale = False
        # Without an observation and without a usable box scale nothing is known
        # about this frame: the range is held, not extrapolated. Extrapolating the
        # rate carried a rider's taken-over range far from the next observation.
        predicted = (state.log_d-step if by_scale else state.log_d+state.rate*dt if absolute is not None
                     else state.log_d)
        limited = False
        if absolute is not None:
            innovation = absolute[0]-predicted
            tau = self.level_tau if by_scale else self.free_tau
            alpha = 1.-math.exp(-dt/tau)
            # The first samples average the initial noise instead of trusting sample one.
            alpha = max(alpha, 1./(state.samples+1.)) if state.samples < 6 else alpha
            sign = 1 if innovation > 0 else -1
            if abs(innovation) > self.clip:
                state.pending = state.pending+1 if sign == state.pending_sign else 1
                state.pending_sign = sign
            else:
                state.pending, state.pending_sign = 0, 0
            bound = self.clip*(3. if state.pending >= self.persist else 1.)
            limited = abs(innovation) > bound
            log_d = predicted+alpha*float(np.clip(innovation, -bound, bound))
            state.coast = 0.
        else:
            log_d = predicted
            state.coast += dt
        measured = (log_d-state.log_d)/dt
        state.rate = float(np.clip(.8*state.rate+.2*measured, -1.5, 1.5))
        # Also applies to flow-only coasting: a class-height correction is label-specific.
        if state.cls != ob.cls:
            state.height_ratio.clear()
        state.t, state.box, state.cls = t, ob.box, ob.cls
        state.log_d, state.log_h, state.scale_ok, state.log_hf = log_d, log_h, scale_ok, filtered
        if unit is not None:
            state.unit = unit
        state.samples += 1
        return state, limited

    def visible(self, state, maximum):
        """Display gate with hysteresis so that a range near the limit does not flicker."""
        distance = math.exp(state.log_d)
        limit = maximum*(1.+self.hysteresis) if state.shown else maximum*(1.-self.hysteresis)
        state.shown = distance <= limit
        return state.shown

    def prune(self, t):
        self.tracks = {k: v for k, v in self.tracks.items() if 0. <= t-v.t <= self.gap}
