"""Causal angle reference filtering, with explicit discontinuity and quality state.

The adaptive cutoff follows Casiez et al., CHI 2012 (1 Euro Filter).
The median and bounded rate/acceleration projection are additional engineering
steps. Limits describe an offline reference, not a validated vehicle actuator.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class FilterResult:
    value: float = math.nan
    rate: float = math.nan
    acceleration: float = math.nan
    status: str = "unavailable"
    segment: int = 0

    @property
    def valid(self):
        return self.status in ("tracking", "duplicate") and math.isfinite(self.value)


class AngleReferenceFilter:
    def __init__(self, min_cutoff_hz=1.0, beta=.12, derivative_cutoff_hz=1.0,
                 max_cutoff_hz=8.0, rate_limit=45., acceleration_limit=180.,
                 max_gap_s=.25, deadband_deg=.15, angle_limit=89., warmup_samples=3):
        self.min_cutoff, self.beta = min_cutoff_hz, beta
        self.derivative_cutoff, self.max_cutoff = derivative_cutoff_hz, max_cutoff_hz
        self.rate_limit, self.acceleration_limit = rate_limit, acceleration_limit
        self.max_gap, self.deadband = max_gap_s, deadband_deg
        self.angle_limit, self.warmup_samples = angle_limit, warmup_samples
        self.segment = 0
        self.reset()

    def reset(self):
        self.segment += 1
        self.history = deque(maxlen=3)
        self.t = self.previous_target = self.lowpass = self.angle = None
        self.derivative = self.rate = 0.
        self.last = FilterResult(segment=self.segment)

    @staticmethod
    def _alpha(cutoff, dt):
        return 1. / (1. + 1. / (2. * math.pi * cutoff * dt))

    def _empty(self, status):
        self.last = FilterResult(status=status, segment=self.segment)
        return self.last

    def update(self, target, timestamp):
        if not math.isfinite(target) or not math.isfinite(timestamp):
            self.reset()
            return self._empty("nonfinite")
        dt = None if self.t is None else timestamp - self.t
        if dt is not None and dt == 0:
            # A redraw of the same frame must not consume a new sample.
            return self.last
        if dt is not None and (dt < 0 or dt > self.max_gap):
            self.reset()
            self.t = timestamp
            return self._empty("discontinuity")
        self.t = timestamp
        target = max(-self.angle_limit, min(self.angle_limit, target))
        if abs(target) <= self.deadband:
            target = 0.
        self.history.append(target)
        if len(self.history) < self.warmup_samples:
            return self._empty("warming_up")
        robust = sorted(self.history)[len(self.history) // 2]
        if self.angle is None:
            self.angle = self.lowpass = self.previous_target = robust
            self.last = FilterResult(robust, 0., 0., "tracking", self.segment)
            return self.last

        alpha_d = self._alpha(self.derivative_cutoff, dt)
        self.derivative += alpha_d * ((robust - self.previous_target) / dt - self.derivative)
        self.previous_target = robust
        cutoff = min(self.max_cutoff, self.min_cutoff + self.beta * abs(self.derivative))
        self.lowpass += self._alpha(cutoff, dt) * (robust - self.lowpass)
        error = self.lowpass - self.angle
        a = self.acceleration_limit
        # Brake before the target. A changed target may still cause a small
        # overshoot; preserving the acceleration bound takes precedence.
        braking_rate = math.sqrt((a * dt) ** 2 + 2. * a * abs(error)) - a * dt
        desired = math.copysign(min(abs(error) / dt, self.rate_limit, braking_rate), error)
        lo = max(-self.rate_limit, self.rate - a * dt)
        hi = min(self.rate_limit, self.rate + a * dt)
        # Leave enough distance to brake before either hard angle boundary.
        lo = max(lo, -(math.sqrt((a * dt) ** 2 + 2*a*(self.angle+self.angle_limit)) - a*dt))
        hi = min(hi, math.sqrt((a * dt) ** 2 + 2*a*(self.angle_limit-self.angle)) - a*dt)
        if lo > hi + 1e-9:
            self.reset()
            return self._empty("constraint_infeasible")
        rate = max(lo, min(hi, desired))
        acceleration = (rate - self.rate) / dt
        self.angle += rate * dt
        self.rate = rate
        self.last = FilterResult(self.angle, rate, acceleration, "tracking", self.segment)
        return self.last
