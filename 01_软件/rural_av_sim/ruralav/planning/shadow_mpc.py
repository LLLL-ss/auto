"""Offline lateral MPC. Returns front-wheel angles only, with no transport or actuation."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, minimize


@dataclass(frozen=True)
class LateralMPC:
    """Linearized low-speed bicycle model in rear-axle coordinates (left positive).

    The first interval spans the control sample. The rest span the visible path
    at constant speed. No extrapolated centreline is used for the tracking cost.
    """
    wheelbase_m: float
    max_angle_deg: float = 22.
    max_rate_deg_s: float = 18.

    def __post_init__(self):
        params = self.wheelbase_m, self.max_angle_deg, self.max_rate_deg_s
        if any(not math.isfinite(k) or k <= 0. for k in params):
            raise ValueError("MPC wheelbase and limits must be positive and finite")

    def suggest(self, path, speed_mps, measured_deg, dt_s) -> float | None:
        if any(k is None or not math.isfinite(k) for k in (speed_mps, measured_deg, dt_s)):
            return None
        if not (.5 <= speed_mps <= 6. and 0. < dt_s <= .5 and abs(measured_deg) <= self.max_angle_deg):
            return None
        points = np.asarray(path, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all()):
            return None
        x, y = points.T
        first = speed_mps * dt_s
        if x[0] <= 0. or x[-1] <= first or (np.diff(x) <= 0.).any():
            return None

        # Integrate y''(x) = delta(x)/L exactly for piecewise constant steering.
        # Track each observed point, including those between control knots.
        edges = np.r_[0., np.linspace(first, x[-1], 12)]
        lever = np.maximum(x[:, None]-edges, 0.)
        response = -np.diff(lever**2, axis=1) / (2.*self.wheelbase_m)
        count = response.shape[1]
        diff = np.eye(count) - np.eye(count, k=-1)
        initial = np.zeros(count)
        initial[0] = math.radians(measured_deg)
        max_change = np.diff(edges) / speed_mps * math.radians(self.max_rate_deg_s)
        limit = math.radians(self.max_angle_deg)
        # Weights are experimental. Penalize slew, with a small absolute angle cost.
        hessian = response.T @ response + 8.*(diff.T @ diff) + .025*np.eye(count)
        target = response.T @ y + 8.*(diff.T @ initial)
        rates = LinearConstraint(diff, initial-max_change, initial+max_change)
        result = minimize(lambda a: .5*a @ hessian @ a - a @ target,
                          np.full(count, initial[0]), jac=lambda a: hessian @ a-target,
                          method="SLSQP", bounds=[(-limit, limit)]*count, constraints=[rates],
                          options={"ftol": 1.e-8, "maxiter": 80})
        if (not result.success or not np.isfinite(result.x).all()
                or np.any(np.abs(diff @ result.x-initial) > max_change+1.e-7)
                or np.any(np.abs(result.x) > limit+1.e-7)):
            return None
        return math.degrees(float(result.x[0]))
