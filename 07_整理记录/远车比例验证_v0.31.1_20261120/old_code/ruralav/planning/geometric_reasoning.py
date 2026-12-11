"""Geometry-only candidate relations inspired by detection-first reasoning.

This is not the trained TopoMLP++ lane detector or its learned topology head.
Only already validated current-frame candidates may be ranked here.
"""
from __future__ import annotations

import numpy as np


def endpoint_alignment_cost(current, reference):
    """Compare near/far tangents inside a shared observed longitudinal span.

    No overlap means no relation, not evidence against a new road. The cost
    is bounded so an old direction cannot veto fresh supported geometry.
    """
    if reference is None:
        return 0.
    a, b = (np.asarray(p, dtype=float) for p in (current, reference))
    if any(p.ndim != 2 or p.shape[1:] != (2,) or len(p) < 3
           or not np.isfinite(p).all() or np.any(np.diff(p[:, 0]) <= 1e-6)
           for p in (a, b)):
        return 0.
    lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
    if hi-lo < 3.:
        return 0.
    span = min(3., .5*(hi-lo))
    x = np.array([lo, lo+span, hi-span, hi])
    angles = []
    for p in (a, b):
        y = np.interp(x, p[:, 0], p[:, 1])
        angles.append(np.arctan2(y[[1, 3]]-y[[0, 2]], span))
    return float(min(1., np.mean(np.abs(angles[0]-angles[1]))))


def validated_candidate_score(raw_score, proposed_length, validated_points, reference):
    points = np.asarray(validated_points, dtype=float)
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    return (float(raw_score)-float(proposed_length)+length
            -2.*endpoint_alignment_cost(points, reference))
