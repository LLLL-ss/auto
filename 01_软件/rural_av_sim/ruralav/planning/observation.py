"""Continuity of independently timestamped camera observations (seconds)."""
import math
from statistics import median


def interrupted(t, timestamps, max_gap):
    """Check a new observation against up to five preceding analysis intervals.

    Only independent, accepted images count. Never let a long gap raise its
    own threshold, or a single unusually short interval reset a slow stream.
    This clock does not determine the lifetime of a steering command.
    """
    if not timestamps:
        return False
    dt = t - timestamps[-1]
    if not math.isfinite(dt) or dt <= 0. or dt > max_gap + 1e-9:
        return True
    if len(timestamps) == 1:
        return False
    gaps = [timestamps[k] - timestamps[k-1] for k in range(max(1, len(timestamps)-5), len(timestamps))]
    limit = max(.25, 2.*median(gaps))
    if len(gaps) >= 4:
        # Alternating fast and slow exposures bias a five-gap median
        # towards the shorter interval. Two disjoint pairs must support a
        # larger budget. A single delayed frame appears in two overlapping
        # pairs and cannot supply that evidence on its own.
        ordered = sorted(gaps)
        pairs = [a+b for a, b in zip(gaps, gaps[1:])]
        paired = max(min(a, b) for a, b in zip(pairs, pairs[2:]))
        # A short catch-up interval occurs in two adjacent sums. When at
        # least three distinct exposures support the slower cadence, keep
        # that evidence within the same 400 ms bound as disjoint pairs.
        supported = max(paired, 2.*ordered[-3])
        limit = max(.25, min(limit, median(pairs)), min(.35, ordered[-2]+.025), min(.4, supported))
    return min(gaps) <= 0. or dt > limit + 1e-9
