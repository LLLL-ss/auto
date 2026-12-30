"""Longitudinal braking model shared by camera visibility and signal approach."""
import math

# Includes processing, queueing and the age of any reused guidance.
MAX_CAMERA_AGE_S = .6


def braking_speed(span, reaction, decel):
    """Inverse of v*reaction + v²/(2*decel), including the zero-distance limit."""
    if span <= 0.:
        return 0.
    return 2.*span/(math.sqrt(reaction**2+2.*span/decel)+reaction)
