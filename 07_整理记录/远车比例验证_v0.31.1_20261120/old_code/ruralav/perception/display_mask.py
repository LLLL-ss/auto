"""Temporal stabilisation of the *displayed* drivable-area mask.

The per-frame mask is what geometry and guidance use and is not changed here.
On screen, however, it blinked: every wiper sweep blanked a strip of road for a
frame or two, and an occasional single bad segmentation frame removed half the
road and returned it on the next frame. The displayed mask is therefore a short
per-pixel memory of the recent per-frame masks:

- a pixel hidden by the wiper keeps its last displayed state (bounded time);
- a pixel changes state only after the observation has disagreed with what is
  shown for about two frames (hysteresis both ways), i.e. one frame of lag.

Detected vehicles are cut out of the result every frame by the caller, so an
object never lags. The memory is cleared on a seek or a time gap.
"""
from __future__ import annotations

import math

import numpy as np


class DisplayMaskStabilizer:
    def __init__(self, cfg):
        o = cfg.get("render", {}).get("mask_stability", {})
        self.enabled = bool(o.get("enabled", True))
        self.tau = float(o.get("tau_s", .08))
        self.on, self.off = float(o.get("on_level", .6)), float(o.get("off_level", .35))
        self.hold = float(o.get("wiper_hold_s", .5))
        self.max_gap = float(o.get("max_gap_s", .3))
        self.reset()

    def reset(self):
        self.level = self.shown = self.hidden_for = None
        self.last_t = None

    def update(self, mask, t, hidden=None):
        """mask: uint8 per-frame road mask (work resolution); hidden: bool wiper pixels or None."""
        if mask is None:
            self.reset()
            return None
        if not self.enabled:
            return mask.copy()
        observed = mask > 0
        if (self.level is None or self.level.shape != mask.shape or self.last_t is None
                or not math.isfinite(t) or not 0 < t-self.last_t <= self.max_gap):
            self.level = observed.astype(np.float32)
            self.shown = observed.copy()
            self.hidden_for = np.zeros(mask.shape, np.float32)
            self.last_t = t
            if hidden is not None:
                self.shown &= ~hidden
            return self.shown.astype(np.uint8)
        dt = t-self.last_t
        self.last_t = t
        alpha = 1.-math.exp(-dt/self.tau) if self.tau > 0 else 1.
        target = observed.astype(np.float32)
        if hidden is not None and hidden.any():
            self.hidden_for[hidden] += dt
            self.hidden_for[~hidden] = 0.
            # Under the blade nothing is observed: keep the last state for a
            # bounded time, then let it go.
            keep = hidden & (self.hidden_for <= self.hold)
            target = np.where(keep, self.level, target)
        else:
            self.hidden_for[:] = 0.
        self.level += alpha*(target-self.level)
        self.shown = (self.level >= self.on) | (self.shown & (self.level >= self.off))
        return self.shown.astype(np.uint8)
