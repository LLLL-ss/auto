"""Reference-path placement shared by paired and single-verge geometry.

``offset_ratio`` is a fraction of the full road width, measured rightward
from its centre. It is independent of turn direction and matches the
polynomial centreline tracker's ``centre - offset_ratio * width`` rule.
"""
from __future__ import annotations

import math

from ..config import ConfigError


def reference_fraction_from_left(cfg: dict) -> float:
    """Return the reference's fraction from the left boundary toward the right.

    Centre mode ignores the offset value. In keep-right mode the default
    offset of .25 gives .75 from the left boundary (the right lane centre).
    """
    settings = cfg["reference_path"]
    mode = settings["mode"]
    if mode == "center":
        return .5
    if mode != "keep_right":
        raise ConfigError(f"reference_path.mode={mode!r} 非法")
    try:
        ratio = float(settings["offset_ratio"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError("reference_path.offset_ratio 必须为有限数值") from exc
    if not math.isfinite(ratio):
        raise ConfigError("reference_path.offset_ratio 必须为有限数值")
    # Keep the same signed, full-width offset convention as CenterlineTracker;
    # current pavement support decides whether the requested path is usable.
    return .5 + ratio


def reference_fraction_from_edge(cfg: dict, *, edge_is_left: bool) -> float:
    """Return the inward width fraction from a known left or right road edge."""
    fraction = reference_fraction_from_left(cfg)
    return fraction if edge_is_left else 1. - fraction
