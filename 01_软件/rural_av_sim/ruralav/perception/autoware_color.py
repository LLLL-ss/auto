"""Autoware traffic-light color classifier adapter.

The implementation follows TIER IV Autoware's ``ColorClassifier`` HSVConfig
defaults and morphology. It intentionally handles one ROI only. Detection,
group association, temporal confirmation, stop decisions and vehicle safety
remain in the shared pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ColorClassification:
    color: str
    confidence: float


class AutowareHSVClassifier:
    """Thin, dependency-light port of Autoware's HSV ColorClassifier."""

    _RANGES = (
        ("green", (50, 100, 150), (120, 200, 255)),
        ("yellow", (0, 80, 150), (50, 200, 255)),
        ("red", (160, 100, 150), (180, 255, 255)),
    )

    def __init__(self, *, max_confidence_area: float = 400.0):
        self.max_confidence_area = float(max_confidence_area)

    def classify(self, crop: np.ndarray) -> ColorClassification:
        if crop is None or crop.size == 0:
            return ColorClassification("unknown", 0.0)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        counts: dict[str, int] = {}
        for name, lo, hi in self._RANGES:
            mask = cv2.inRange(hsv, lo, hi)
            counts[name] = int(cv2.countNonZero(cv2.dilate(cv2.erode(mask, cross), None)))
        best = max(counts.values(), default=0)
        winners = [name for name, count in counts.items() if count == best]
        if len(winners) != 1 or best <= 0:
            return ColorClassification("unknown", 0.0)
        return ColorClassification(winners[0], min(1.0, best / self.max_confidence_area))

    def classify_box(self, image: np.ndarray, box) -> ColorClassification:
        height, width = image.shape[:2]
        left, top, right, bottom = (int(round(v)) for v in box)
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        if left >= right or top >= bottom:
            return ColorClassification("unknown", 0.0)
        return self.classify(image[top:bottom, left:right])

    def describe(self) -> dict:
        return {
            "name": "Autoware ColorClassifier HSV",
            "source": "autoware_traffic_light_classifier",
            "ranges": {
                name: {"lower": list(lo), "upper": list(hi)}
                for name, lo, hi in self._RANGES
            },
            "morphology": "3x3 cross erode then dilate",
        }


def hsv_color(crop: np.ndarray) -> tuple[str, float]:
    """Compatibility helper used by the offline replay comparison tool."""
    result = AutowareHSVClassifier().classify(crop)
    return result.color, result.confidence
