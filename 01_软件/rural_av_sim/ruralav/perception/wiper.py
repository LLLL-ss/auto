"""Detect transient dark windshield blades without modifying video pixels.

This is an observation mask, not a reconstructed scene. A blade is supported
by a long dark strip, a new negative temporal residual, and evidence on both
sides of the image. Stationary dark objects alone cannot trigger it. The first
frame after reset has no temporal evidence and is intentionally unmasked.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np



@dataclass(frozen=True)
class WiperObservation:
    mask: np.ndarray
    coverage: float = 0.
    confidence: float = 0.
    active: bool = False
    note: str = "未检测到雨刷遮挡"


class WiperOcclusion:
    """Find broad horizontal or tilted blade strips in the current frame.

    A bank of shallow shears makes an angled strip horizontal for testing; it
    does not alter the inference input. The returned mask covers only a current
    detected strip plus its blur margin and never persists over a clear frame.
    A road-spanning shadow can still resemble a blade; this heuristic is not a
    trained semantic wiper classifier and should be audited on new cameras.
    """
    def __init__(self, cfg, width, height):
        self.options = cfg.get("wiper", {})
        o = self.options
        self.width, self.height = int(width), int(height)
        self.enabled = bool(o.get("enabled", True))
        self.work_width = min(self.width, int(o.get("work_width", 640)))
        self.work_height = max(1, round(self.height*self.work_width/self.width))
        self.dark = float(o.get("dark_threshold", 55.))
        self.drop = float(o.get("min_dark_drop", 24.))
        self.span = float(o.get("min_span_ratio", .65))
        self.temporal_fraction = float(o.get("min_temporal_fraction", .35))
        self.max_band_height = float(o.get("max_band_height_ratio", .44))
        self.margin = int(o.get("dilation_px", 5))
        self.max_gap = float(o.get("max_gap_s", .5))
        self.max_coverage = float(o.get("max_coverage", .52))
        self.max_slope = float(o.get("max_slope", .5))
        self.min_changed_area = float(o.get("min_changed_area_ratio", .012))
        self.reference_max_age = float(o.get("reference_max_age_s", .20))
        self.reset()

    def reset(self):
        self.previous = self.previous_t = None
        self.reference_t = None
        self.last_result = self._empty("等待连续图像判断雨刷遮挡")

    def describe(self):
        return {"enabled": self.enabled, "method": "transient_dark_strip_with_two_side_support",
                "work_width": self.work_width, "input_pixels_modified": False,
                "first_frame_unmasked": True,
                "reference_max_age_s": self.reference_max_age,
                "note": "启发式当前遮挡掩码，不恢复被遮住的真实目标"}

    def _empty(self, note="未检测到雨刷遮挡"):
        return WiperObservation(np.zeros((self.height, self.width), np.uint8), note=note)

    @staticmethod
    def _row_fraction(values):
        """Compute per-row occupancy with OpenCV's native reduction."""
        if values.dtype == np.bool_:
            values = np.asarray(values, dtype=np.uint8)
        totals = cv2.reduce(values, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
        return totals/values.shape[1]

    @staticmethod
    def _runs(rows):
        selected = np.flatnonzero(rows)
        if not len(selected):
            return []
        return np.split(selected, np.where(np.diff(selected) > 1)[0]+1)

    def _flanked(self, gray, lo, hi, bottom=False):
        """Require the current dark core to have visible brighter shoulders.

        Temporal darkness alone also describes entering a forest shadow. A
        blade must form a local strip in this image. An opaque, nearly uniform
        core may blend into foliage on one side; a clipped bottom blade has
        only its upper shoulder available.
        """
        h, w = gray.shape
        original_lo, original_hi = lo, hi
        # Temporal support may cover only the entering edge of a moving blade.
        # Find its complete current dark body before looking for shoulders;
        # otherwise the supposed shoulder can still lie inside the real blade.
        edge = max(2, round(.10*w))
        dark = gray < self.dark
        body = ((self._row_fraction(dark) >= self.span)
                & (self._row_fraction(dark[:, :edge]) >= .35)
                & (self._row_fraction(dark[:, -edge:]) >= .35))
        while lo > 0 and body[lo-1]:
            lo -= 1
        while hi < h and body[hi]:
            hi += 1
        if (hi-lo)/h > self.max_band_height:
            return False
        a, b = max(0, round(.10*w)), min(w, round(.90*w))
        core = np.median(gray[lo:hi, a:b], axis=0)
        offset = self.margin+3
        above = gray[max(0, lo-offset-3):max(0, lo-offset), a:b]
        below = gray[min(h, hi+offset):min(h, hi+offset+3), a:b]
        contrast = max(16., self.drop*.75)
        # A body genuinely clipped by an image boundary has only one shoulder.
        # The existing narrow top-trim and temporal endpoint tests still apply.
        upper_support = (float(np.mean(np.median(above, axis=0)-core >= contrast))
                         if above.size else 0.)
        lower_support = (float(np.mean(np.median(below, axis=0)-core >= contrast))
                         if below.size else 0.)
        if bottom:
            return upper_support >= .45
        if hi == h:
            return False
        if upper_support >= .45 and lower_support >= .45:
            return True
        # An opaque blade can blend into dark foliage above it, while its
        # lower boundary remains unambiguous. Require several almost uniformly
        # black rows across the central span for this one-sided exception;
        # textured forest shade cannot pass merely by being generally dark.
        opaque = self._row_fraction(gray[original_lo:original_hi, a:b] < 12.)
        return bool(lower_support >= .45 and np.count_nonzero(opaque >= .85) >= 3)

    def _bottom_strip(self, gray, difference):
        """Admit a clipped lower blade with stricter, horizontal-only support.

        This exception never relaxes the top trim or shear endpoint rejection.
        The fixed geometric fractions restrict it to the bottom fifth of the
        image, with a wide newly dark core that actually reaches the lower edge.
        """
        h, w = gray.shape
        edge = max(2, round(.10*w))
        dark = gray < self.dark
        joint = dark & (difference >= self.drop)
        supported = ((self._row_fraction(dark) >= .80)
                     & (self._row_fraction(joint) >= .65)
                     & (self._row_fraction(joint[:, :edge]) >= .50)
                     & (self._row_fraction(joint[:, -edge:]) >= .50))
        for run in self._runs(supported):
            lo, hi = int(run[0]), int(run[-1])+1
            if len(run) < max(3, round(.01*h)) or hi != h or lo < .82*h:
                continue
            if not self._flanked(gray, lo, hi, bottom=True):
                continue
            soft = ((gray < min(100., self.dark+40.))
                    & (difference >= self.drop*.65))
            lower_limit = max(round(.80*h), lo-round(.08*h))
            while lo > lower_limit and soft[lo-1].mean() >= .65:
                lo -= 1
            lo = max(round(.80*h), lo-self.margin)
            mask = np.zeros((h, w), np.uint8)
            mask[lo:] = 255
            quality = float(joint[run].mean())
            return mask, float(np.clip(.5+.5*quality, 0., .99))
        return None, 0.

    def _strip(self, gray, difference):
        h, w = gray.shape
        dark = np.uint8(gray < self.dark)
        darker = np.uint8((difference >= self.drop) & (dark > 0))
        soft = np.uint8((gray < min(100., self.dark+40.)) & (difference >= self.drop*.65))
        changed_area = float(np.count_nonzero((dark > 0) & (darker > 0))/(h*w))
        if changed_area < self.min_changed_area or changed_area > self.max_coverage:
            return None, 0.
        edge = max(2, round(.10*w))
        best = None
        # Horizontal blades are common; the others cover tilted blades without
        # turning every dark local component into an obstruction.
        slopes = [0., *[value for step in np.arange(.05, self.max_slope+.001, .05)
                        for value in (step, -step)]]
        # Nearest-neighbor shear moves each changed pixel to one of the
        # two rows enclosing its projected y. Their combined population
        # bounds the support of any row, including half-pixel ties.
        sparse = 0. < changed_area < .10 and w + h < 16384 and self.max_slope <= 1.
        if sparse:
            points = cv2.findNonZero(darker).reshape(-1, 2)
            shift = np.float32((w-1)/2.) - points[:, 0].astype(np.float32)
            offsets = points[:, 1].astype(np.float32) + w
        for slope in slopes:
            if sparse and slope:
                bins = np.bincount((offsets + np.float32(slope)*shift).astype(np.int32))
                if (bins[1:] + bins[:-1]).max(initial=0) / w < self.temporal_fraction:
                    continue
            transform = np.array([[1., 0., 0.], [-slope, 1., slope*(w-1)/2.]], np.float32)
            shear = (lambda image: image) if slope == 0. else (
                lambda image: cv2.warpAffine(image, transform, (w, h), flags=cv2.INTER_NEAREST))
            # Both thresholds are required. The newly dark mask is
            # usually sparse, so reject unsupported slopes with one
            # native reduction before computing either edge or dark warp.
            t = shear(darker)
            temporal = self._row_fraction(t)
            rows = temporal >= self.temporal_fraction
            if not rows.any():
                continue
            changed_left = self._row_fraction(t[:, :edge])
            changed_right = self._row_fraction(t[:, -edge:])
            supported = (changed_left >= .12) & (changed_right >= .12)
            strong_edge = (temporal >= .65) & (np.maximum(changed_left, changed_right) >= .50)
            if not (rows & (supported | strong_edge)).any():
                continue
            d = shear(dark)
            fraction = self._row_fraction(d)
            left, right = self._row_fraction(d[:, :edge]), self._row_fraction(d[:, -edge:])
            rows &= (fraction >= self.span) & (left >= .35) & (right >= .35)
            if not rows.any():
                continue
            aligned_gray = None
            strong = (rows & ~supported & strong_edge & (fraction >= .98)
                      & (np.arange(h) - abs(slope)*(w-1)/2. >= .40*h))
            if strong.any():
                aligned_gray = shear(gray)
                supported[strong] = self._row_fraction(aligned_gray[strong] < 12.) >= .98
            rows &= supported
            if not rows.any():
                continue
            s = None
            # One- or two-row gaps from a specular stripe must not split a blade.
            rows = cv2.morphologyEx(rows.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                                   np.ones((3, 1), np.uint8))[:, 0] > 0
            for run in self._runs(rows):
                lo, hi = int(run[0]), int(run[-1])+1
                if hi-lo < 3 or (hi-lo)/h > self.max_band_height:
                    continue
                # Strip support must be local. A mostly dark frame, exposure
                # transition or tunnel is not classified as a narrow blade.
                # The test lives in sheared coordinates. Check BOTH original
                # endpoints too: a dark top trim must not become an apparently
                # interior slanted blade merely because the image was sheared.
                vertical_excursion = abs(slope)*(w-1)/2.
                if lo-vertical_excursion < .025*h or hi+vertical_excursion > .975*h:
                    continue
                quality = float(np.mean(fraction[lo:hi]) * np.mean(temporal[lo:hi]))
                if quality < .40:
                    continue
                if aligned_gray is None:
                    aligned_gray = cv2.warpAffine(gray, transform, (w, h), flags=cv2.INTER_NEAREST)
                if not self._flanked(aligned_gray, lo, hi):
                    continue
                # A bridge beam above the calibrated horizon moves upward as the
                # car approaches. Reject this candidate before choosing the best
                # strip so it cannot mask an obstruction lower in the image.
                if (slope == 0. and hi + 2*self.margin < .40*h
                        and hi-lo <= .04*h):
                    region = slice(lo+1, hi+round(.05*h))
                    reference = gray[region] + difference[region]
                    dark_rows = (reference < self.dark).mean(axis=1)
                    if np.any(np.convolve(dark_rows, np.ones(3)/3, mode='valid') >= .80):
                        continue
                # A shear that aligns the physical blade produces a longer
                # coherent dark band; a tiny crossing gets less support.
                score = quality*math.sqrt(hi-lo)/(1.+.1*abs(slope))
                if best is None or score > best[0]:
                    if s is None:
                        s = shear(soft)
                    expand = self._row_fraction(s)
                    min_lo, max_hi = max(0, lo-self.margin), min(h, hi+self.margin)
                    while lo > min_lo and expand[lo-1] > .52:
                        lo -= 1
                    while hi < max_hi and expand[hi] > .52:
                        hi += 1
                    best = (score, slope, lo, hi, quality)
            # Most windshield blades are almost horizontal. Strong aligned
            # support gives an inexpensive answer; tilted candidates use the
            # remainder of the bank only when that support is absent.
            if slope == 0. and best is not None and best[-1] > .70:
                break
        if best is None:
            return self._bottom_strip(gray, difference)
        _, slope, lo, hi, quality = best
        # Return the actual strip, not a bounding rectangle of the diagonal.
        yy, xx = np.indices((h, w), np.float32)
        flattened_y = yy-slope*(xx-(w-1)/2.)
        mask = np.uint8((flattened_y >= lo-self.margin) & (flattened_y <= hi+self.margin))*255
        if np.count_nonzero(mask)/mask.size > self.max_coverage:
            return None, 0.
        return mask, float(np.clip(.5+.5*quality, 0., .99))

    def update(self, image, t_s):
        if not isinstance(image, np.ndarray) or image.shape != (self.height, self.width, 3):
            raise ValueError("雨刷检测图像尺寸须与相机一致，且为BGR三通道")
        if not self.enabled:
            self.last_result = self._empty("雨刷遮挡抑制已关闭")
            return self.last_result
        if not math.isfinite(t_s):
            self.reset()
            return self.last_result
        if self.previous_t is not None and t_s == self.previous_t:
            return self.last_result
        if self.previous_t is not None and (t_s < self.previous_t or t_s-self.previous_t > self.max_gap):
            self.reset()
        gray = cv2.cvtColor(cv2.resize(image, (self.work_width, self.work_height)), cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0.)
        previous, previous_t, reference_t = self.previous, self.previous_t, self.reference_t
        self.previous, self.previous_t = gray, t_s
        # Outside a sweep every reference pixel has this same timestamp.
        self.reference_t = None
        if previous is None:
            self.last_result = self._empty("等待连续图像判断雨刷遮挡")
            return self.last_result
        # Even frozen pixels are at most as recent as the previous image.
        # An entirely expired reference gives zero temporal support everywhere.
        if t_s-previous_t > self.reference_max_age+1e-9:
            self.last_result = self._empty()
            return self.last_result
        difference = np.subtract(previous, gray, dtype=np.int16)
        # A previously clear reference can support a blade paused for a few
        # frames, but its timestamp never renews while the pixel stays hidden.
        # Once expired, an unchanged dark scene has no new temporal evidence.
        if reference_t is not None:
            expired = t_s-reference_t > self.reference_max_age+1e-9
            difference[expired] = 0
        mask, confidence = self._strip(gray, difference)
        if mask is None:
            self.last_result = self._empty()
            return self.last_result
        full = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        # A blade may remain in place for two or three consecutive frames.
        # Preserve the original reference time as well as its gray value, so
        # repeated dark frames cannot keep an old shadow active indefinitely.
        retain = mask > 0
        if reference_t is not None:
            retain &= ~expired
        self.previous[retain] = previous[retain]
        self.reference_t = np.full(gray.shape, t_s)
        self.reference_t[retain] = previous_t if reference_t is None else reference_t[retain]
        coverage = float(np.count_nonzero(full)/full.size)
        self.last_result = WiperObservation(full, coverage, confidence, True,
                                            "检测到当前雨刷遮挡；遮挡区域不作为直接观测证据")
        return self.last_result
