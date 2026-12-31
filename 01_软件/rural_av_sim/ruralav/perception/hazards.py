"""路面落石/大件障碍物检测：与通用检测器并行的第二个 YOLO 模型，只输出 rock / debris / object。

通用检测器（COCO 类别）不认识落石。这里的模型用本项目录像上的模型标注（未经人工核对）训练，
标注口径是“大到影响汽车通行、位于行车路面上的障碍物”。结果并入障碍物列表，之后与其他障碍物
走同一条链路（走廊判断、测距、行为建议）。

每帧都运行检测网络，不沿用上一帧的框。显示前做多帧确认：同一目标在最近 `window_frames` 帧中
至少 `confirm_frames` 帧被检出才显示，高置信度（`instant_conf`）的当帧显示。落石是静止物，
不计算尺度变化法 TTC。路面上的小型双色高反差区域另用 OpenCV 连通域分析，需要至少三帧
连续接近和纹理吻合，标为 contrast，分数 0 表示没有网络置信度。
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from ..config import camera_vision_active, resolve_path
from ..types import Obstacle
from .occlusion_support import box_overlap
from .pavement_patch import (complete_contact_width, edge_component, pavement_patch,
                            same_road_component, same_stopped_patch)
from .passing import consistent_outline, same_outline

log = logging.getLogger(__name__)

ID_BASE = 900000        # 与 ByteTrack 的编号分开


def _iou(a, b) -> float:
    w = min(a[2], b[2])-max(a[0], b[0])
    h = min(a[3], b[3])-max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.
    inter = w*h
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def _same_object(track_box, box) -> bool:
    """Association between consecutive frames. Far rocks are a dozen pixels and move by a
    comparable amount, so centre distance relative to size is used besides overlap."""
    if _iou(track_box, box) >= .2:
        return True
    tw, th = track_box[2]-track_box[0], track_box[3]-track_box[1]
    bw, bh = box[2]-box[0], box[3]-box[1]
    if not .4 <= (bw*bh)/max(tw*th, 1.) <= 2.5:
        return False
    dx = (box[0]+box[2]-track_box[0]-track_box[2])/2
    dy = (box[1]+box[3]-track_box[1]-track_box[3])/2
    return (dx*dx+dy*dy)**.5 <= .75*max(tw, th)+6.


def _appearance(img, box, *, minimum=10):
    # Only keep a small grayscale crop. Flat patches have no identity and
    # produce a spurious perfect correlation in normalized template matching.
    x, y, u, v = map(round, box)
    if min(u-x, v-y) < minimum or max(u-x, v-y) > 96:
        return None
    crop = cv2.cvtColor(img[y:v, x:u], cv2.COLOR_BGR2GRAY)
    patch = cv2.resize(crop, (16, 16), interpolation=cv2.INTER_AREA)
    return patch if patch.std() >= 7. else None


def _contrast_boxes(image, *, extend_near=False):
    """Compact two-tone regions on neutral pavement. No colour or map lookup."""
    h, w = image.shape[:2]
    if min(h, w) < 200:
        return
    top, left = round(.51*h), round(.21*w)
    # An approaching footprint may straddle the normal proposal boundary.
    # Read the entire outline and its asphalt ring, never a clipped blob.
    bottom = round(.90*h)
    roi = image[top:round(.95*h) if extend_near else bottom, left:w-left]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    _, saturation, value = cv2.split(hsv)
    # A reflective face touching a distinct coloured face. Neither
    # uniform road paint nor a grey patch can generate a proposal.
    bright = cv2.inRange(hsv, (0, 0, 182), (179, 60, 255))
    colour = cv2.inRange(hsv, (0, 65, 140), (179, 255, 255))
    if not cv2.countNonZero(colour):
        return
    mask = cv2.bitwise_or(bright, colour)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    scale = w/640
    # Bound the work on foliage and rough asphalt.
    if len(stats) > 1000:
        return
    for j in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 8):
        if not j:
            continue
        x, y, width, height, area = map(int, stats[j])
        if not (max(6, 7*scale) <= width <= 46*scale and max(3, 3*scale) <= height <= 26*scale
                and 1.15*height <= width <= 4.5*height and area >= .40*width*height):
            continue
        u, v = x+width, y+height
        pad = max(3, round(.25*width))
        if (x < pad or y < pad or u+pad > mask.shape[1] or v+pad > mask.shape[0]
                or y+top >= bottom):
            continue
        blob = labels[y:v, x:u] == j
        count = cv2.countNonZero(colour[y:v, x:u] * blob)
        # A thin, foreshortened face may cover just two pixels. Never
        # accept a single coloured speck at a road-marking boundary.
        if not max(2, .06*area) <= count <= .70*area:
            continue
        ring = (slice(y-pad, v+pad), slice(x-pad, u+pad))
        outside = np.ones(mask[ring].shape, bool)
        outside[pad:-pad, pad:-pad] = False
        if (np.mean(saturation[ring][outside] > 60) > .05
                or np.mean(mask[ring][outside] > 0) > .03
                or np.median(value[ring][outside]) > 168):
            continue
        yield complete_contact_width(image, (x+left, y+top, u+left, v+top))


def _outline(padded):
    """Strip only the three-pixel appearance ring from a component track."""
    x, y, r, b = padded
    return x+3, y+3, r-3, b-3


def _aligned_component(previous, current, minimum):
    """Require inverse offsets for the same one-pixel registration in both directions."""
    if min(previous.std(), current.std()) < 24.:
        return False
    offsets = []
    for patch, other in ((previous, current), (current, previous)):
        centre = other[1:-1, 1:-1]
        if centre.std() < 16.:
            return False
        scores = cv2.matchTemplate(patch, centre, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        if not peak >= minimum:
            return False
        offsets.append((x-1, y-1))
    (dx, dy), (u, v) = offsets
    return abs(dx)+abs(dy) == 1 and (u, v) == (-dx, -dy)


class _Track:
    __slots__ = ("tid", "box", "cls", "hits", "last_t", "shown", "previous", "patch", "turn_pending", "paired_outline")

    def __init__(self, tid, box, cls, t, window):
        self.tid, self.box, self.cls, self.last_t, self.shown = tid, box, cls, t, False
        self.hits = deque([True], maxlen=window)
        self.previous = self.patch = None
        self.turn_pending = False
        self.paired_outline = None

    def texture_matches(self, img, box, *, strict=False):
        """Validate a current measurement using only pixels inside the two boxes."""
        if self.patch is None:
            return False
        current = _appearance(img, box)
        if current is None:
            return False
        if cv2.matchTemplate(current, self.patch, cv2.TM_CCOEFF_NORMED)[0, 0] >= (.85 if strict else .75):
            return True
        # Allow a pixel of detector jitter, requiring stronger agreement
        # on the smaller template. A flat core cannot identify the object.
        core = self.patch[1:-1, 1:-1]
        reverse = current[1:-1, 1:-1]
        if core.std() < 7. or reverse.std() < 7.:
            return False
        forward = cv2.matchTemplate(current, core, cv2.TM_CCOEFF_NORMED).max()
        backward = cv2.matchTemplate(self.patch, reverse, cv2.TM_CCOEFF_NORMED).max()
        return min(forward, backward) >= .7 and max(forward, backward) >= (.85 if strict else .8)

    def reverses(self, box):
        """A fast lateral shift followed by a sudden return may be a different rock."""
        if self.previous is None:
            return False
        old, _ = self.previous
        x, _, u, _ = self.box
        prior_dx = (x+u-old[0]-old[2])/2
        dx = (box[0]+box[2]-x-u)/2
        return abs(prior_dx) >= u-x and abs(dx) > .4*(u-x) and dx*prior_dx < 0.

    def same_texture(self, img, box, name, t):
        """Verify a large shift of a small confirmed detection against its last crop."""
        if (name != self.cls or self.patch is None or not self.hits[-1]
                or not 0. < t-self.last_t <= .25):
            return False
        x, y, u, v = self.box
        w, h = u-x, v-y
        if not (.85*w <= box[2]-box[0] <= 1.5*w and .8*h <= box[3]-box[1] <= 1.5*h
                and abs(box[0]-x) <= 2.25*w and -.4*h <= (box[1]+box[3]-y-v)/2 <= 2.*h):
            return False
        return self.texture_matches(img, box)

    def turning_match(self, img, box, t):
        """Check lateral motion using current texture and measured displacements."""
        if self.patch is None or not 0. < t-self.last_t <= .25:
            return False
        x, y, u, v = self.box
        w, h = u-x, v-y
        dx, dy = (box[0]+box[2]-x-u)/2, (box[1]+box[3]-y-v)/2
        if not (.85*w <= box[2]-box[0] <= 1.5*w and .8*h <= box[3]-box[1] <= 1.5*h
                and .7*w <= abs(dx) <= 2.5*w and -h <= dy <= 2.*h):
            return False
        if self.previous is None:
            return (not self.shown and w <= abs(dx) <= 2.25*w and not _same_object(self.box, box)
                    and self.texture_matches(img, box, strict=True))
        old, stamp = self.previous
        if not 0. < self.last_t-stamp <= .25:
            return False
        scale = (t-self.last_t)/(self.last_t-stamp)
        prior_dx = scale*(x+u-old[0]-old[2])/2
        prior_dy = scale*(y+v-old[1]-old[3])/2
        if not (.6 <= scale <= 1.6 and dx*prior_dx > 0.):
            return False
        # The footprint accelerates near the edge of the image. Require
        # a previous fast step and a stronger match outside the usual gate.
        fast = abs(dx) > 2.25*w or abs(dx-prior_dx) > .55*w
        if fast and (not self.shown or abs(prior_dx) < 1.5*w or abs(dx-prior_dx) > .5*abs(prior_dx)):
            # At a high sampling rate, successive intervals may contain
            # one or two motion steps. Check both directions of the
            # texture match and keep this exception on an established ID.
            if not (self.shown and t-self.last_t <= .1 and self.last_t-stamp <= .1
                    and .35*w <= abs(prior_dx) <= .9*w and .9*w <= abs(dx) <= 1.6*w
                    and abs(dy-prior_dy) <= .8*h and abs(dx-prior_dx) <= .85*w):
                return False
        # Pitch may reverse vertical motion on a turn. In that case require
        # close lateral agreement and the stronger template check.
        pitch = dy < -.5*h or abs(dy-prior_dy) > h
        if pitch and (abs(dx-prior_dx) > .5*w or abs(dy-prior_dy) > 2.*h):
            return False
        return self.texture_matches(img, box, strict=fast or pitch or not self.shown)

    def compact_step(self, box, t):
        """A low, growing footprint can travel almost its height between samples."""
        x, y, u, v = self.box
        w, h = u-x, v-y
        if not (self.hits[-1] and 0. < t-self.last_t <= .35
                and w < box[2]-box[0] <= 1.4*w and h < box[3]-box[1] <= 1.4*h
                and abs(box[0]+box[2]-x-u) <= .5*w and 0. < box[3]-v <= 1.1*h):
            return False
        if self.previous is None:
            return not self.shown and len(self.hits) == 1
        old, stamp = self.previous
        if old[3] >= v or not 0. < self.last_t-stamp <= .35:
            return False
        scale = (t-self.last_t)/(self.last_t-stamp)
        predicted = tuple(cur+scale*(cur-prev) for cur, prev in zip(self.box, old))
        return .6 <= scale <= 1.6 and _iou(predicted, box) >= .45

    def registered_growth(self, image, previous, box, t, max_gap):
        """Associate only an expanding, unpublished three-view component."""
        if (self.tid is not None or self.previous is None or len(self.hits) < 2
                or not all(self.hits) or not .05 <= t-self.last_t <= min(.35, max_gap)):
            return False
        prior, before = self.previous
        if not .05 <= self.last_t-before <= min(.35, max_gap):
            return False
        a, top, r, b = self.box
        old = a+3, top+3, r-3, b-3
        x, y, u, v = box
        width, height = prior[2]-prior[0]-6, prior[3]-prior[1]-6
        if (not 10 <= width <= r-a-6 <= u-x <= 2*width
                or not 4 <= height <= b-top-6 <= v-y <= 2*height
                or u-x < width+2 or v-y <= height
                or min(v-old[3], b-prior[3]) < 3 or v-prior[3]+3 < 7
                or abs(x+u-a-r) > width):
            return False
        return same_road_component(image, previous, box, old)

    def settled_texture(self, box, patch, t, *, padding):
        """Retain an already published component as its approach comes to rest.

        This match cannot initiate a track or recover it after a miss. Compare
        the measured component without the alignment ring for the overlap test.
        The public measurement remains the new box with no neural score.
        """
        if (self.tid is None or self.previous is None or self.patch is None
                or not 0. < t-self.last_t <= .35 or not self.hits[-1]):
            return False
        x, y, u, v = self.box
        a, b, r, s = box
        width, height = u-x-2*padding, v-y-2*padding
        if (height < 6 or width < 10 or abs(r-a-(u-x)) > 2 or abs(s-b-(v-y)) > 2
                or abs(a+r-x-u) > .3*width or not -2 <= s-v <= .65*height):
            return False
        overlap = _iou((x+padding, y+padding, u-padding, v-padding),
                       (a+padding, b+padding, r-padding, s-padding))
        return bool(overlap >= .25 and np.isfinite(patch).all()
                    and (cv2.matchTemplate(patch, self.patch, cv2.TM_CCOEFF_NORMED)[0, 0] >= .9
                         or (overlap >= .4 and _aligned_component(self.patch, patch, .94))))

    def growing_texture(self, box, patch, t, *, padding=0, takeover=False, near_edge=False):
        """Two successive downward steps and net growth before a weak start."""
        x, y, u, v = self.box
        w, h = u-x, v-y
        nw, nh = box[2]-box[0], box[3]-box[1]
        dx, dy = (box[0]+box[2]-x-u)/2, box[3]-v
        # Rounding at camera resolution can quantise one of two width
        # increases to zero. Keep the net growth, texture and motion tests.
        elapsed = t-self.last_t
        if not (0. < elapsed <= .40 and w <= nw <= 1.5*w and .85*h <= nh <= 1.6*h
                and .3*h <= dy):
            return False
        expanding = abs(dx) > .6*w or dy > 2.6*h
        if self.previous is not None:
            old, stamp = self.previous
            dt = self.last_t-stamp
            if dt <= 0.:
                return False
            ratio = elapsed/dt
            # A camera can deliver a short exposure interval followed by
            # a much longer one during braking. Compare the direction of
            # the two measured displacements independently of their rate.
            # A large change in rate needs a fresh neural box, or two
            # previously identical (pixel-quantised) component sizes.
            if (padding and self.tid is not None and self.hits[-1] and not near_edge
                    and not expanding and .075 <= dt and elapsed <= .35 and 1.8 < ratio <= 3.
                    and w < nw and h < nh and old[3] < v and dy <= 1.5*h
                    and (takeover or (old[2]-old[0] == w and old[3]-old[1] == h))):
                prior_dx = .5*(x+u-old[0]-old[2])
                advance = dy/(v-old[3])
                if (prior_dx*dx > 0. and .65*ratio <= advance <= 1.5*ratio
                        and abs(dx-ratio*prior_dx) <= 2.
                        and cv2.matchTemplate(patch, self.patch, cv2.TM_CCOEFF_NORMED)[0, 0] >= .90):
                    return True
        # A close approach over a longer interval can span several box
        # heights. The network must independently corroborate this jump.
        long_takeover = (expanding and takeover and self.previous is not None
                         and 1.8 < ratio <= 2.5 and 1.2*w <= nw)
        if near_edge or long_takeover:
            # Only maintain an already published, approaching component.
            # At the bottom edge require perspective-consistent movement
            # on both axes and a strong match in this exposure.
            if (not padding or self.tid is None or self.previous is None
                    or elapsed > .35 or nw <= w or nh <= h or abs(dx) > .6*nw or dy > 2.6*nh):
                return False
            if not (dt <= .35 and (long_takeover or .5 <= ratio <= 1.8)
                    and old[3] < v and old[2]-old[0] < w and old[3]-old[1] < h):
                return False
            ratio *= (nw-2*padding)/(w-2*padding)
            prior_dx = (x+u-old[0]-old[2])/2
            return (abs(dy-ratio*(v-old[3])) <= .4*h
                    and abs(dx-ratio*prior_dx) <= .16*w and dx*prior_dx >= 0.
                    and cv2.matchTemplate(patch, self.patch, cv2.TM_CCOEFF_NORMED)[0, 0]
                    >= (.90 if near_edge else .88))
        # A slow exposure can maintain an already published component,
        # never start a new one or bridge a miss. Require growth on both
        # axes and strong current texture in addition to the motion tests.
        delayed = elapsed > .35
        if delayed and not (padding and self.tid is not None and self.previous is not None
                            and not expanding and nw > w and nh > h
                            and 0. < self.last_t-self.previous[1] <= .35):
            return False
        if expanding:
            # A close object moves faster as its apparent width increases.
            # Only bridge into a measured detector box, never originate or
            # publish a larger contrast-only step. Retain the normal limits
            # on direction and acceleration below.
            if not (takeover and padding and self.tid is not None and self.previous is not None
                    and 1.2*w <= nw and nh > h and abs(dx) <= .6*nw and dy <= 2.6*nh):
                return False
        uneven_step = False
        quantized = False
        level_height = False
        if self.previous is not None:
            if not .5 <= ratio <= 1.8 and not expanding and padding and self.tid is not None:
                # A skipped exposure changes the interval on both sides
                # of the gap. Only continue a published component.
                # For steady approach the displacement per second scales
                # with the product of the two apparent widths at each step.
                old_width = old[2]-old[0]-2*padding
                # A brief interval can quantise height to the same row
                # count. Require widening, consistent motion and stronger
                # texture on the following longer exposure.
                level_height = (old[3]-old[1] == h and dt <= .12 and ratio > 1.8
                                and h-2*padding <= 10 and nh >= h+2
                                and dx*(x+u-old[0]-old[2]) > 0.)
                if not (1./3. <= ratio <= 3. and 0 < old_width < w-2*padding < nw-2*padding
                        and (old[3]-old[1] < h or level_height) and h < nh and old[3] < v):
                    return False
                if ratio < .5 and (dt > .35 or dx*(x+u-old[0]-old[2]) < 0.):
                    return False
                ratio *= (nw-2*padding)/old_width
                if (abs(dy-ratio*(v-old[3])) > .5*h
                        or abs(dx-ratio*(x+u-old[0]-old[2])/2) > .18*w):
                    return False
                uneven_step = True
            elif not .5 <= ratio <= 1.8:
                return False
            elif (padding and self.tid is None and not expanding and ratio > 1.
                  and dy > 2.*ratio*(v-old[3])):
                # The first two tiny components can round to the same
                # dimensions. On the first resolved growth, account for
                # perspective and at most one pixel per measured edge.
                width = w-2*padding
                prior_dx = (x+u-old[0]-old[2])/2
                if not (old[2]-old[0] == w and old[3]-old[1] == h and 0 < width <= 12
                        and 0 < h-2*padding <= 5 and nw-2*padding >= 1.25*width
                        and nh > h and v-old[3] >= 3 and dx*prior_dx > 0.):
                    return False
                ratio *= (nw-2*padding)/width
                if (abs(dy-ratio*(v-old[3])) > 2.*ratio+2.
                        or abs(dx-ratio*prior_dx) > ratio+1.):
                    return False
                quantized = True
            if expanding:
                # The padding is a fixed alignment border, not part of the
                # measured object. Scale both motion components together.
                prior_dx = (x+u-old[0]-old[2])/2
                if (w <= 2*padding or old[2]-old[0] >= w or old[3] >= v
                        or dx*prior_dx <= 0. or old[3]-old[1] >= h):
                    return False
                ratio *= (nw-2*padding)/(w-2*padding)
            # The alignment ring has fixed width. Measure relative growth
            # on the component itself, including at least two new columns.
            growth = nw-(old[2]-old[0])
            # Once a component has been published, a single extra column
            # and an increase in height can maintain it. Never borrow a
            # detector track's ID or reuse this for an initial confirmation.
            continuing = (padding and self.tid is not None and growth == 1
                          and nw > w and nh > h and nw-2*padding <= 15)
            enlarged = growth >= .15*(old[2]-old[0]-2*padding) and (not padding or growth >= 2)
            if not ((continuing or enlarged) and nh > old[3]-old[1]
                    and .45 <= dy/((v-old[3])*ratio) <= 2.
                    and abs(dx-ratio*(x+u-old[0]-old[2])/2) <= .35*w):
                return False
        correlation = cv2.matchTemplate(patch, self.patch, cv2.TM_CCOEFF_NORMED)[0, 0]
        if delayed:
            return bool(correlation >= .90)
        if quantized:
            return bool(correlation >= .86)
        if uneven_step:
            return bool(correlation >= (.90 if level_height else .84))
        if expanding:
            return bool(correlation >= .88)
        if correlation >= .75:
            return True
        # A weak raw match can only maintain an existing two-tone track.
        # Demand growth on both axes and symmetric texture registration.
        if (padding and self.tid is not None and self.previous is not None and self.hits[-1]
                and nw > w and nh > h and .60 <= correlation and elapsed <= .35
                and _aligned_component(self.patch, patch, .85)):
            return True
        # One shifted column is a large fraction of a distant box. Only
        # the final vote may use a bidirectional one-pixel alignment.
        if self.previous is None or min(self.patch.std(), patch.std()) < 30.:
            return False
        inner, other = self.patch[1:-1, 1:-1], patch[1:-1, 1:-1]
        return (min(inner.std(), other.std()) >= 16.
                and min(cv2.matchTemplate(patch, inner, cv2.TM_CCOEFF_NORMED).max(),
                        cv2.matchTemplate(self.patch, other, cv2.TM_CCOEFF_NORMED).max()) >= .76)

    def growing_step(self, img, box, t):
        """Check a disjoint, high-confidence footprint moving down the image."""
        if not (self.shown and self.hits[-1] and self.patch is not None
                and 0. < t-self.last_t <= .35):
            return False
        x, y, u, v = self.box
        w, h = u-x, v-y
        nw, nh = box[2]-box[0], box[3]-box[1]
        dx, dy = (box[0]+box[2]-x-u)/2, box[3]-v
        # A rounded edge can move half a pixel on the first wide step.
        # Keep both the original growth requirement and a stronger image
        # check when the extra half pixel is needed to resolve the width.
        rounded = nw < 1.15*w
        if not (y > img.shape[0]*.5 and 8. <= h <= 24. and 1.5*h <= w <= 4.*h
                and 1.15*w <= nw+.5 and nw <= 1.5*w and 1.2*h <= nh <= 1.9*h
                and abs(dx) <= .6*w and box[1] > v and 1.5*h <= dy <= 2.*nh):
            return False
        if self.previous is None:
            # With only one prior detection there is no velocity estimate.
            # Require a fresh first hit and a close match across the whole box.
            if len(self.hits) != 1 or nh > 1.6*h:
                return False
            current = _appearance(img, box)
            return (current is not None and min(current.std(), self.patch.std()) >= (30. if rounded else 16.)
                    and cv2.matchTemplate(current, self.patch, cv2.TM_CCOEFF_NORMED)[0, 0]
                    >= (.95 if rounded else .90))
        if rounded:
            return False
        old, stamp = self.previous
        dt = self.last_t-stamp
        old_width = old[2]-old[0]
        if not (0. < dt <= .35 and .6 <= (t-self.last_t)/dt <= 1.6 and 0. < old_width < w
                and old[3]-old[1] < h and old[3] < v):
            return False
        # For a fixed object, displacement per second scales with the
        # product of the two apparent widths at each interval.
        ratio = (t-self.last_t)/dt*nw/old_width
        prior_dx = (x+u-old[0]-old[2])/2
        if dx*prior_dx < 0. or abs(dx-ratio*prior_dx) > .16*w:
            return False
        if abs(dy-ratio*(v-old[3])) <= .4*h:
            return self.texture_matches(img, box, strict=True)
        # Foreshortening changes the lower edge faster than the centre.
        # Allow one pixel of centre quantisation only for a textured,
        # growing track with a consistent two-dimensional direction.
        prev_y = (y+v-old[1]-old[3])*.5
        cur_y = (box[1]+box[3]-y-v)*.5
        if (not .0 < prev_y < cur_y or nh/h <= nw/w or abs(prior_dx) < .15*w
                or abs(cur_y-ratio*prev_y) > .4*h+1.
                or abs(dx*prev_y-prior_dx*cur_y) > .08*prev_y*cur_y):
            return False
        current = _appearance(img, box)
        return (current is not None and min(current.std(), self.patch.std()) >= 16.
                and cv2.matchTemplate(current, self.patch, cv2.TM_CCOEFF_NORMED)[0, 0] >= .90)

    def approaching(self, box, name, t, img=None):
        """Match an already visible, growing footprint across two short intervals."""
        if (not self.shown or name != self.cls or self.previous is None
                or not self.hits[-1] or not 0. < t-self.last_t <= .35):
            return False
        old, stamp = self.previous
        if not 0. < self.last_t-stamp <= .35:
            return False
        # Only accept forward motion with consistent expansion on both axes.
        x, y, u, v = self.box
        w, h = u-x, v-y
        nw, nh = box[2]-box[0], box[3]-box[1]
        if not (old[3] < v < box[3] and old[2]-old[0] < w < nw <= 1.55*w
                and old[3]-old[1] < h < nh <= 1.9*h and h >= 8.):
            return False
        scale = (t-self.last_t)/(self.last_t-stamp)
        if not .6 <= scale <= 1.6:
            return False
        # Extrapolation associates IDs only. Range and the published box
        # always come from this exposure, never a prediction.
        projected = tuple(cur+scale*(cur-prev) for cur, prev in zip(self.box, old))
        if nh <= 1.65*h and _iou(projected, box) >= .30:
            return True
        # Close to the camera, vertical speed increases with apparent
        # width. Require a matching texture as well as a consistent step.
        advance = scale*(nw/w)*(v-old[3])
        return (img is not None and w >= 1.5*h and .8*h < advance < 3.5*h
                and abs(box[3]-v-advance) <= .75*h
                and abs(box[0]+box[2]-projected[0]-projected[2]) <= .45*w
                and self.texture_matches(img, box))


def _exposure_pairs(tracks, found, img, t, conf, confirm, instant):
    """Reserve unique matches before a neighbour can take the current vote."""
    visible = [k for k in tracks if k.hits[-1] and k.patch is not None
               and ((k.shown and (k.previous is not None or len(k.hits) == 1))
                    or (not k.shown and confirm >= 3 and (len(k.hits) == 1 or k.turn_pending)))]
    if not visible and len(tracks) < 2:
        return {}
    candidates = {}
    blocked = set()
    stationary = set()
    protected = set()
    for i, (box, _, name, _) in enumerate(found):
        for k in tracks:
            if not k.hits[-1]:
                continue
            overlap = _iou(k.box, box)
            if overlap >= .3:
                blocked.add(i)
                stationary.add(k)
                # A nearby track can reach this box by centre distance alone.
                # Preserve a confirmed, same-class footprint even when its
                # neighbour was stronger before a brief occlusion.
                if k.shown and k.cls == name and overlap >= .5:
                    candidates.setdefault(k, []).append(i)
            if visible and k.shown and _same_object(k.box, box):
                protected.add(i)
    for k in visible:
        if k in stationary:
            continue
        for i, (box, score, name, compact) in enumerate(found):
            if (i not in blocked and (k.shown or i not in protected)
                    and name == k.cls and not compact and score >= conf
                    and (k.turning_match(img, box, t)
                         or (score >= instant and i not in protected and k.growing_step(img, box, t)
                             and not any(j != i and _iou(box, other[0]) > 0.
                                         for j, other in enumerate(found))))):
                candidates.setdefault(k, []).append(i)
    # A match must be unique in both directions.
    return {k: ids[0] for k, ids in candidates.items() if len(ids) == 1
            and not any(ids[0] in other for key, other in candidates.items() if key is not k)}


def simulator_paper(img, box, cls, score):
    """Small pale scraps on the near CARLA road. Keep raised, dark or uncertain shapes."""
    if cls != 'object' or score >= .8 or img.shape[:2] != (480, 640):
        return False
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    if not (300 <= y and bottom <= 425 and 6 <= h <= 26 and 12 <= w <= 44
            and 1.35*h <= w <= 4*h and x > 1 and right < 638):
        return False
    patch = img[y:bottom, x:right]
    low, high = patch.min(axis=2), patch.max(axis=2)
    white = (low >= 170) & (high-low <= 45)
    # The white face occupies part of a box with grey asphalt around it.
    # Reject dark edges/shadows, painted solid blocks and tall components.
    if not .22 <= white.mean() <= .68 or np.mean(low < 65) > .04:
        return False
    rows, cols = np.nonzero(white)
    return bool(np.ptp(cols) >= .60*w and np.ptp(rows) <= .65*w
                and np.mean((low >= 75) & (high <= 155) & (high-low <= 35)) >= .20)


def _ground_row_shift(image, previous, transform, x, y, w, h, *, preceding_shift=0):
    """Estimate small pitch residuals from two independent strips of road."""
    # Across a longer baseline the two strips may move one more row
    # in the same direction. Never extrapolate from the lid itself.
    pad = 4 if abs(preceding_shift) == 2 else 3
    if (x-w < pad or x+2*w+pad > image.shape[1] or y < pad or y+h+pad > image.shape[0]
            or w < 32 or h < 12):
        return 0
    local = np.array([[1., 0., pad-x+w], [0., 1., pad-y], [0., 0., 1.]]) @ transform
    aligned = cv2.warpPerspective(previous, local, (3*w+2*pad, h+2*pad))
    offsets = []
    for j in (0, 2*w):
        patch = cv2.cvtColor(image[y:y+h, x-w+j:x+j], cv2.COLOR_BGR2GRAY)
        search = cv2.cvtColor(aligned[:, j:j+w+2*pad], cv2.COLOR_BGR2GRAY)
        if patch.std() < 5. or search.min() == 0:
            return 0
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score < .75 or abs(u-pad) > 2 or abs(v-pad) >= pad:
            return 0
        if abs(v-pad) == 3 and abs(pad-v-preceding_shift) != 1:
            return 0
        offsets.append((u-pad, pad-v))
    (lx, ly), (rx, ry) = offsets
    return ly if ly == ry and abs(lx+rx) <= 1 else 0


def _radial_row_shift(image, previous, transform, x, y, w, h):
    """Check a small scale residual on the two road strips beside a lid.

    A longer baseline taken while braking can project both lane edges
    slightly too far outwards. Measure at the same depth on either side.
    A translation, one-sided match or common camera pan is not a scale cue.
    """
    pad = 4
    if (w < 32 or h < 24 or x-w < pad or x+2*w+pad > image.shape[1]
            or y < pad or y+h+pad > image.shape[0]):
        return 0
    y += h//4
    h //= 2
    shifts = []
    for left in (x-w, x+w):
        local = np.array([[1., 0., pad-left], [0., 1., pad-y], [0., 0., 1.]]) @ transform
        aligned = cv2.warpPerspective(previous, local, (w+2*pad, h+2*pad))
        search = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        patch = cv2.cvtColor(image[y:y+h, left:left+w], cv2.COLOR_BGR2GRAY)
        if patch.std() < 12. or search.min() == 0:
            return 0
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score < .85 or max(abs(u-pad), abs(v-pad)) >= pad:
            return 0
        shifts.append((pad-u, pad-v))
    (lx, ly), (rx, ry) = shifts
    if (lx*rx >= 0 or ly*ry <= 0 or rx*ry <= 0 or abs(lx+rx) > 1 or abs(ly-ry) > 1
            or min(abs(ly), abs(ry)) > 2 or max(abs(lx+ly), abs(rx-ry)) > 1):
        return 0
    return min((ly, ry), key=abs)


def same_stopped_cover(image, anchor, box, ob, camera):
    """Compare against the last verified moving footprint, never an updated box."""
    from .cover_geometry import vision_cover_box

    overlap = _iou(box, ob.box)
    if overlap >= .9:
        return True
    if overlap < .8 or anchor.shape != image.shape:
        return False
    # Brake pitch and a different amount of trailing asphalt can change
    # the detector's box. Measure the plate itself in both exposures.
    # Only textured road outside the padded area may shift the reference.
    old = vision_cover_box(anchor, replace(ob, box=box), camera)
    now = vision_cover_box(image, ob, camera)
    if not old or not now:
        return False
    x, y, u, v = map(round, box)
    pad = max(4, round(.1*(u-x)))
    dy = _ground_row_shift(image, anchor, np.eye(3), x-pad, y-pad,
                           u-x+2*pad, v-y+2*pad)
    if not dy:
        return False
    a, b, c, d = old
    return _iou((a, b+dy, c, d+dy), now) >= .9


def pavement_cover(image, previous, pavement, ob, obstacles, camera, transform, *, older=(),
                   _preceding_shift=0, _long_baseline=False):
    """Check a closed lid twice and require independent motion on the ground plane."""
    # Only the calibrated RGB geometry is shared with the older reviewer.
    # No simulator metadata or actor projection participates in this check.
    from .cover_geometry import _matches_cover, vision_cover_box

    if (ob.cls != 'object' or ob.track_id is None or not 0. < ob.score < .75
            or ob.detection_source != 'detector' or ob.observation_age_s != 0.
            or ob.classification_source != 'detector' or ob.original_cls not in ('', 'object')
            or ob.wiper_overlap or ob.wiper_contact_occluded or not camera.calibrated
            or previous is None or previous.shape != image.shape or pavement is None
            or transform is None or not np.isfinite(transform).all() or not np.isfinite(ob.box).all()):
        return False

    def closed_lid(frame, target, *, motion_review=False):
        # A directly measured footprint has no upper pixel-size limit.
        # The second check handles boxes that include trailing asphalt.
        if _matches_cover(frame, target.box, camera):
            return target.box
        return vision_cover_box(frame, target, camera, motion_review=motion_review)

    l, t, r, b = map(round, ob.box)
    pad = max(4, round(.1*(r-l)))
    x, y, right, bottom = l-pad, t-pad, r+pad, b+pad
    h, w = image.shape[:2]
    if min(x, y) < 0 or right >= w or bottom >= h:
        return False
    plate = closed_lid(image, ob, motion_review=True)
    if not plate:
        return False
    if any(other is not ob and other.box[0] < right and other.box[2] > x
           and other.box[1] < bottom and other.box[3] > y for other in obstacles):
        return False
    ph, pw = pavement.shape
    support = pavement[y*ph//h:bottom*ph//h+1, x*pw//w:right*pw//w+1]
    if not support.size or not np.all(support >= .95):
        return False
    current = image[y:bottom, x:right]
    # Obstructions can lie between the sampled rings or on the trailing
    # edge. Require the whole footprint to be neutral with no dark cluster.
    def obstructed(patch):
        suspect = (patch.min(axis=2) < 65) | (np.ptp(patch, axis=2) > 36)
        # Reflected padding counts a pair of speckles on the penultimate
        # row twice. Only measured pixels can establish a four-pixel cluster.
        return cv2.boxFilter(suspect.astype(np.uint8), -1, (3, 3), normalize=False,
                             borderType=cv2.BORDER_CONSTANT).max() >= 4

    if obstructed(current):
        return False
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError:
        return False
    # Match the measured plate across exposures. Projecting the asphalt
    # allowance as part of the lid biases its width under perspective.
    # Pavement, obstruction and overlap checks still span the padded box.
    left, top, far_right, base = plate
    corners = np.float32([[[left, top], [far_right, top], [left, base], [far_right, base]]])
    prior = cv2.perspectiveTransform(corners, inverse)[0]
    if not np.isfinite(prior).all():
        return False
    # Keep the same minimum inspection window used by vision_cover_box.
    # The contour must still be measured independently on the older frame.
    u, v = prior.min(axis=0)
    r_max, b_max = prior.max(axis=0)
    prior_box = (u, v, r_max, max(b_max, v+12.))
    if not closed_lid(previous, replace(ob, box=prior_box)):
        return False

    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    level, _ = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_OTSU)
    face = gray > level

    def overlap(patch):
        match = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) > level
        return np.count_nonzero(face & match) / max(1, np.count_nonzero(face | match))

    local = np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]]) @ transform
    predicted = cv2.warpPerspective(previous, local, (right-x, bottom-y))
    # An unchanged image (including at a standstill) cannot establish relief.
    if obstructed(predicted):
        return False
    shift = 0
    if overlap(predicted) < .75:
        # Only road texture outside the box may compensate for camera
        # pitch. Keep the same spatial, relief and obstruction thresholds.
        shift = _ground_row_shift(image, previous, transform, x, y, right-x, bottom-y,
                                  preceding_shift=_preceding_shift)
        if not shift and _long_baseline and not _preceding_shift:
            # Only after the immediately preceding lid passed the full
            # ground-plane check. Preserve the same overlap and shadow veto.
            shift = _radial_row_shift(image, previous, transform, x, y, right-x, bottom-y)
        if not shift:
            return False
        local[1] += shift*local[2]
        corrected = cv2.warpPerspective(previous, local, (right-x, bottom-y))
        if obstructed(corrected) or overlap(corrected) < .75:
            return False
    if overlap(previous[y:bottom, x:right]) <= .55:
        return True
    # Both consecutive outlines already agree with the ground motion.
    # The longer baseline must independently pass the complete test,
    # including the original parallax threshold. Consume the bounded
    # history in order, never skipping a contradictory intervening lid.
    if not older:
        return False
    frame, warp = older[0]
    return pavement_cover(image, frame, pavement, ob, obstacles, camera, warp, older=older[1:],
                          _preceding_shift=shift, _long_baseline=True)


class HazardDetector:
    def __init__(self, cfg: dict, device: str):
        o = cfg["obstacles"]["hazards"]
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT

        w = resolve_path(o["weights"])
        if not w.exists():
            raise FileNotFoundError(f"落石检测权重不存在：{w}")
        self.model = YOLO(str(w))
        self.names = self.model.names
        want = set(o.get("classes") or self.names.values())
        self.class_ids = [i for i, n in self.names.items() if n in want]
        self.imgsz = int(o.get("imgsz", 1280))
        self.conf = float(o.get("conf", .25))                 # 新目标门槛
        self.low_conf = float(o.get("low_conf", .10))         # 已有目标的延续门槛
        self.instant = float(o.get("instant_conf", .50))
        self.confirm = int(o.get("confirm_frames", 3))
        self.window = int(o.get("window_frames", 5))
        self.max_gap = float(o.get("max_gap_s", .40))
        self.min_side = float(o.get("min_side_px", 8.))
        from .inference import prepare_detector
        self.device = prepare_detector(self.model, device)
        self.half = device == "cuda" and bool(o.get("fp16", True))
        self.graph_enabled = (device == "cuda" and camera_vision_active(cfg)
                              and bool(cfg["obstacles"].get("cuda_graph", True)))
        self.inference = None
        self.precision = ({"quantize": 16 if self.half else 32} if "quantize" in DEFAULT_CFG_DICT
                          else {"half": self.half})
        self.tracks: list[_Track] = []
        self.pending_small = []
        self.contrast_tracks = []
        self.contrast_image = None
        self.next_id = ID_BASE
        self.last_t = None

    def reset(self) -> None:
        self.tracks = []
        self.pending_small = []
        self.contrast_tracks = []
        self.contrast_image = None
        self.last_t = None

    @staticmethod
    def _first_publication(track, component, prior_network, *, aligned=False, images=None):
        """A provisional detector track must agree on the preceding exposure too."""
        if track not in prior_network:
            if len(track.hits) != 1:
                return False
            current = _outline(component.box)
            if _iou(current, track.box) >= .75:
                return True
            # A single strong neural observation may include more ground
            # below the face. Require continuity on both road flanks before
            # transferring an ID. The new detector retains its full extent.
            if not aligned or component.previous is None or images is None:
                return False
            padded, stamp = component.previous
            prior = _outline(padded)
            return (0. < track.last_t-stamp <= .35 and all(component.hits)
                    and not any(_iou(last, prior) > 0. for last, _ in prior_network.values())
                    and same_road_component(*images, current, prior))
        if component.previous is None:
            return False
        padded, when = component.previous
        box = _outline(padded)
        matches = [k for k, (last, _) in prior_network.items() if _iou(last, box) > 0.]
        if matches != [track] or not prior_network[track][1]:
            return False
        current = _outline(component.box) if hasattr(component, 'box') else None
        if not aligned and current is not None and _iou(current, track.box) < .75:
            # A shadow can widen the first published box. A unique pairing
            # on the previous exposure and a second independent registration
            # preserve identity only. Keep both complete measured extents.
            return (images is not None and track.previous is not None
                    and getattr(component, 'tid', None) is not None
                    and track.paired_outline == (component.tid, when)
                    and track.previous == (prior_network[track][0], when)
                    and 0. < track.last_t-when <= .35 and all(track.hits) and all(component.hits)
                    and consistent_outline(current, track.box)
                    and same_road_component(*images, current, box))
        if track.previous is None:
            # A neural miss can bridge one frame only when the independent
            # contour was published on every exposure and never changed ID.
            if track.paired_outline is None or images is None or not aligned or not all(component.hits):
                return False
            tid, stamp = track.paired_outline
            return (tid == component.tid and stamp < when < track.last_t <= stamp+.4
                    and tuple(track.hits)[-3:] == (True, False, True)
                    and same_road_component(*images, _outline(component.box), box))
        if track.previous[1] != when:
            return False
        prior = track.previous[0]
        overlap = _iou(prior, box)
        if not all(track.hits):
            # A provisional detector may have missed an earlier view. Only
            # the uninterrupted, published component can supply identity.
            # Both latest neural observations must agree independently.
            if (not aligned or images is None or overlap < .75 or not all(component.hits)
                    or len(track.hits) < 2 or not all(tuple(track.hits)[-2:])
                    or not 0. < track.last_t-track.previous[1] <= .35):
                return False
            return same_road_component(*images, _outline(component.box), box)
        if overlap >= .75 or (aligned and same_outline(box, prior)):
            return True
        # If the neural crop was offset on the preceding exposure, require
        # two independent observations: this exposure's strict overlap and
        # road-registered continuity of both colours between the two frames.
        # The prior rectangle is never a height or range measurement here.
        # Allow depth-axis expansion on the provisional rectangle only.
        # Its whole width and far edge must agree with the earlier contour,
        # and the present detection must now be tightly aligned.
        overhang = (overlap >= .65 and all(abs(box[i]-prior[i]) <= 1. for i in (0, 1, 2))
                    and 0. < prior[3]-box[3] <= min(4., .4*(box[3]-box[1])))
        if (aligned and images is not None and 0. < track.last_t-track.previous[1] <= .35
                and (consistent_outline(box, prior) or overhang)):
            if same_road_component(*images, _outline(component.box), box):
                return True
        # A detector may consistently include the shadow below a small face.
        # Compare the two *measured* edge offsets over the handoff, without
        # translating either box for range, height, or a clearance vote.
        if (aligned and images is not None and track.paired_outline is None
                and 0. < track.last_t-when <= .35 and len(track.hits) >= 3
                and .60 <= overlap and box[3]-box[1] >= 8
                and prior[0] <= box[0] and prior[2] >= box[2]
                and 0. < prior[1]-box[1] <= 1.5 and 0. < prior[3]-box[3] <= 3.
                and max(box[0]-prior[0], prior[2]-box[2]) <= 1.
                and component.tid is not None and all(component.hits)):
            current = _outline(component.box)
            residual = [(a-b)-(c-d) for a, b, c, d in zip(track.box, current, prior, box)]
            if (max(map(abs, residual)) <= .5 and same_outline(current, track.box)
                    and same_road_component(*images, current, box)):
                return True
        # During brake pitch a weak provisional box can overrun both
        # edges of the published contact. Require a matched contour on
        # *each* step, a current full detector match, and the same ID.
        # This transfers identity only. No detector extent or vote is copied.
        if (track.paired_outline is not None and track.paired_outline == (component.tid, when)
                and aligned and images is not None
                and 0. < track.last_t-when <= .35 and all(component.hits)
                and _iou(_outline(component.box), track.box) >= .75
                and same_road_component(*images, _outline(component.box), box)):
            return True
        # FP16 and FP32 corners can straddle the same pixel centre. For
        # identity only, compare the previous exposure on its sample grid.
        # The present pair must agree without rounding. Keep both original
        # measurements for the separate height and range checks.
        a, top, r, end = prior
        return (aligned and overlap >= .65 and a <= box[0] and r >= box[2]
                and 0. < top-box[1] <= 1. and 1. <= end-box[3] <= 2.5
                and max(box[0]-a, r-box[2]) <= 2. and abs(a+r-box[0]-box[2]) <= 2.
                and same_outline(box, tuple(map(round, prior))))

    def _contrast_obstacles(self, img, t, others, occlusion_mask, out, prior_network):
        """Current compact components use the same three-view growth test as weak boxes."""
        prior, self.contrast_tracks = getattr(self, "contrast_tracks", ()), []
        previous, self.contrast_image = getattr(self, 'contrast_image', None), None
        if (not 3 <= self.confirm <= self.window
                or not any(self.names[c] == "object" for c in self.class_ids)):
            return
        candidates = []
        # Keep the last unambiguous pairing for a provisional neural track.
        # A new hit supersedes it. A missed contour cannot reproduce its ID.
        previous_pairs = {}
        for k in self.tracks:
            if k.last_t == t and not k.shown:
                previous_pairs[k], k.paired_outline = k.paired_outline, None
        extend = any(k.tid is not None and 0. < t-k.last_t <= self.max_gap for k in prior)
        for box in _contrast_boxes(img, extend_near=extend):
            if (box_overlap(occlusion_mask, np.asarray(box)) > 0.
                    or any(_iou(box, ob.box) > 0. for ob in others)):
                continue
            x, y, u, v = box
            # Include a thin surrounding ring to align very small crops
            # despite quantisation. Only publish the measured component.
            padded = (x-3, y-3, u+3, v+3)
            near_edge = v+max(3, round(.25*(u-x))) > round(.90*img.shape[0])
            patch = _appearance(img, padded, minimum=5)
            if patch is None or patch.std() < 16.:
                continue
            takeover = any(ob.cls == "object" and ob.classification_source == "detector"
                           and ob.score >= self.instant and _iou(box, ob.box) >= .75 for ob in out)
            matches = [tr for tr in prior if t-tr.last_t <= self.max_gap
                       and (tr.growing_texture(padded, patch, t, padding=3, takeover=takeover,
                                               near_edge=near_edge)
                            or (near_edge and tr.tid is not None and tr.previous is not None
                                and all(tr.hits) and 0. < t-tr.last_t <= .35
                                and 0. < tr.last_t-tr.previous[1] <= .35
                                and edge_component(img, previous, box, _outline(tr.box)))
                            or (not near_edge and tr.settled_texture(padded, patch, t, padding=3))
                            or (not near_edge and tr.tid is not None and tr.hits[-1]
                                and 0. < t-tr.last_t <= .40
                                # Between the motion and track deadlines only
                                # re-identify a nearly stationary full face.
                                # Never start a track, bridge a missing frame
                                # or chain late observations in this branch.
                                and (t-tr.last_t <= .35 or (
                                    tr.previous is not None and 0. < tr.last_t-tr.previous[1] <= .35
                                    and v-y >= 6 and u-x >= 14 and _iou(tr.box, padded) >= .80
                                    and max(abs(i-j) for i, j in zip(tr.box, padded)) <= 2))
                                and same_road_component(img, previous, box, _outline(tr.box))))]
            # A short sampling interval can suppress one row of expansion.
            # For a tentative track require actual growth over three
            # exposures, a downward step on both intervals and independent
            # measurements of the adjacent pavement. Keep the usual
            # uniqueness, clutter and publication checks below.
            if not matches and not near_edge and previous is not None:
                matches = [tr for tr in prior if tr.registered_growth(img, previous, box, t, self.max_gap)]
            candidates.append((box, padded, patch, matches, near_edge))
            if len(candidates) > 12:
                return  # cluttered road markings
        for box, padded, patch, matches, near_edge in candidates:
            if len(matches) == 1 and sum(matches[0] in c[3] for c in candidates) == 1:
                tr = matches[0]
                tr.previous = tr.box, tr.last_t
                tr.last_t, tr.box = t, padded
                tr.hits.append(True)
            elif near_edge:
                continue
            else:
                tr = _Track(None, padded, "object", t, self.window)
            tr.patch = patch
            self.contrast_tracks.append(tr)
            overlap = [ob for ob in out if _iou(box, ob.box) > 0.]
            # Keep the two measured footprints separately. A current
            # contour can recheck an established moving reference after
            # handoff, but it can never shrink the neural box or add hits.
            unique = (len(overlap) == 1 and overlap[0].cls == 'object'
                       and overlap[0].classification_source == 'detector'
                       and sum(_iou(c[0], overlap[0].box) > 0. for c in candidates) == 1)
            aligned = unique and same_outline(box, overlap[0].box)
            # A one-pixel disagreement on a known track can retain the
            # current outline for image registration only. Do not transfer
            # an identity, publish a second object or qualify its range.
            retained = (unique and not aligned and tr.tid is not None and tr.tid == overlap[0].track_id
                        and 0. < t-tr.previous[1] <= .35
                        and consistent_outline(box, overlap[0].box))
            if aligned or retained:
                overlap[0].compact_box = box
            if len(tr.hits) < self.confirm:
                continue
            if overlap:
                # YOLO may first resolve the object after several contrast
                # observations. Transfer only the ID, never a score, box or
                # extra vote. Require a unique match in both directions.
                if tr.tid is not None and len(overlap) == 1:
                    ob = overlap[0]
                    if (ob.cls == "object" and ob.classification_source == "detector"
                            and (_iou(box, ob.box) >= .75 or aligned or (unique
                                 and consistent_outline(box, ob.box)
                                 and sum(k.last_t == t and _iou(k.box, box) > 0. for k in self.tracks) == 1))
                            and sum(_iou(c[0], ob.box) > 0. for c in candidates) == 1):
                        fresh = next((k for k in self.tracks if k.tid == ob.track_id
                                      and k.last_t == t and k.shown
                                      and self._first_publication(k, tr, prior_network, aligned=aligned,
                                                                  images=(img, previous))), None)
                        if fresh is not None:
                            fresh.tid = ob.track_id = tr.tid
                            if not aligned and _iou(box, ob.box) < .75:
                                ob.compact_box = box
                                retained = True
                # Keep a continuously measured, independently confirmed
                # contour alive during a unique handoff. A later neural
                # miss can then publish its *current* pixels at score zero.
                # A missing contour, conflicting class or ambiguous box
                # breaks this link. Never publish two copies of an ID.
                if not (aligned or retained) or overlap[0].track_id != tr.tid:
                    tr.tid = None
                continue
            if tr.tid is not None and any(ob.track_id == tr.tid for ob in out):
                tr.tid = None
                continue
            if tr.tid is None:
                tr.tid = self.next_id
                self.next_id += 1
            provisional = [k for k in self.tracks if k.last_t == t and not k.shown
                           and _iou(k.box, box) > 0.]
            # An ambiguous network pairing may not hide a confirmed outline.
            if (len(provisional) == 1 and provisional[0].cls == 'object'
                    and tr.previous is not None and 0. < t-tr.previous[1] <= .35
                    and sum(_iou(c[0], provisional[0].box) > 0. for c in candidates) == 1):
                k, = provisional
                prior_box = _outline(tr.previous[0])
                matched = consistent_outline(box, k.box) and _iou(k.box, box) >= .70
                # One disputed provisional view may preserve a directly
                # paired ID. It cannot seed or extend a chain of weak pairs.
                if (not matched and k.previous is not None and k.previous[1] == tr.previous[1]
                        and previous_pairs.get(k) == (tr.tid, k.previous[1])
                        and same_outline(prior_box, k.previous[0]) and _iou(prior_box, k.previous[0]) >= .75
                        and all(k.hits) and all(tr.hits) and _iou(k.box, box) >= .55
                        and max(abs(a-b) for a, b in zip(k.box, box)) <= (box[3]-box[1])/3
                        and _iou(prior_box, box) >= .70):
                    matched = True
                if matched and same_road_component(img, previous, box, prior_box):
                    k.paired_outline = (tr.tid, t)
            # This is a corroborated visual component, with no YOLO
            # probability. Retain a distinct provenance for review.
            out.append(Obstacle(track_id=tr.tid, cls="object", score=0., box=box,
                                classification_source="contrast"))
        if any(tr.tid is not None or tr.previous is not None for tr in self.contrast_tracks):
            self.contrast_image = img.copy()

    def approaching_candidates(self, t):
        """Two current growth samples for easing off, never a published obstacle.

        Read the tracker's existing associations without changing its vote,
        ID, range or visibility. Strip the contrast alignment border before
        checking the actual footprint against the driving corridor.
        """
        if not np.isfinite(t) or t != self.last_t:
            return ()
        boxes = []
        for tracks, pad in ((self.tracks, 0), (self.pending_small, 0), (self.contrast_tracks, 3)):
            for tr in tracks:
                if (tr.shown or tr.last_t != t or tr.previous is None or (pad and tr.tid is not None)
                        or tr.cls not in ('rock', 'debris', 'object') or len(tr.hits) < 2
                        or not tr.hits[-1] or not tr.hits[-2]):
                    continue
                (x, y, u, v), stamp = tr.previous
                left, top, right, bottom = tr.box
                w, h = u-x-2*pad, v-y-2*pad
                width, height = right-left-2*pad, bottom-top-2*pad
                if (0. < t-stamp <= self.max_gap and 0. < w < width <= 1.6*w
                        and 0. < h <= height <= 1.8*h and bottom-v >= max(2., .3*h)
                        and abs(left+right-x-u) <= width):
                    boxes.append((left+pad, top+pad, right-pad, bottom-pad))
        return tuple(dict.fromkeys(boxes))

    def _confirm_small(self, img, found, used, t, out, associated, labels):
        # Ordinary tracks have first choice. Keep sub-threshold starts
        # separate so they cannot contribute votes after a miss or a turn.
        prior, self.pending_small = getattr(self, "pending_small", ()), []
        if not 3 <= self.confirm <= self.window:
            return
        candidates, matches = {}, {}
        for i, (box, score, name, compact) in enumerate(found):
            if (i in used and i not in associated) or score < self.low_conf or (not prior and not compact):
                continue
            x, y, u, v = box
            if not (img.shape[0]*.5 < y and 1.25*(v-y) <= u-x <= 4*(v-y)):
                continue
            patch = _appearance(img, box, minimum=5)
            if patch is None or patch.std() < 16.:
                continue
            candidates[i] = patch
            matches[i] = [k for k in prior if k.cls in labels[i] and t-k.last_t <= self.max_gap+1e-9
                          and k.growing_texture(box, patch, t)]
        for i, patch in candidates.items():
            box, score, name, compact = found[i]
            options = matches[i]
            if len(options) == 1 and sum(options[0] in ks for ks in matches.values()) == 1:
                track = options[0]
                track.previous = track.box, track.last_t
                track.box, track.last_t = box, t
                track.hits.append(True)
                if len(track.hits) >= self.confirm:
                    # An ordinary track may have begun at the middle vote.
                    # Reuse it only on the exact same consecutive footprints.
                    ordinary = associated.get(i)
                    if ordinary is not None:
                        if ordinary.previous != track.previous:
                            continue
                        track = ordinary
                    else:
                        track.tid = self.next_id
                        self.next_id += 1
                        self.tracks.append(track)
                    track.cls, track.shown = name, True
                    used.add(i)
                    out.append(Obstacle(track_id=track.tid, cls=name, score=score, box=box))
                    continue
                # A stronger second exposure is also an ordinary start.
                # Keep the independent texture vote until the next frame.
                if not compact and score >= self.instant:
                    continue
            elif i not in used and compact and score < self.conf:
                track = _Track(None, box, name, t, self.window)
            else:
                continue
            track.patch = patch
            self.pending_small.append(track)

    def infer_rows(self, img: np.ndarray) -> np.ndarray:
        """Run the second network independently of this frame's vehicle tracks."""
        from .inference import detection_rows
        data = detection_rows(self.model, getattr(self, "inference", None), img, conf=self.low_conf,
                              imgsz=self.imgsz, **self.precision, max_det=50, classes=self.class_ids,
                              device=self.device, verbose=False)
        # The predictor exists only after the first forward. Replay just the
        # fixed-shape network, leaving per-frame NMS and tracking unchanged.
        if getattr(self, "graph_enabled", False) and self.inference is None:
            from .inference import FixedShapeInference
            self.inference = FixedShapeInference(self.model.predictor.model, label="Hazard YOLO")
            self.model.predictor.inference = self.inference
        return data

    def detect(self, img: np.ndarray, t: float, others=(), occlusion_mask=None) -> list[Obstacle]:
        return self.track_rows(img, t, self.infer_rows(img), others, occlusion_mask)

    def track_rows(self, img, t, data, others=(), occlusion_mask=None) -> list[Obstacle]:
        """`others` = obstacles of the general detector on this frame; a hazard box lying
        inside one of them (load on a truck, a person's bag) is not reported."""
        if self.last_t is not None and not 0 < t-self.last_t <= .5:
            self.reset()
        self.last_t = t
        H, W = img.shape[:2]
        # Flow can still span pavement exposed by a passing vehicle. Only
        # current detections can veto a new box or a measured RGB component.
        current_others = [ob for ob in others if ob.detection_source == "detector" and ob.observation_age_s == 0.]
        found, labels = [], []
        for row in data[np.argsort(-data[:, 4])] if len(data) else []:
            box = tuple(float(v) for v in np.clip(row[:4], [0, 0, 0, 0], [W-1, H-1, W-1, H-1]))
            short, long = sorted((box[2]-box[0], box[3]-box[1]))
            # A low obstacle can span many columns but only a few rows.
            # Keep a full-sized axis and require repeated overlapping
            # detections before publishing a new compact candidate.
            compact = short < self.min_side
            if compact and (short < .625*self.min_side or long < self.min_side or long > 4*short):
                continue
            if box_overlap(occlusion_mask, np.asarray(box)) > .5:
                continue
            area = short*long
            inside = False
            for ob in current_others:
                a = ob.box
                iw, ih = min(a[2], box[2])-max(a[0], box[0]), min(a[3], box[3])-max(a[1], box[1])
                if iw > 0 and ih > 0 and iw*ih >= .8*area:
                    inside = True
                    break
            if inside:
                continue
            name, score = self.names[int(row[5])], float(row[4])
            duplicates = [(j, overlap) for j, f in enumerate(found) if (overlap := _iou(box, f[0])) > .6]
            if duplicates:
                # One footprint, one vote. A second class on the same pixels
                # can corroborate the existing hypothesis, never add a hit.
                j, overlap = duplicates[0]
                if len(duplicates) == 1 and overlap >= .80 and score >= max(self.low_conf, .5*found[j][1]):
                    labels[j].add(name)
                continue
            found.append((box, score, name, compact))
            labels.append({name})

        # Expire before association. Otherwise one weak detection after a
        # vehicle clears can refresh an already expired, confirmed track.
        self.tracks = [k for k in self.tracks if t-k.last_t <= self.max_gap+1e-9]
        # Association mutates the class and publication status in place.
        prior_network = {k: (k.box, not k.shown and k.cls == "object") for k in self.tracks}
        pairs = _exposure_pairs(self.tracks, found, img, t, self.conf, self.confirm, self.instant)
        # A first long step is provisional. It must not lend a second
        # vote to an ordinary neighbour if the next measured step fails.
        for k in self.tracks:
            if k.turn_pending and k not in pairs:
                k.hits = deque([True], maxlen=self.window)
                k.previous = None
                k.turn_pending = False
        out, used, associated = [], set(pairs.values()), {}
        # Give the immediately preceding exposure first choice. A missed
        # track must not steal a new detection from a visible neighbour.
        for track in sorted(self.tracks, key=lambda k: k.last_t, reverse=True):
            best = pairs.get(track)
            for i, (box, score, name, compact) in enumerate(found if best is None else ()):
                if i in used:
                    continue
                # The ordinary pixel tolerance exceeds the width of some
                # boxes. Do not merge nearby specks into a confirmed track.
                overlap = _iou(track.box, box)
                if compact and (name != track.cls or (overlap < .3 and not (
                        score >= self.conf and self.confirm >= 3 and track.compact_step(box, t)))):
                    continue
                if not _same_object(track.box, box):
                    continue
                # Keep a strong neighbour as its own fresh detection instead
                # of transferring a confirmed ID on an abrupt reversal.
                if (score >= self.instant and overlap < .2 and track.shown and track.reverses(box)
                        and not track.texture_matches(img, box)):
                    continue
                # A weak vote next to the last footprint after a miss
                # cannot revive the track on centre distance alone.
                if (not track.hits[-1] and score < self.conf and overlap < .1
                        and (name != track.cls or not track.texture_matches(img, box))):
                    continue
                # Prefer the box still covering this footprint to a more
                # confident neighbour within the centre-distance tolerance.
                if best is None or (overlap, score) > (_iou(track.box, found[best][0]), found[best][1]):
                    best = i
            if best is None and track.shown:
                matches = [i for i, (box, score, name, compact) in enumerate(found)
                           if i not in used and not compact and score >= self.conf
                           and (track.approaching(box, name, t, img)
                                or (score >= self.instant and track.same_texture(img, box, name, t)))
                           and not any(k is not track and k.hits[-1] and k.last_t < t
                                       and _same_object(k.box, box) for k in self.tracks)]
                if len(matches) == 1:
                    best = matches[0]
            if best is None:
                track.previous = None
                track.hits.append(False)
                continue
            used.add(best)
            box, score, name, compact = found[best]
            # A class vote can change on an ordinary association. Keep its
            # measured geometry, but still demand the current class on any
            # later non-overlapping match.
            track.previous = (track.box, track.last_t) if track.hits[-1] else None
            track.box, track.cls, track.last_t = box, name, t
            track.hits.append(True)
            if (not compact and score >= self.instant) or sum(track.hits) >= self.confirm:
                track.shown = True
            track.turn_pending = not track.shown and track in pairs
            if track.shown:
                out.append(Obstacle(track_id=track.tid, cls=name, score=score, box=box))
            elif track.previous is not None and len(track.hits) < self.confirm:
                associated[best] = track
        self._confirm_small(img, found, used, t, out, associated, labels)
        for i, (box, score, name, compact) in enumerate(found):
            if i in used or score < self.conf:
                continue
            track = _Track(self.next_id, box, name, t, self.window)
            self.next_id += 1
            self.tracks.append(track)
            if score >= self.instant and not compact:
                track.shown = True
                out.append(Obstacle(track_id=track.tid, cls=name, score=score, box=box))
        for track in self.tracks:
            if track.last_t == t and (track.shown or track.turn_pending or len(track.hits) == 1):
                track.patch = _appearance(img, track.box)
            elif not track.shown:
                track.patch = None
        self._contrast_obstacles(img, t, current_others, occlusion_mask, out, prior_network)
        return out

    def describe(self) -> dict:
        return {"weights": str(self.model.ckpt_path), "imgsz": self.imgsz, "fp16": self.half,
                "classes": [self.names[i] for i in self.class_ids], "conf": self.conf, "low_conf": self.low_conf,
                "instant_conf": self.instant, "confirm": f"{self.confirm}/{self.window} frames",
                "labels": "model-labelled training data, not human-verified", "extra_network_passes": 1}


def build_hazard_detector(cfg: dict, device: str):
    """None when disabled or the weights are missing (the rest of the pipeline is unaffected)."""
    o = (cfg.get("obstacles") or {}).get("hazards") or {}
    if not cfg["obstacles"].get("enabled", True) or not o.get("enabled", False):
        return None
    if bool(o.get("cuda_only", True)) and device != "cuda":
        log.info("落石检测仅在 CUDA 上运行，当前设备 %s，已关闭", device)
        return None
    try:
        return HazardDetector(cfg, device)
    except Exception as exc:        # missing weights must not stop the main pipeline
        if device.startswith("npu:"):
            raise
        log.warning("落石检测未启用：%s", exc)
        return None
