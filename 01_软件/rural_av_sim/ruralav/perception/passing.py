"""正前方静止目标旁的可绕行空间。

本车停在一辆车后面、没有行驶走廊时，原来一律提示“停车等待，前方让出后再起步”。前车是路边
停放的车、旁边车道空着时，不需要等它。这里量出目标旁边连续空闲的路面宽度：

- 路面：本帧道路分割（阈值化的路面概率），不用“本车所在连通域”——静止时后者逐帧跳变。
- 位置：目标框下沿两角按目标的估算距离投到地面，得到目标左右边缘；沿前向每隔一段取一个
  横截面，从目标边缘外留出侧向间距后向外逐格看：是路面且不在任何目标框内算空闲。
- 被目标自身挡住的地面不算空闲也不算占用；伸出画面的部分不计宽度。
- 该侧近处有正在接近的目标（来车）时不算空闲。
- 多帧确认后才写入目标的 pass_side / pass_width_m，供 planning.advisory 使用。

落石、石土堆、路面异物（HazardAssessor）
- 先量大小：占路宽度取框下沿两角的地面横向间距；高度按“立在接地点的竖直物体”由框高换算，
  对平铺在路面上的东西（井盖、减速带、压扁的纸箱）这是上限。两者都与焦距无关。
- 低矮（高度上限不超过底盘可跨过的高度）：减速通过。
- 小障碍物（宽、高都不大）：减速通过；某一侧量得到一辆车宽的空闲路面时写明往哪边让。
  量不到也不算阻断——小石块靠少量避让或让它从两轮之间过去，不需要旁边空出整条车道。
- 大障碍物看两侧空闲路面，取较宽的一侧：够一辆车通过就绕行；两侧都不够才算阻断。
- 检测框逐帧抖动、时有时无，按同一目标最近一段时间的多次观测表决。

只能看到前方：后方和侧后方来车不在画面内，建议文字里必须让驾驶人自行确认。宽度为估算值。
从前车左侧绕行（《道路交通安全法》第四十三条、实施条例第四十七条：超车从左侧）；右侧默认不用。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import numpy as np

from ..perception.occlusion import box_iou
from ..types import BypassSpace, Obstacle

FREE, BLOCKED, OUTSIDE, HIDDEN = 0, 1, 2, 3


def side_clearance(road: np.ndarray, cam, blocker: Obstacle, obstacles: list[Obstacle], side: int, size: tuple,
                   options: dict | None = None, offset_m: float = 0., scale: float = 1.,
                   debug: dict | None = None):
    """(free width in metres or None, band polygon px or None, reason) for one side: +1 left, -1 right.

    `road` is a binary road mask at any resolution; `cam` projects the ground from the camera's ground
    point. Forward distances are reported as (x - offset_m) * scale, as for obstacle distances. Lateral
    ground positions need no such scale: y = (u - cx) * camera height / (v - horizon), where the focal
    length (the uncertain part of an uncalibrated camera, which `scale` compensates) cancels.
    """
    o = options or {}
    W, H = size
    scale = max(float(scale), 1e-6)
    need = float(o.get("need_width_m", 2.4))
    cell = float(o.get("cell_m", .25))
    forward = float(blocker.distance_forward_m)
    if not (math.isfinite(forward) and forward > 0):
        return None, None, "目标距离不可用"
    x_block = forward/scale+offset_m
    _, row = cam.ground_to_image([x_block], [0.])
    if not np.isfinite(row[0]):
        return None, None, "目标位置无法投影"
    row_v = float(np.clip(row[0], 0, H-1))
    _, edges = cam.image_to_ground([blocker.box[0], blocker.box[2]], [row_v, row_v])
    edge = float(edges[0] if side > 0 else edges[1])
    if not math.isfinite(edge):
        return None, None, "目标边缘无法投影"
    near, _ = cam.image_to_ground([cam.cx], [H-1.])
    start = (float(near[0]) if np.isfinite(near[0]) else .5)+.2
    end = x_block+float(o.get("ahead_m", 6.))/scale
    xs = np.arange(start, end, float(o.get("station_m", .5))/scale)
    if len(xs) < 4:
        return None, None, "可见地面过短"
    offsets = np.arange(0., float(o.get("scan_max_m", 6.))+1e-6, cell)          # metres outward from the lane start
    y0 = edge+side*float(o.get("clearance_m", .3))
    X = np.repeat(xs[:, None], len(offsets), 1)
    Y = np.repeat(y0+side*offsets[None, :], len(xs), 0)
    u, v = cam.ground_to_image(X.ravel(), Y.ravel())
    u, v = u.reshape(X.shape), v.reshape(X.shape)
    inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= W-1) & (v >= 0) & (v <= H-1)
    ui = np.clip(np.nan_to_num(u), 0, W-1).astype(np.int32)
    vi = np.clip(np.nan_to_num(v), 0, H-1).astype(np.int32)
    mh, mw = road.shape[:2]
    state = np.where(road[np.clip(vi*mh//H, 0, mh-1), np.clip(ui*mw//W, 0, mw-1)] > 0, FREE, BLOCKED)
    pad = 4
    boxes = [(ob, ob.box) for ob in obstacles if all(math.isfinite(value) for value in ob.box)]
    # Ground behind the blocker itself cannot be seen: neither free nor occupied. Anything else covers it for good.
    for ob, (x1, y1, x2, y2) in sorted(boxes, key=lambda item: item[0] is not blocker):
        state[(ui >= x1-pad) & (ui <= x2+pad) & (vi >= y1-pad) & (vi <= y2+pad)] = HIDDEN if ob is blocker else BLOCKED
    state[~inside] = OUTSIDE
    if debug is not None:
        debug.update(xs=xs, offsets=offsets, state=state.copy(), u=u, v=v, edge=edge, y0=y0, x_block=x_block, row_v=row_v)
    measured, clipped, used = [], [], 0
    max_hidden = float(o.get("max_hidden_m", 1.))
    for i, x in enumerate(xs):
        cells = state[i]
        visible = np.flatnonzero(cells != HIDDEN)
        if not len(visible) or offsets[visible[0]] > max_hidden or cells[visible[0]] == OUTSIDE:
            continue                           # nothing of this cross-section can be judged
        j = int(visible[0])
        run = 0
        while j+run < len(cells) and cells[j+run] == FREE:
            run += 1
        width = run*cell
        ended = cells[j+run] if j+run < len(cells) else None       # None: free as far as was scanned
        if ended in (BLOCKED, HIDDEN) and width < need:
            return None, None, f"前方 {(x-offset_m)*scale:.1f} m 处该侧空闲路面仅约 {width:.1f} m"
        if ended == OUTSIDE and width < need:
            # The free run leaves the image before the needed width is seen (the object is close and fills
            # the view): nothing against passing here, but no evidence for it either.
            if run:
                used += 1
            continue
        used += 1
        # Cut off by the image border beyond the needed width: enough, but not the full free width.
        (clipped if ended == OUTSIDE else measured).append(width)
    if used < int(o.get("min_stations", 4)) or len(measured)+len(clipped) < int(o.get("min_full_stations", 3)):
        return None, None, "目标旁可判断的路面不足"
    # An approaching object on that side (oncoming or crossing traffic) takes the space.
    for ob, box in boxes:
        if ob is blocker or not ob.distance_valid or not ob.ttc_s < float(o.get("oncoming_ttc_s", 8.)) \
                or ob.distance_forward_m > float(o.get("oncoming_within_m", 40.)):
            continue
        _, lateral = cam.image_to_ground([(box[0]+box[2])/2], [box[3]])
        if np.isfinite(lateral[0]) and -.5 <= side*(float(lateral[0])-y0) <= need+.5:
            return None, None, "该侧有正在接近的目标"
    lu, lv = cam.ground_to_image(xs, np.full_like(xs, y0))
    ru, rv = cam.ground_to_image(xs, np.full_like(xs, y0+side*need))
    band = np.vstack([np.stack([lu, lv], 1), np.stack([ru, rv], 1)[::-1]])
    band = band if np.isfinite(band).all() and np.abs(band).max() < 1e5 else None
    return float(min(measured) if measured else max(clipped)), band, ""


HAZARD_CLASSES = ("rock", "debris", "object")


def same_outline(box, detector):
    """Associate two footprints. Never replace one measurement by the other."""
    x, y, r, b = box
    a, t, u, v = detector
    if (not np.isfinite((*box, *detector)).all() or r-x < 14 or b-y < 7 or v-t < 8
            or max(abs(a-x), abs(u-r)) > 2 or max(abs(t-y), abs(v-b)) > 3):
        return False
    # For a ten-row contour a subpixel offset can exclude the centres
    # of either one or two rows. Require coverage on the sampled grid as
    # well as overlap of the original continuous measurements.
    # Pixel i has its centre at i+.5. Count centres in [start, end)
    # independently of parity. Retain subpixel extents for height and braking.
    left, top, right, bottom = (math.ceil(edge-.5) for edge in detector)
    covered = (min(r, right)-max(x, left))*(min(b, bottom)-max(y, top))
    overlap = box_iou(box, detector)
    if overlap >= .70 and covered >= .9*(r-x)*(b-y):
        return True
    if (a <= x and r <= u and t <= y and b <= v and abs(a+u-x-r) <= 1.
            and overlap >= .65 and box_iou(box, (left, top, right, bottom)) >= .70):
        return True
    # On an eight-row face even a single missing top row fails 90% coverage.
    # Limit the sampling correction to a single row, for association only.
    # The full union is retained in the height bound and the new detector
    # must earn fresh votes from its own exposures.
    return (a <= x and r <= u and abs(a+u-x-r) <= 1. and 0. < t-y <= 1.5
            and 1. <= v-b <= 2.5 and overlap >= .60
            and box_iou(box, (a, t-1., u, v-1.)) >= .70)


def consistent_outline(box, detector):
    """Only for retaining a known identity, never for validating a contact."""
    return bool(np.isfinite((*box, *detector)).all()
                and max(abs(i-j) for i, j in zip(box, detector)) <= 2.5
                and box_iou(box, detector) >= .60)


def contact_key(ob):
    return (ob.track_id, ob.classification_source, tuple(ob.box),
            None if ob.compact_box is None else tuple(ob.compact_box))


def profiled_component(ob):
    """Independent current outline and full outer box verified on two road planes."""
    if (ob.road_profile_m is None or not ob.compact_multiview or not ob.compact_ground_match
            or ob.cls != 'object' or ob.original_cls not in ('', 'object')
            or ob.road_profile_key != contact_key(ob)
            or not all(0. < v < math.inf for v in ob.road_profile_m)):
        return False
    if ob.classification_source == 'contrast':
        return ob.score == 0.
    return (ob.classification_source == 'detector' and .1 <= ob.score <= 1.
            and ob.compact_box is not None and box_iou(ob.compact_box, ob.box) >= .6
            and max(abs(a-b) for a, b in zip(ob.compact_box, ob.box)) <= 3.)


def registered_component(ob):
    if (not ob.compact_ground_match or ob.cls != 'object' or ob.original_cls not in ('', 'object')
            or ob.track_id is None or ob.detection_source != 'detector' or ob.observation_age_s != 0.
            or ob.wiper_overlap != 0. or ob.wiper_contact_occluded):
        return False
    if ob.classification_source == 'contrast':
        x, y, r, b = ob.box
        return (ob.score == 0. and (b-y >= 8 or (ob.compact_multiview and b-y >= 6 and r-x >= 14)))
    if profiled_component(ob):
        return True
    return (ob.classification_source == 'detector' and .2 <= ob.score <= 1.
            and ob.compact_box is not None and np.isfinite(ob.box).all()
            and (ob.compact_multiview or ob.compact_box[3]-ob.compact_box[1] >= 8)
            and same_outline(ob.compact_box, ob.box))


def registered_range(ob):
    """The same unscaled contact must be measured by both range sources."""
    return (registered_component(ob) and ob.distance_source == 'ground_depth_fused'
            and ob.distance_target == 'ground_contact'
            and .5 <= ob.distance_ground_m <= 5. and .5 <= ob.distance_depth_m <= 5.
            and 0. <= ob.distance_ground_depth_relative_error <= .25
            and 0. < ob.distance_observation_m < math.inf)


def _usable_height_observation(ob):
    # Contrast components intentionally keep score zero and a low display
    # confidence. Only independent measurements can qualify their height.
    compact = ob.distance_status == 'low' and registered_range(ob)
    return (ob.cls in HAZARD_CLASSES and ob.track_id is not None and ob.zone != 'truncated'
            and ob.detection_source == 'detector' and ob.observation_age_s == 0.
            and (ob.compact_box is None or same_outline(ob.compact_box, ob.box) or profiled_component(ob))
            and ob.distance_valid and (ob.distance_status in ('estimated', 'measured') or compact)
            and math.isfinite(ob.distance_forward_m) and ob.distance_forward_m > 0.
            and not ob.distance_borrowed and not ob.distance_conflict and not ob.distance_limited
            and ob.distance_source != 'track_predicted'
            and not ob.wiper_contact_occluded and ob.wiper_overlap == 0.)


def confirmed_low_profile(ob):
    """A size label or a stale track alone cannot release the lane stop."""
    return (getattr(ob, 'low_profile_confirmed', False) and ob.clear_kind == 'low'
            and _usable_height_observation(ob))


def object_size(cam, box, size: tuple) -> tuple[float, float]:
    """(width on the road, upper bound of the height) in metres of an object standing on the ground, or nan.

    Width: lateral ground distance between the two bottom corners. Height: a vertical object whose foot is at
    ground distance x_b and whose top lies on the ray that meets the ground at x_t is h_cam * (1 - x_b / x_t)
    high; a top at or above the horizon means at least the camera height. Something lying flat on the road
    has its far edge, not a top, at the upper box edge: the value is then an upper bound.
    """
    W, H = size
    x1, y1, x2, y2 = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return math.nan, math.nan
    bottom = min(y2, H-1.)
    xb, yb = cam.image_to_ground([x1, x2, (x1+x2)/2], [bottom, bottom, bottom])
    if not np.isfinite(xb).all():
        return math.nan, math.nan
    width = abs(float(yb[0]-yb[1]))
    xt, _ = cam.image_to_ground([(x1+x2)/2], [y1])
    height = float(cam.height_m*(1.-xb[2]/xt[0])) if np.isfinite(xt[0]) and xt[0] > xb[2] else float(cam.height_m)
    return width, max(height, 0.)


class HazardAssessor:
    """Per frame, for each rock / debris / object near enough: can it be driven over, or passed on one side."""

    def __init__(self, cfg: dict, width: int, height: int):
        a = cfg.get("advisory") or {}
        o = a.get("hazard") or {}
        self.side_options = {**(a.get("bypass") or {}), **(o.get("side") or {})}
        self.enabled = bool(o.get("enabled", True))
        self.size = (width, height)
        self.within = float(o.get("assess_within_m", 20.))
        self.low = float(o.get("low_height_m", .12))
        self.small_w, self.small_h = float(o.get("small_width_m", .6)), float(o.get("small_height_m", .3))
        self.window = float(o.get("window_s", 1.5))
        self.min_obs = int(o.get("min_observations", 3))
        self.share = float(o.get("confirm_share", .6))
        self.block_confirm = float(o.get("block_confirm_s", .5))
        self.reset()

    def reset(self) -> None:
        self.tracks: dict = {}
        self.low_tracks = {}  # only the last completed exposure, not the tracker lifetime
        self.low_streaks = {}
        self.announced: dict = {}          # track -> side last given as the way round

    def pavement_candidates(self, obstacles, cam, t, previous_t):
        """Provisional pavement support before ranging, never a motion permit.

        Road fitting precedes this frame's range update. Recheck the current
        footprint against a fully assessed track from the immediately preceding
        frame. The caller must still require the current verdict before motion.
        """
        if (not self.enabled or not self.low_tracks or not cam.calibrated or previous_t is None
                or not 0. < t - previous_t <= min(.35, self.window)):
            return set()
        candidates = set()
        for ob in obstacles:
            last = self.low_tracks.get(ob.track_id)
            if (last is None or last[0] != previous_t or last[1] != (ob.cls, ob.classification_source)
                    or ob.detection_source != 'detector' or ob.observation_age_s != 0.
                    or ob.wiper_contact_occluded or ob.wiper_overlap != 0.):
                continue
            whole, _ = self._cluster(ob, obstacles)
            left, top, right, bottom = whole.box
            if not (0. < left < right < self.size[0] - 1 and 0. < top < bottom < self.size[1] - 1
                    and box_iou(last[2], whole.box) >= .6):
                continue
            width, height = object_size(cam, whole.box, self.size)
            if 0. < width <= self.small_w and 0. < height <= self.low:
                candidates.add(id(ob))
        return candidates

    def _measure(self, ob, whole, rest, obstacles, cam, profiles):
        """Both pavement fitting and the final vote consume the same current geometry."""
        width, height = object_size(cam, whole.box, self.size)
        if (len(rest) != len(obstacles)-1 or not registered_range(ob)
                or not _usable_height_observation(ob) or tuple(whole.box) != self.footprint(ob)):
            return width, height
        key = (id(ob), ob.track_id, ob.classification_source, tuple(whole.box))
        profile = (profiles or {}).get(key)
        if profiled_component(ob):
            profile = (ob.road_profile_m if profile is None else
                       tuple(max(a, b) for a, b in zip(ob.road_profile_m, profile)))
        if profile is None:
            return width, height
        return max(width, profile[0]), min(height, profile[1])

    @staticmethod
    def _measurement_source(ob):
        # The same full-envelope measurement can survive a raw classifier
        # handoff. It must earn its own votes from current, independent ranges.
        measured = profiled_component(ob) or (ob.classification_source == 'contrast' and ob.compact_multiview)
        if measured and registered_range(ob) and _usable_height_observation(ob):
            return ob.cls, 'road_profile'
        return ob.cls, ob.classification_source

    def current_low_support(self, obstacles, cam, t, *, paint_only=None, profiles=None):
        """Read clearance votes without advancing them. Separate tentative paint observations."""
        if not self.enabled or cam is None or not cam.calibrated or not math.isfinite(t):
            return set()
        supported = set()
        for ob in obstacles:
            if (not _usable_height_observation(ob) or ob.distance_forward_m > self.within
                    or sum(item.track_id == ob.track_id for item in obstacles) != 1):
                continue
            source = self._measurement_source(ob)
            last, label, count = self.low_streaks.get(ob.track_id, (t, None, 0))
            ready = (label == source and 0. < t-last <= min(.35, self.window)
                     and count+1 >= max(2, self.min_obs))
            if not ready and paint_only is None:
                continue
            whole, rest = self._cluster(ob, obstacles)
            left, top, right, bottom = whole.box
            if not (0. < left < right < self.size[0]-1 and 0. < top < bottom < self.size[1]-3):
                continue
            width, height = self._measure(ob, whole, rest, obstacles, cam, profiles)
            if not (0. < width <= self.small_w and 0. < height <= self.low):
                continue
            if not ready:
                # A stationary lane estimator may measure the stripes while
                # height votes accumulate. The object still blocks the path.
                if (whole is ob and source == ('object', 'detector') and ob.original_cls in ('', 'object')
                        and ob.distance_source in ('ground_calibrated', 'ground_depth_fused')
                        and 0. < ob.distance_observation_m < math.inf):
                    paint_only.add(id(ob))
                continue
            votes = [item[1] for item in self.tracks.get(ob.track_id, ())
                     if 0. < t-item[0] <= self.window and item[-1] == source]
            if len(votes)+1 >= self.min_obs and sum(votes)+1 >= self.share*(len(votes)+1):
                supported.add(id(ob))
        return supported

    @staticmethod
    def footprint(ob):
        """Include both observed extents before testing for touching neighbours."""
        x, y, u, v = ob.box
        contour = ob.box if ob.classification_source == 'contrast' else ob.compact_box
        if contour is not None and np.isfinite(contour).all():
            a, b, c, d = contour
            # One pixel of quantisation uncertainty at either end of a short face.
            margin = float(d-b < 8 and registered_component(ob))
            return min(x, a), min(y, b-margin), max(u, c), max(v, d+margin)
        return tuple(ob.box)

    @classmethod
    def _cluster(cls, ob: Obstacle, obstacles: list[Obstacle]):
        """Grow a union to closure. A contour can connect two disjoint neural boxes."""
        box = cls.footprint(ob)
        if not np.isfinite(box).all():
            return ob, [other for other in obstacles if other is not ob]
        members = {id(ob)}
        candidates = [(id(other), cls.footprint(other)) for other in obstacles
                      if other is not ob and other.cls in HAZARD_CLASSES and np.isfinite(other.box).all()]
        while True:
            before = len(members)
            for key, (x, y, u, v) in candidates:
                if key not in members and x <= box[2] and u >= box[0] and y <= box[3] and v >= box[1]:
                    box = min(box[0], x), min(box[1], y), max(box[2], u), max(box[3], v)
                    members.add(key)
            if before == len(members):
                break
        whole = ob if len(members) == 1 and box == tuple(ob.box) else replace(ob, box=box)
        return whole, [other for other in obstacles if id(other) not in members]

    def update(self, obstacles: list[Obstacle], road: np.ndarray | None, cam, t: float, offset_m: float = 0.,
               scale: float = 1., *, profiles=None) -> list[BypassSpace]:
        """Sets clear_kind, the size and (when passable on a side) pass_side / pass_width_m; returns the side spaces."""
        spaces = []
        self.low_tracks.clear()
        previous, self.low_streaks = self.low_streaks, {}
        for ob in obstacles:
            if ob.cls in HAZARD_CLASSES:
                ob.low_profile_confirmed = False
        if not self.enabled or road is None or cam is None:
            return spaces
        seen = set()
        for ob in obstacles:
            if ob.cls not in HAZARD_CLASSES or ob.track_id is None or not ob.distance_valid \
                    or not 0 < ob.distance_forward_m <= self.within:
                continue
            # An ambiguous ID cannot provide two measurements on one exposure.
            if sum(item.track_id == ob.track_id for item in obstacles) != 1:
                ob.clear_kind, ob.pass_side, ob.pass_width_m = 'pending', '', math.nan
                continue
            # One boulder or one heap often gets several overlapping boxes: they are one thing to pass.
            whole, rest = self._cluster(ob, obstacles)
            width, height = self._measure(ob, whole, rest, obstacles, cam, profiles)
            if not math.isfinite(width):
                continue
            low, free, bands, notes = height <= self.low, {}, {}, []
            if not low:
                for sign, name in ((1, "left"), (-1, "right")):
                    w, band, reason = side_clearance(road, cam, whole, [whole, *rest], sign, self.size,
                                                     self.side_options, offset_m, scale)
                    if w is None:
                        notes.append(f"{'左' if sign > 0 else '右'}侧：{reason}")
                    else:
                        free[name], bands[name] = w, band
            source = self._measurement_source(ob)
            history = self.tracks.setdefault(ob.track_id, deque())
            # A handoff keeps the identity for display and tracking. A
            # different box estimator needs its own size and clearance votes.
            if history and (history[-1][-1] != source or not 0 <= t-history[-1][0] <= self.window):
                history.clear()
                self.announced.pop(ob.track_id, None)
            usable_low = (low and 0. < height and 0. < width <= self.small_w and math.isfinite(t)
                          and _usable_height_observation(ob))
            if usable_low:
                # Unlike the majority vote for a bypass, this evidence must
                # not bridge missing tracks, invalid ranges or camera gaps.
                last, label, count = previous.get(ob.track_id, (t, None, 0))
                consecutive = label == source and 0. < t-last <= min(.35, self.window)
                self.low_streaks[ob.track_id] = (t, source, count+1 if consecutive else 1)
            history.append((t, low, free, width, height, "；".join(notes), source))
            while t-history[0][0] > self.window:
                history.popleft()
            seen.add(ob.track_id)
            ob.size_width_m = float(np.median([item[3] for item in history]))
            ob.size_height_m = float(np.median([item[4] for item in history]))
            ob.pass_side, ob.pass_width_m, ob.clear_note = "", math.nan, ""
            if len(history) < self.min_obs:
                ob.clear_kind = "pending"
                continue
            n = len(history)
            small = ob.size_width_m <= self.small_w and ob.size_height_m <= self.small_h
            # The way round: a side seen free in most of the observations (one that shows up now and then is
            # noise); of two such sides the one already announced, otherwise the one free more often, then the wider.
            seen_free = {name: [item[2][name] for item in history if name in item[2]] for name in ("left", "right")}
            ways = [name for name, widths in seen_free.items() if len(widths) >= self.share*n]
            before = self.announced.get(ob.track_id)
            way = before if before in ways else max(
                ways, key=lambda name: (len(seen_free[name]), float(np.median(seen_free[name]))), default="")
            if sum(item[1] for item in history) >= self.share*n:
                ob.clear_kind = "low"
                # The median alone can lag a rising obstacle. Require consecutive,
                # distinct detector exposures, including the one driving this decision.
                ob.low_profile_confirmed = bool(usable_low and
                                                self.low_streaks[ob.track_id][2] >= max(2, self.min_obs))
                if ob.low_profile_confirmed:
                    self.low_tracks[ob.track_id] = (t, source, tuple(whole.box))
            elif way:
                ob.pass_side = self.announced[ob.track_id] = way
                ob.pass_width_m = float(np.median(seen_free[way]))
                ob.clear_kind = "small" if small else "bypass"
                spaces.append(BypassSpace(ob.track_id, way, ob.pass_width_m, True, bands.get(way)))
            elif small:
                # A small rock is steered around or taken between the wheels; a full free lane beside it is not needed.
                ob.clear_kind = "small"
            elif sum(not item[1] and not item[2] for item in history) >= self.share*n \
                    and t-history[0][0] >= self.block_confirm-1e-6:
                # Advice to stop needs the finding to last: in a few consecutive frames it can come from
                # passing gaps in the road mask. Until then the object stays "pending" (slow down).
                ob.clear_kind = "blocked"
                ob.clear_note = next((item[5] for item in reversed(history) if not item[1] and not item[2]), "")
            else:
                ob.clear_kind = "pending"
        for track in [track for track, history in self.tracks.items()
                      if track not in seen and t-history[-1][0] > self.window]:
            del self.tracks[track]
            self.announced.pop(track, None)
        return spaces


class BypassFinder:
    """Per frame: the object straight ahead and close, and whether the road beside it is free (confirmed over time)."""

    def __init__(self, cfg: dict, width: int, height: int):
        a = cfg.get("advisory") or {}
        o = a.get("bypass") or {}
        e = a.get("emergency") or {}
        self.options = o
        self.enabled = bool(o.get("enabled", True))
        self.size = (width, height)
        self.ahead_d = float(e.get("ahead_stop_m", 6.))
        self.ahead_half = float(e.get("ahead_half_width_m", 1.3))
        self.window = float(o.get("window_s", 1.5))
        self.confirm = float(o.get("confirm_s", 1.))
        self.share = float(o.get("confirm_share", .7))
        self.sides = (1, -1) if o.get("allow_right", False) else (1,)
        self.reset()

    def reset(self) -> None:
        self.history: deque = deque()
        self.track = None
        self.last_t = None

    def update(self, obstacles: list[Obstacle], road: np.ndarray | None, cam, t: float, offset_m: float = 0.,
               scale: float = 1.) -> BypassSpace | None:
        if not self.enabled or road is None or cam is None:
            return None
        if self.last_t is not None and not 0 < t-self.last_t <= .5:
            self.reset()
        self.last_t = t
        blocker = None
        for ob in obstacles:
            ob.pass_side, ob.pass_width_m = "", math.nan
            if (ob.distance_valid and math.isfinite(ob.distance_lateral_m) and math.isfinite(ob.distance_forward_m)
                    and abs(ob.distance_lateral_m) <= self.ahead_half and 0 < ob.distance_forward_m <= self.ahead_d
                    and (blocker is None or ob.distance_forward_m < blocker.distance_forward_m)):
                blocker = ob
        if blocker is None or blocker.track_id is None:
            self.history.clear()
            self.track = None
            return None
        if blocker.track_id != self.track:
            self.history.clear()
            self.track = blocker.track_id
        found = None
        for side in self.sides:
            width, band, reason = side_clearance(road, cam, blocker, obstacles, side, self.size, self.options,
                                                 offset_m, scale)
            name = "left" if side > 0 else "right"
            if width is not None:
                found = BypassSpace(blocker.track_id, name, width, band_px=band)
                break
            found = found or BypassSpace(blocker.track_id, "", math.nan, note=reason)
        self.history.append((t, found.side, found.width_m))
        while t-self.history[0][0] > self.window:
            self.history.popleft()
        if found.side:
            same = [w for _, side, w in self.history if side == found.side]
            if t-self.history[0][0] >= self.confirm-1e-6 and len(same) >= self.share*len(self.history):
                found.confirmed = True
                found.width_m = float(np.median(same))
                blocker.pass_side, blocker.pass_width_m = found.side, found.width_m
        return found
