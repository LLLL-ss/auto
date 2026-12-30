"""Stop bar and paired signal observations in a calibrated RGB camera."""
from dataclasses import dataclass, replace
import math

import numpy as np

from ..perception.traffic_light import consecutive_signal_frames
from ..types import StopTarget


# Upper bound for a low-speed approach. Above this, keep the ordinary stop rules.
APPROACH_LIMIT_MPS = 3.5


@dataclass
class VisualStop(StopTarget):
    approach: bool = False
    confirm_with_marking: bool = False
    previous_bar_m: float = math.inf
    coast_range_m: float = math.nan
    side_arrow_only: bool = False

    def reconcile(self, other, camera, offset_m=.84, *, measured=False):
        """Keep queues and close markings, using the same bumper origin for a distant bar."""
        if other is None or other.reached:
            return other
        if other.kind == "lead_vehicle":
            # The queue distance already includes the stand-off. A car
            # beyond the painted boundary cannot extend our stopping range.
            # Never turn an aged queue into fresh permission to roll.
            if not math.isfinite(other.distance_m):
                return other
            if self.kind == "none" and self.previous_bar_m <= other.distance_m:
                return self
            if self.kind != "stop_line" or not 0. <= self.distance_m < math.inf:
                return other
            if (self.segment_px is not None and camera is not None and camera.calibrated
                    and 0. <= self.row_v < camera.height):
                if other.distance_m < self.distance_m:
                    # Keep the queue label and gap, but a near bar still
                    # requires braking even at a very low rolling speed.
                    if math.isfinite(self.coast_range_m):
                        # Selecting a shorter vehicle gap cannot restore power
                        # during a coast-only observation of the stop bar.
                        queue = other if isinstance(other, VisualStop) else VisualStop(**vars(other))
                        return replace(queue, coast_range_m=self.coast_range_m,
                                       stop_bar_m=min(other.stop_bar_m, self.distance_m))
                    if self.distance_m <= 2.65 and self.distance_m < other.stop_bar_m:
                        return replace(other, stop_bar_m=self.distance_m)
                    return other
                if other.stop_bar_m < self.distance_m:
                    return VisualStop('none', previous_bar_m=other.stop_bar_m,
                                      note='近端停止线与队列位置不一致，停车复核')
                if self.approach and other.observation_age_s != 0.:
                    return replace(self, approach=False)
                return self
            # A near bar without pixel support may label an existing
            # hold only when it is well separated from the lead.
            if not self.approach and 0. < self.distance_m <= 2.65 and other.distance_m > self.distance_m+2.:
                return self
            return other
        # A wider stripe beyond a lost bar can remain continuously visible
        # to the ground grid. Its fresh range cannot move the stop forward.
        # The previous gap only rejects a mismatch, it never grants motion.
        if other.kind in ("stop_line", "crosswalk") and other.distance_m > self.previous_bar_m+.55:
            return self
        # The transverse detector samples whole image rows. The common
        # marking detector samples the ground grid, rounding down to a row.
        # Preserve a confirmed approach when both saw the same edge, always
        # using the shorter distance. A cached or conflicting range cannot
        # be promoted to a fresh approach by reprojecting its old pixel row.
        if ((self.approach or self.confirm_with_marking) and measured
                and other.kind == "stop_line" and camera.calibrated
                and 0. <= other.row_v < camera.height and 0. <= offset_m < math.inf):
            if other.segment_px is None:
                depth, _ = camera.image_to_ground([camera.cx], [other.row_v])
                projected = float(depth[0])-offset_m
            else:
                # With camera yaw the centre column is not the midpoint of
                # the lane. Both endpoints must project to the same station.
                x, y, u, v = other.segment_px
                depth, side = camera.image_to_ground([x, u], [y, v])
                valid = (abs(.5*(y+v)-other.row_v) <= .5 and abs(depth[0]-depth[1]) <= .1
                         and side[0]*side[1] < 0.)
                projected = float(min(depth))-offset_m if valid else math.nan
            gap = min(projected, other.distance_m)
            # At close range the first painted 10 cm grid station can also
            # lie just beyond the image row. Never move the target forward.
            tolerance = .25
            if (self.approach and self.segment_px is not None and other.segment_px is not None
                    and 8. < gap < self.distance_m <= 12. and 0. <= self.row_v < camera.height-1):
                # At distance a single image row can span more than 25 cm.
                # Only accept that quantisation if our own row projects back
                # to the tracked bar as well. The one-row gate still applies.
                depth, _ = camera.image_to_ground([camera.cx]*2, [self.row_v, self.row_v+1.])
                if abs(depth[0]-offset_m-self.distance_m) <= .1:
                    tolerance = max(tolerance, min(.45, depth[0]-depth[1]))
            same_bar = (self.kind == "stop_line" and not self.reached and abs(self.row_v-other.row_v) <= 1.
                        and -.1 <= self.distance_m-gap <= tolerance and min(self.distance_m, gap) > 2.65)
            distant = self.kind == "none" and 8. < gap and max(projected, other.distance_m) <= 12.
            if (same_bar or distant) and abs(projected-other.distance_m) <= .1:
                if same_bar and self.distance_m <= gap:
                    return replace(self, approach=True)
                return VisualStop("stop_line", gap, row_v=other.row_v,
                                  segment_px=other.segment_px, band_px=other.band_px,
                                  note=other.note, approach=True,
                                  coast_range_m=gap if math.isfinite(self.coast_range_m) else math.nan)
        if (self.kind == "stop_line" and self.approach and other.kind != "none"
                and (not math.isfinite(other.distance_m) or other.distance_m < self.distance_m)):
            return other
        if self.kind == "crosswalk" and self.distance_m < other.distance_m:
            return self
        if self.kind == "stop_line" or other.kind == "none":
            return self
        return other


def _split_parallel_edge(rgb, depth, start, end):
    """A thin white edge can contribute part of its contrast to each of two rows."""
    gray = rgb.mean(axis=2)
    # The near stripe must still stand out across the lane on this frame.
    road = gray[end+1:end+5].mean(axis=0)
    white = ((gray[start:end+1] >= np.maximum(150., road+40))
             & (np.ptp(rgb[start:end+1], axis=2) <= 42))
    if white.any(axis=0).mean() < .85:
        return False
    separation = depth - depth[end]
    for i in np.flatnonzero((separation >= 1.45) & (separation <= 2.85)):
        if i < 2 or start-i < 3:
            continue
        # Recombine the two rows only above locally plain pavement. Both
        # must contribute, and their combined contrast must meet the normal
        # white threshold. Allow zebra stripes on the far side of the edge.
        base = gray[i+1:start].max(axis=0)
        edge = gray[i-1:i+1]
        neutral = np.ptp(rgb[i-1:i+1], axis=2).max(axis=0) <= 42
        supported = neutral & (edge.min(axis=0) >= base+20) & (edge.sum(axis=0)-base >= 150)
        if supported.mean() >= .85 and (supported & (gray[i-2] <= edge.min(axis=0)-20)).mean() >= .4:
            return True
    return False


def transverse_bar(image, camera, offset_m=.84, *, split_only=False):
    """Find the near stop bar and the parallel leading edge of the zebra beyond it."""
    if (not camera.calibrated or image.shape != (camera.height, camera.width, 3)
            or not math.isfinite(offset_m) or offset_m < 0.):
        return None
    rows = np.arange(camera.height)
    depth, _ = camera.image_to_ground(np.full(len(rows), camera.cx), rows)
    usable = np.isfinite(depth) & (depth >= 1.85) & (depth <= 16.)
    rows, depth = rows[usable], depth[usable]
    if len(rows) < 12 or np.any(np.diff(depth) >= 0):
        return None
    # Scan a 2.5 m band centred on the vehicle. Only a rectified, forward
    # camera projects each cross-section onto a symmetric image row.
    if camera.yaw == 0. and camera.H is None and camera.dist is None:
        x, _ = camera.ground_to_image(depth, np.full_like(depth, 1.25))
        cols = camera.cx + (x-camera.cx)[:, None]*np.linspace(1., -1., 35)
        scan = rows[:, None]
    else:
        cols, scan = camera.ground_to_image(np.repeat(depth, 35), np.tile(np.linspace(1.25, -1.25, 35), len(rows)))
        cols, scan = cols.reshape(-1, 35), scan.reshape(-1, 35)
    cols, scan = np.rint(cols), np.rint(scan)
    inside = ((cols.min(axis=1) >= 0) & (cols.max(axis=1) < camera.width)
              & (scan.min(axis=1) >= 0) & (scan.max(axis=1) < camera.height))
    rows, depth = rows[inside], depth[inside]
    if len(rows) < 12 or np.any(np.diff(rows) != 1):
        return None
    cols, scan = cols[inside].astype(int), scan[inside].astype(int)
    rgb = image[scan, cols]
    paint = ((rgb.mean(axis=2) >= 150) & (np.ptp(rgb, axis=2) <= 42)).mean(axis=1)
    starts, ends = np.flatnonzero(np.diff(np.r_[False, paint >= .78, False])).reshape(-1, 2).T
    for i in reversed(range(len(ends))):
        a, b = starts[i], ends[i]-1
        z = depth[b]
        if (not 2.05 <= z <= 12. or depth[a]-z > .65
                or b+4 >= len(rows) or paint[b+1:b+5].mean() > .32):
            continue
        if split_only:
            # If the last two painted rows straddle the 8 m boundary,
            # still report the closer row. Never extend to the far side.
            if (i != len(ends)-1 or depth[max(a, b-1)]-offset_m <= 8.
                    or not _split_parallel_edge(rgb, depth, a, b)):
                return None
        elif (i == 0 or not 1.45 <= depth[ends[i-1]-1]-z <= 2.85
              or a-ends[i-1] < 2 or paint[ends[i-1]:a].mean() > .4):
            continue
        left_v, right_v = float(scan[b, 0]), float(scan[b, -1])
        v = .5*(left_v+right_v)
        return VisualStop("stop_line", max(0., float(z)-offset_m), row_v=v, reached=z <= offset_m,
                          segment_px=(float(cols[b, 0]), left_v, float(cols[b, -1]), right_v),
                          note=f"横线近端投影，扣除镜头至前保险杠 {offset_m:.2f} 米")
    return None


def _pair_positions(signal, camera, color):
    visible = [l for l in signal.lamps if l.relevant and l.color == color
               and l.shape in ("round", "arrow_up", "unknown")
               and abs(.5*(l.box[0]+l.box[2])-camera.cx) < .12*camera.width]
    # A weak third red patch cannot cancel two verified round reds.
    # This only applies to slowing down for red, never to green release.
    if color == "red" and len(visible) > 2:
        visible = [l for l in visible if l.shape != "unknown" or l.score >= .4]
        if any(l.shape != "round" for l in visible):
            return ()
    heads = sorted((.5*(l.box[0]+l.box[2]), l.box[3]) for l in visible)
    centered = len(heads) == 2 and abs(.5*(heads[0][0]+heads[1][0])-camera.cx) < .08*camera.width
    if (centered
            and 18/640 <= (heads[1][0]-heads[0][0])/camera.width <= 78/640
            and abs(heads[0][1]-heads[1][1]) < camera.height/80.):
        return heads
    return ()


def front_pair(signal, camera, color, image=None):
    conflicts = [] if signal is None else [
        lamp for lamp in signal.lamps
        if lamp.relevant and lamp.color in ("red", "yellow", "green") and lamp.color != color
        and lamp.shape not in ("arrow_left", "arrow_right")]
    if conflicts and image is not None:
        # A measured pair of red lenses remains actionable when an adjacent
        # yellow box is only a thin cabinet reflection in this same exposure.
        # Actual yellow/green/red lenses still veto every paired approach.
        from ..perception.traffic_light import _thin_amber_edge, _nested_housing, _distinct_amber_lens
        # A full casing enclosing the same measured red must not count
        # again as a separate lens. Never apply this to green release.
        # frame_state already excludes countdown displays from the straight
        # colour. Do the same only on a restrictive vote, never on green.
        conflicts = [lamp for lamp in conflicts
                     if not (lamp.color == "yellow" and (_thin_amber_edge(image, lamp)
                             or (color == "red" and (lamp.shape == "digits"
                                                    or _nested_housing(lamp, signal.lamps))
                                 and not _distinct_amber_lens(image, lamp.box))))]
    return bool(signal is not None and not signal.turning and signal.raw_state == signal.state == color
                and not conflicts
                and signal.observation_age_s == 0. and _pair_positions(signal, camera, color))


@dataclass
class _StopPair:
    t: float
    heads: list
    color: str
    gap_m: float = math.nan

    def matches(self, t, heads, color):
        return (self.color == color and consecutive_signal_frames(t, self.t) and len(heads) == 2
                and all(math.dist(a, b) <= 8. for a, b in zip(self.heads, heads)))


def zebra_edge(image, camera, offset_m):
    """Find repeated paint and report whether two distinct rows agree."""
    edge = _zebra_sample(image, camera, offset_m)
    return edge[:3] if edge is not None else None


def _zebra_sample(image, camera, offset_m):
    """Return lateral stripe occupancy on the same four-metre ground grid."""
    if (not camera.calibrated or camera.H is not None or camera.dist is not None or camera.yaw != 0.
            or image.shape != (camera.height, camera.width, 3)):
        return None
    v = np.arange(camera.height)
    z, _ = camera.image_to_ground(np.full(len(v), camera.cx), v)
    valid = np.isfinite(z) & (z >= 5.) & (z <= 32.)
    v, z = v[valid], z[valid]
    if len(v) < 2 or np.any(np.diff(z) >= 0):
        return None
    # A stripe period should be about a metre across the lane. Scan
    # four periods, comparing the bright and dark halves on each side.
    u, _ = camera.ground_to_image(z, np.full_like(z, 2.))
    cols = np.rint(camera.cx + (u-camera.cx)[:, None]*np.linspace(-1., 1., 65))
    if not np.isfinite(cols).all() or cols.min() < 0 or cols.max() >= camera.width:
        return None
    pixels = image[v[:, None], cols.astype(int)]
    grey = pixels.mean(axis=2)
    lo, hi = np.percentile(grey, [20, 80], axis=1)
    white = (grey > ((hi+lo)/2)[:, None]) & (np.ptp(pixels, axis=2) <= 42)
    changes = np.count_nonzero(np.diff(white, axis=1), axis=1)
    good = (hi >= 150) & (hi-lo >= 22) & (changes >= 6) & (changes <= 11)
    aligned = np.zeros(len(v), bool)
    for period in (14, 16, 18):
        same = (white[:, :-period] == white[:, period:]).mean(axis=1)
        half = period//2
        opposite = white[:, :-half] != white[:, half:]
        aligned |= (same >= .76) & (opposite[:, :26].mean(1) >= .68) & (opposite[:, -26:].mean(1) >= .68)
    good &= aligned
    supported = good[1:] & good[:-1] & ((white[1:] == white[:-1]).mean(1) >= .78)
    if supported.any():
        i = np.flatnonzero(supported)[-1]+1
        return float(z[i])-offset_m, float(v[i]), True, white[i].copy()
    # A single scan line by itself cannot establish a crossing.
    if good.any():
        i = np.flatnonzero(good)[-1]
        if z[i]-offset_m > 15.:
            return float(z[i])-offset_m, float(v[i]), False, white[i].copy()
    return None


@dataclass
class _StripeTrack:
    """Check a distant stripe against independent exposures and measured travel."""
    t: float
    gap: float
    speed: float
    pattern: np.ndarray
    count: int = 1
    travel: float = 0.
    start_gap: float = math.nan

    def follows(self, previous, tolerance):
        self.start_gap = self.gap
        if previous is None or not consecutive_signal_frames(self.t, previous.t):
            return False
        travel = (self.speed + previous.speed)*.5*(self.t-previous.t)
        if (not 0. < travel <= 1.4 or not 0. <= previous.gap-self.gap <= travel+tolerance
                or (self.pattern == previous.pattern).mean() < .88):
            return False
        cumulative = previous.travel+travel
        change = previous.start_gap-self.gap
        if abs(change-cumulative) > tolerance:
            return False
        self.count = previous.count+1
        self.travel, self.start_gap = cumulative, previous.start_gap
        # Static texture, a frozen frame and an isolated row jump cannot
        # establish a range. A new observation is required at every step.
        return self.count >= 3 and cumulative >= .75 and change > 0.


def _bar_before_zebra(image, camera, offset_m, gap, *, prior_bar=None):
    # A single full-width bar can precede a crossing without a
    # second transverse stripe. Require plain pavement immediately
    # before it and the independently detected zebra beyond it.
    rows = np.arange(camera.height)
    depth, _ = camera.image_to_ground(np.full(len(rows), camera.cx), rows)
    use = (depth >= max(1.9, gap+offset_m-3.6)) & (depth <= gap+offset_m-1.)
    rows, depth = rows[use], depth[use]
    if not len(rows) or rows[-1]+4 >= camera.height:
        return None
    u, _ = camera.ground_to_image(depth, np.full_like(depth, 1.25))
    cols = np.rint(camera.cx + (u-camera.cx)[:, None]*np.linspace(-1., 1., 35))
    if not np.isfinite(cols).all() or cols.min() < 0 or cols.max() >= camera.width:
        return None
    cols = cols.astype(int)
    samples = image[rows[:, None], cols]
    grey = samples.mean(axis=2)
    white = (grey >= 150) & (np.ptp(samples, axis=2) <= 42)
    for i in np.flatnonzero(white.mean(1) >= .85)[::-1]:
        v = int(rows[i])
        base = image[v+1:v+5, cols[i]].mean(axis=(0, 2))
        if (grey[i] >= base+24.).mean() >= .8:
            return VisualStop("stop_line", float(depth[i])-offset_m, row_v=float(v),
                              segment_px=(float(cols[i, 0]), v, float(cols[i, -1]), v),
                              note="人行横道前横线近端，已扣除镜头至车头距离")
    if prior_bar is not None:
        return _resampled_bar(image, rows, cols, depth-offset_m, *prior_bar)
    return None


def _resampled_bar(image, rows, cols, distances, previous, travel):
    """A distant bar can straddle two scanlines, neither fully white.

    Integrate contrast above the local road level on both sides of the
    stripe. The previous range only rejects jumps. Report the nearer row
    of a unique current edge and never extrapolate a missing measurement.
    """
    found = None
    for i in range(1, len(rows)):
        v, gap = int(rows[i]), float(distances[i])
        if not (8. < gap <= 12. and v >= 3 and v+4 < len(image)):
            continue
        patch = image[v-3:v+5, cols[i]]
        gray = patch.mean(axis=2)
        road = np.maximum(gray[:2].mean(axis=0), gray[4:].mean(axis=0))
        contrast = gray[2:4]-road
        combined = contrast.sum(axis=0)
        support = ((np.ptp(patch[2:4], axis=2).max(axis=0) <= 42)
                   & (contrast.min(axis=0) >= 10.) & (combined >= 30.) & (road+combined >= 155.))
        if (support.mean() < .8 or np.median(combined) < 38.
                or min(part.mean() for part in np.array_split(support, 3)) < .6
                or np.median(np.abs(contrast[0]-contrast[1])) > 10.):
            continue
        if found is not None or not -.1 <= previous-gap <= travel+.55:
            return None
        found = VisualStop("stop_line", gap, row_v=float(v),
                           segment_px=(float(cols[i, 0]), v, float(cols[i, -1]), v),
                           note="人行横道前双行横线近端，已扣除镜头至车头距离")
    return found


def aligned_entry_edge(lane):
    """Current measured edge of a straight lane where the other dash ends."""
    return (lane is not None and lane.reason == "one_side" and max(lane.left_rows, lane.right_rows) >= 16
            and lane.extent_m >= 7. and lane.residual_m < .06
            and max(abs(lane.center(d)) for d in (3., 5., 7.)) < .28)


def stationary_bar(image, camera, offset_m, signal, speed, *, entry_lane=None):
    """Locate a currently visible stop line independently of the steering fit."""
    if (not 0. <= speed <= .03 or not signal.enabled or signal.turning
            or signal.state not in ("red", "yellow") or signal.raw_state != signal.state
            or signal.observation_age_s != 0. or signal.stop is None
            or signal.stop.kind not in ("none", "lead_vehicle")
            or signal.stop.reached or signal.stop_measured or not 0. <= offset_m < math.inf
            or any(l.relevant and l.color not in ("off", signal.state) for l in signal.lamps)):
        return None
    if entry_lane is not None and not (
            aligned_entry_edge(entry_lane)
            and max(entry_lane.left_continuous_m, entry_lane.right_continuous_m) >= 5.
            and front_pair(signal, camera, signal.state, image)):
        return None
    edge = zebra_edge(image, camera, offset_m)
    if not edge or not edge[2]:
        return None
    bar = transverse_bar(image, camera, offset_m)
    if bar is None or not 0. < bar.distance_m <= 8. or not 1. <= edge[0]-bar.distance_m <= 3.6:
        return None
    near = _bar_before_zebra(image, camera, offset_m, edge[0])
    if near is None or near.row_v != bar.row_v:
        return None
    # A distant vehicle beyond the crossing is not our stopping point.
    # Preserve any closer queue gap or earlier, unresolved nearer limit.
    if signal.stop.kind == "lead_vehicle" and not (
            math.isfinite(signal.stop.distance_m) and signal.stop.distance_m > edge[0]
            and signal.stop.stop_bar_m >= bar.distance_m):
        return None
    if getattr(signal.stop, 'previous_bar_m', math.inf) < bar.distance_m:
        return None
    # No approach flag, motion history, or permission to restart.
    return bar


def _side_arrow_only(signal, camera, heads):
    """A turn arrow well outside the previous straight pair is not its new colour."""
    visible = [lamp for lamp in signal.lamps if lamp.relevant and lamp.color != "off"]
    if signal.raw_state != "yellow" or len(visible) != 1 or len(heads) != 2:
        return False
    arrow = visible[0]
    if arrow.color != "yellow" or arrow.shape not in ("arrow_left", "arrow_right"):
        return False
    x, y, u, v = arrow.box
    # Require the whole box to be separated, even with a wide or off-centre pair.
    return (0 <= x < u <= camera.width and 0 <= y < v < camera.horizon_v()
            and (u < min(camera.cx-.12*camera.width, heads[0][0]-.04*camera.width)
                 or x > max(camera.cx+.12*camera.width, heads[1][0]+.04*camera.width)))


def _same_red_with_side_candidate(signal, camera, heads):
    """Recheck the two tracked red discs when a third box enters the search window."""
    visible = [lamp for lamp in signal.lamps if lamp.relevant and lamp.color != "off"]
    if (len(visible) != 3 or len(heads) != 2 or signal.raw_state != "red"
            or signal.observation_age_s != 0. or not math.isfinite(signal.light_distance_m)
            or any(lamp.color != "red" for lamp in visible)):
        return False
    pair = sorted((.5*(l.box[0]+l.box[2]), l.box[3]) for l in visible if l.shape == "round")
    if len(pair) != 2 or not all(math.dist(a, b) <= 3. for a, b in zip(pair, heads)):
        return False
    side = next(l for l in visible if l.shape != "round")
    x, y, u, v = side.box
    span = pair[1][0]-pair[0][0]
    return (side.shape == "unknown" and 0. < side.score < .5 and span > 0.
            and 0. <= x < u <= camera.width and 0. <= y < v < camera.horizon_v()
            and u-x <= .02*camera.fx and v-y <= .04*camera.fy
            and (u < min(camera.cx-.10*camera.width, pair[0][0]-span)
                 or x > max(camera.cx+.10*camera.width, pair[1][0]+span)))


def _red_bar_pair(signal, camera, image, previous, t):
    """A side box may obscure a range estimate without changing a measured red pair."""
    if (not previous or signal.state != 'red' or signal.observation_age_s != 0.
            or not previous.matches(t, _pair_positions(signal, camera, 'red'), 'red')):
        return False
    visible = [l for l in signal.lamps if l.relevant and l.color != 'off']
    other = [l for l in visible if l.color != 'red']
    if (len(visible) != 3 or len(other) != 1 or other[0].color != 'yellow'
            or other[0].shape != 'arrow' or not 0. < other[0].score < .4
            or any(l.shape != 'round' for l in visible if l.color == 'red')):
        return False
    from ..perception.lamp_surface import _distinct_amber_lens
    left, right = previous.heads[0][0], previous.heads[1][0]
    x, y, u, v = other[0].box
    return (0. <= x < u <= camera.width and 0. <= y < v < camera.horizon_v()
            and (u < left-(right-left) or x > right+(right-left))
            and not _distinct_amber_lens(image, other[0].box))


def _clear_approach(image, camera, offset_m):
    """Require current, uninterrupted grey pavement through the near lane."""
    x = np.arange(2., 8.1, .1) + offset_m
    y = np.linspace(-1.15, 1.15, 31)
    u, v = camera.ground_to_image(np.repeat(x, len(y)), np.tile(y, len(x)))
    u, v = np.rint(u), np.rint(v)
    if not (u.min() >= 0 and u.max() < camera.width and v.min() >= 0 and v.max() < camera.height):
        return False
    samples = image[v.astype(int), u.astype(int)].reshape(len(x), len(y), 3)
    grey = samples.mean(axis=2)
    road = (grey > 35) & (grey < 170) & (np.ptp(samples, axis=2) < 45)
    return bool(road.mean(axis=1).min() >= .85 and np.ptp(np.median(grey, axis=1)) < 35)


class VisualApproach:
    """Track the nearest bar. Never substitute a farther stripe when the first disappears."""

    def __init__(self, offset_m=.84):
        self.offset_m = offset_m
        self.reset()

    @property
    def red_pair(self):
        """Keep the red-only (timestamp, positions) observation for diagnostics."""
        if self.stop_pair and self.stop_pair.color == "red":
            return self.stop_pair.t, self.stop_pair.heads
        return None

    def reset(self):
        self.frame_at = None
        self.last = None
        self.pending_bar = None
        self.stop_pair = None
        self.closest = math.inf
        self.stopped = False
        self.current = None
        self.aligned = False
        self.confirmed_at = None
        self.distant_at = None
        self.distant_range = math.nan
        self.dash_fit = None
        self.zebra = None
        self.stripes = None
        self.crossing_vote = None

    def update(self, image, camera, lane, signal, t, speed, straight, crossing):
        previous_stop = self.current
        self.current = None
        pending, self.pending_bar = self.pending_bar, None
        previous_zebra, self.zebra = self.zebra, None
        previous_stripes, self.stripes = self.stripes, None
        previous_vote, self.crossing_vote = self.crossing_vote, None
        previous_pair, self.stop_pair = self.stop_pair, None
        previous_fit, self.dash_fit = self.dash_fit, None
        if (crossing or signal is None or not signal.enabled or signal.turning
                or not math.isfinite(t) or not 0. <= speed < APPROACH_LIMIT_MPS):
            self.reset()
            return None
        # An unusable exposure is not evidence that the bar is far away.
        # Interrupt confirmation without forgetting a nearer stop or hold.
        fresh = self.frame_at is None or t > self.frame_at
        if fresh:
            self.frame_at = t
        if (not fresh or not camera.calibrated or image.shape != (camera.height, camera.width, 3)
                or not 0. <= self.offset_m < math.inf):
            self.last = self.distant_at = self.confirmed_at = None
            self.aligned = False
            if not fresh and signal.state in ("red", "yellow"):
                self.current = transverse_bar(image, camera, self.offset_m)
            return None
        if self.confirmed_at is not None and not 0. < t-self.confirmed_at <= 1.2:
            self.aligned = False
            self.last = None
        green = front_pair(signal, camera, "green", image)
        # Observe paint during a stop vote only with two unambiguous
        # straight heads. This cannot supply steering or green release.
        color = signal.raw_state
        heads = ()
        if (color in ("red", "yellow") and signal.state in ("none", color)
                and signal.observation_age_s == 0. and speed > 0. and not self.stopped
                and straight and lane.valid and all(l.color == color and l.shape in ("round", "arrow_up")
                    for l in signal.lamps if l.relevant and l.color != "off")):
            heads = _pair_positions(signal, camera, color)
        # Observe the crossing while the colour vote is in progress.
        # Require distinct exposures, a straight approach and matching
        # ground locations. Far away, one pixel can span over a metre.
        crossing_gap = None
        moving_stripes = False
        if straight and (color in ("red", "yellow") or signal.state in ("red", "yellow") or green):
            edge = _zebra_sample(image, camera, self.offset_m)
            if edge is not None:
                gap, row, multiple, pattern = edge
                self.zebra = t, gap, multiple
                tolerance = min(2.2, .3 + (gap+self.offset_m)**2 / (camera.fy*camera.height_m))
                if (not multiple and not self.stopped and speed > 0. and self.closest == math.inf
                        and lane.valid and lane.reason == 'tracking' and color in ('red', 'yellow')
                        and min(lane.left_rows, lane.right_rows) >= 7 and lane.extent_m >= 9.5
                        and not any(l.relevant and l.color not in ('off', color) for l in signal.lamps)):
                    self.stripes = _StripeTrack(t, gap, speed, pattern)
                    moving_stripes = self.stripes.follows(previous_stripes, tolerance)
                if (previous_zebra and (multiple or previous_zebra[2])
                        and consecutive_signal_frames(t, previous_zebra[0])
                        and -tolerance <= previous_zebra[1]-gap <= 1.4+tolerance):
                    crossing_gap = gap
        if signal.state not in ("red", "yellow") and not self.aligned and not heads:
            return None
        if self.last and not 0. < t-self.last[0] <= .58:
            self.last = None
        bar = transverse_bar(image, camera, self.offset_m)
        # Require current evidence on both sides while allowing one side to
        # have fewer visible scan rows. The earlier left-only threshold made
        # an otherwise stable lane depend on which side had denser paint.
        rows = (lane.left_rows, lane.right_rows)
        aligned = (lane.extent_m >= 7. and min(rows) >= 7 and max(rows) >= 18
                   and lane.residual_m < .065
                   and max(abs(lane.center(x)) for x in (3., 5., 7.)) < .32)
        long_lane = aligned and lane.valid and max(rows) >= 28 and lane.extent_m >= 9.5
        pair = signal.state in ("red", "yellow") and front_pair(signal, camera, signal.state, image)
        if (bar is None and crossing_gap is not None and (crossing_gap <= 14. or self.closest < math.inf)
                and transverse_bar(image, camera, self.offset_m, split_only=True) is None):
            # Recheck only an existing distant approach with a repeated
            # multi-row crossing. Never seed steering or restart at rest.
            prior = None
            if (self.last and previous_stop and previous_stop.kind == 'stop_line' and previous_stop.approach
                    and not self.stopped and long_lane and self.closest > 8.
                    and 8. < self.last[1] <= 12. and color == "red" and 0. < speed <= 2.5
                    and self.zebra[2] and previous_zebra[2] and previous_zebra[0] == self.last[0]
                    and (pair or _red_bar_pair(signal, camera, image, previous_pair, t))):
                prior = self.last[1], speed*(t-self.last[0])
            bar = _bar_before_zebra(image, camera, self.offset_m, crossing_gap, prior_bar=prior)
        # When the next dash is beyond the fit, only a few adjacent rows
        # remain on one side. Require a full opposite stripe and repeat the
        # straight fit on the current image. This can only maintain a slow
        # approach to a distant red pair, never supply steering at the bar.
        short_dash = False
        if (heads and color == "red" and bar is None and self.closest == math.inf
                and lane.reason == "tracking" and lane.extent_m >= 9.5 and lane.residual_m < .025
                and min(rows) >= 3 and max(rows) >= 28
                and min(lane.left_continuous_m, lane.right_continuous_m) >= .5
                and max(lane.left_continuous_m, lane.right_continuous_m) >= 7.
                and abs(lane.quadratic) <= .002 and abs(lane.slope) <= .035
                and max(abs(lane.center(x)) for x in (3., 5., 7.)) < .25):
            self.dash_fit = (t, lane, heads)
            short_dash = (previous_fit is not None and consecutive_signal_frames(t, previous_fit[0])
                          and all(abs(lane.center(x)-previous_fit[1].center(x)) < .10 for x in (3., 5., 7.))
                          and all(math.dist(a, b) <= 8. for a, b in zip(previous_fit[2], heads)))
        if signal.state == "none" and heads:
            if aligned and bar is not None and 2.65 < bar.distance_m <= self.closest+.55:
                self.pending_bar = _StopPair(t, heads, color, bar.distance_m)
            return None
        if aligned and straight:
            self.aligned = True
            self.confirmed_at = t
        if not self.aligned and not short_dash:
            return None
        if green and not self.stopped and self.closest > 8.:
            self.reset()
            return None
        # A brief loss of colour confirmation while braking can expose a
        # spurious bend fitted to a zebra. Track only the same close paint.
        # This branch cannot authorize approach or green release.
        waiting = (signal.state == "unknown" and signal.raw_state in ("red", "yellow")
                   and self.stopped and straight and 0. <= signal.observation_age_s <= .4)
        if not green and not waiting and signal.state not in ("red", "yellow"):
            return None
        if heads and long_lane:
            self.stop_pair = _StopPair(t, heads, color)
        same_pair = previous_pair and self.stop_pair and previous_pair.matches(t, heads, color)
        distant = (speed > 0. and pair and straight and (long_lane or short_dash)
                   and self.closest > 8. and not self.stopped)
        continuing = distant and self.distant_at is not None and 0 < t-self.distant_at <= .58
        # A single missing or ambiguous exposure can latch WAIT tens
        # of metres early. Carry only a braking restriction, never a
        # throttle command, a steering path, or permission to start.
        last_range, self.distant_range = self.distant_range, math.nan
        if (not distant and self.distant_at is not None and previous_pair
                and previous_pair.t == self.distant_at and previous_pair.color == "red"
                and consecutive_signal_frames(t, self.distant_at) and math.isfinite(last_range)
                and signal.state == "red" and 0. <= signal.observation_age_s <= .4 and not self.stopped
                and ((signal.raw_state == "none" and not any(
                    l.relevant and l.color != "off" for l in signal.lamps))
                     or (0. < signal.observation_age_s and lane.valid
                         and _side_arrow_only(signal, camera, previous_pair.heads))
                     or (crossing_gap is None and (self.zebra is None or self.zebra[1] > 15.)
                         and _same_red_with_side_candidate(signal, camera, previous_pair.heads)))
                and self.closest == math.inf and bar is None and long_lane and straight
                and lane.reason == "tracking" and speed > 0.):
            # This image must still show plain pavement out to the
            # full braking envelope, even before a marking wins its vote.
            clear = _clear_approach(image, camera, self.offset_m)
            if clear:
                remaining = last_range-APPROACH_LIMIT_MPS*(t-self.distant_at)
                if signal.raw_state == "red":
                    remaining = min(remaining, signal.light_distance_m)
                self.current = VisualStop("none", note="远端红灯待复核，仅松油门", approach=True,
                                          side_arrow_only=signal.raw_state == "yellow",
                                          coast_range_m=remaining)
        # A short dash can temporarily spoil the fit beside a continuous
        # edge. Allow a single coast exposure only, never seed the next one.
        # Both current red heads, near pavement and a live path are required.
        if (not distant and pair and color == "red" and self.distant_at is not None
                and previous_pair and previous_pair.t == self.distant_at
                and previous_pair.matches(t, heads, color) and math.isfinite(last_range)
                and math.isfinite(signal.light_distance_m) and self.closest == math.inf
                and not self.stopped and bar is None and crossing_gap is None
                and straight and speed > 0. and lane.valid and lane.reason == "tracking"
                and lane.extent_m >= 9.5 and min(rows) >= 4 and max(rows) >= 28
                and min(lane.left_continuous_m, lane.right_continuous_m) >= .75
                and max(lane.left_continuous_m, lane.right_continuous_m) >= 7.
                and lane.residual_m < .09 and abs(lane.quadratic) < .007
                and max(abs(lane.center(x)) for x in (3., 5., 7.)) < .32
                and _clear_approach(image, camera, self.offset_m)):
            remaining = min(signal.light_distance_m, last_range-APPROACH_LIMIT_MPS*(t-self.distant_at))
            self.current = VisualStop("none", note="远端双红灯，复核短标线，仅松油门",
                                      approach=True, coast_range_m=remaining)
        self.distant_at = t if distant else None
        if distant and self.stop_pair and bar is None and self.closest == math.inf:
            self.distant_range = signal.light_distance_m
        observed_stop = (signal.state == color and color in ('red', 'yellow')
                         and signal.observation_age_s == 0. and not any(
                             l.relevant and l.color == 'green' for l in signal.lamps))
        if (moving_stripes and observed_stop and long_lane and bar is None and crossing_gap is None
                and any(l.relevant and l.color == color and l.shape in ('unknown', 'round', 'arrow_up')
                        and abs(.5*(l.box[0]+l.box[2])-camera.cx) < .10*camera.width for l in signal.lamps)):
            # Account for pixel quantisation and reserve room for an
            # unresolved nearer bar. A coarse edge only permits coasting.
            bound = gap-tolerance-3.6
            if bound > 11.:
                self.current = VisualStop('crosswalk', gap, row_v=row, approach=True,
                                          coast_range_m=bound, note='远端斑马线与行驶距离一致，仅松油门')
                return None
        # During a yellow-to-red vote the confirmed colour can age while
        # both new stop lamps are already visible. Require repeated
        # crossing evidence and an independently observed bar. Never
        # continue from the age of the colour or a cached range alone.
        coast = math.nan
        if (crossing_gap is not None and crossing_gap > 11.
                and self.closest > 8. and long_lane and not self.stopped
                and speed > 0. and signal.state == 'yellow' and color in ('yellow', 'red')
                and 0. <= signal.observation_age_s <= 1. and lane.reason == 'tracking'
                and not any(l.relevant and l.color not in ('off', 'red', 'yellow') for l in signal.lamps)):
            centers = [(.5*(l.box[0]+l.box[2]), l.box[3]) for l in signal.lamps
                       if l.relevant and l.color == color and l.shape in ('round', 'arrow_up', 'unknown')
                       and abs(.5*(l.box[0]+l.box[2])-camera.cx) < .1*camera.width]
            near = bar or _bar_before_zebra(image, camera, self.offset_m, crossing_gap)
            if (centers and near is not None and 8. < near.distance_m <= self.closest+.55
                    and 1. <= crossing_gap-near.distance_m <= 3.6):
                if observed_stop:
                    self.crossing_vote = _StopPair(t, centers, "yellow", near.distance_m)
                elif (previous_vote and previous_vote.color == "yellow"
                      and consecutive_signal_frames(t, previous_vote.t)
                      and -.5 <= previous_vote.gap_m-near.distance_m <= 1.8
                      and any(math.dist(a, b) <= 8. for a in centers for b in previous_vote.heads)):
                    self.crossing_vote = _StopPair(t, centers, "yellow", near.distance_m)
                    # A vote must not interrupt a rolling approach just as
                    # the nearer transverse stripe becomes resolvable. Both
                    # markings and the same restrictive head are present now.
                    if bar is not None or crossing_gap <= 15. or self.closest < math.inf:
                        self.closest = min(self.closest, near.distance_m)
                        self.last = (t, near.distance_m)
                        self.current = replace(near, approach=True, coast_range_m=near.distance_m)
                        return None
                    coast = near.distance_m
            # A narrow bar can fall between scan lines as the two lamps
            # turn red. Allow one coast exposure against the current zebra
            # only. The original bar timestamp is never advanced on a miss.
            if (near is None and color == "red" and 0. < signal.observation_age_s <= .6
                    and self.closest == math.inf and 0. < speed <= 2.
                    and crossing_gap > 15. and self.zebra[2] and previous_zebra[2]
                    and previous_vote and previous_vote.t == previous_zebra[0]
                    and 0. < t-previous_vote.t <= .25 and previous_vote.gap_m > 11.
                    and previous_vote.color == "yellow" and len(previous_vote.heads) == 2
                    and len(centers) == 2 and _pair_positions(signal, camera, "red")
                    and all(l.color == "red" and l.shape == "round" for l in signal.lamps
                            if l.relevant and l.color != "off")
                    and all(math.dist(a, b) <= 3. for a, b in
                            zip(sorted(centers), sorted(previous_vote.heads)))
                    and 0. <= previous_zebra[1]-crossing_gap <= 1.4
                    and _clear_approach(image, camera, self.offset_m)):
                # Use the nearer of the crossing reserve and the preceding
                # measurement less worst-case travel. Only a new measured
                # bar can support a subsequent vote.
                bound = min(crossing_gap-3.6, previous_vote.gap_m-APPROACH_LIMIT_MPS*(t-previous_vote.t))
                if bound > 11.:
                    self.crossing_vote = previous_vote
                    coast = bound
        if (bar is None and crossing_gap is not None and crossing_gap > 11.
                and self.closest == math.inf and long_lane and not self.stopped
                and (observed_stop or math.isfinite(coast))):
            # Reserve space for a subpixel bar in front of the zebra.
            # Never steer from this far observation or use it to restart.
            self.last = None
            # A far bar may occupy just one row. Refine an existing zebra
            # approach only after the same two red heads AND the bar were
            # observed on adjacent frames. No propagation to a missing frame
            # and no use of this coarse observation for steering or restart.
            if (crossing_gap > 14. and observed_stop and color == "red"
                    and self.stop_pair and pair and straight and lane.reason == "tracking"):
                near = _bar_before_zebra(image, camera, self.offset_m, crossing_gap)
                if near is not None and near.distance_m > 11.:
                    self.crossing_vote = _StopPair(t, heads, color, near.distance_m)
                    if (previous_vote and previous_vote.matches(t, heads, color)
                            and -.5 <= previous_vote.gap_m-near.distance_m <= 1.8):
                        self.current = replace(near, approach=True)
                        return None
            self.current = VisualStop("crosswalk", crossing_gap, row_v=row, approach=speed > 0.,
                                      coast_range_m=coast, note="连续两帧人行横道近端，预留前方停止线空间")
            return None
        if bar is None:
            # One split edge may maintain a distant approach. Require an
            # ordinary bar in the immediately preceding exposure. Never use
            # this fallback to seed another one, to steer or to release.
            if same_pair and math.isfinite(previous_pair.gap_m):
                split = transverse_bar(image, camera, self.offset_m, split_only=True)
                if (split and split.distance_m <= self.closest
                        and previous_pair.gap_m-split.distance_m <= speed*(t-previous_pair.t)+.55):
                    self.closest = split.distance_m
                    # Treat only the measured near edge as a candidate for
                    # the next ordinary observation, just as during a vote.
                    self.last = None
                    self.pending_bar = _StopPair(t, heads, color, split.distance_m)
                    split.approach = True
                    self.current = split
                    return None
            self.last = None
            if not self.stopped and math.isfinite(self.closest) and signal.state in ("red", "yellow"):
                self.current = VisualStop("none", note="近端停止线待重新确认", previous_bar_m=self.closest)
                return None
            # A distant stop bar can be subpixel. Only approach on the actual
            # long, straight two-sided lane, with no nearer recorded target.
            if distant:
                self.current = VisualStop("none", note="远端双灯，尚未定位停止线", approach=True)
            return None
        gap = bar.distance_m
        # The transverse edge may flicker near the pixel-width cutoff. Only
        # the same freshly measured line on the ground grid can confirm that
        # first edge, after consecutive observations of the same stop pair.
        bar.confirm_with_marking = bool(self.last is None and same_pair and 2.65 < gap <= self.closest+.55)
        consistent = (self.last is not None and -.5 <= self.last[1]-gap <= 1.8
                      and gap <= self.closest+.55)
        if waiting and (not consistent or gap > 2.65):
            return None
        self.last = (t, gap)
        self.closest = min(self.closest, gap)
        if consistent and straight:
            self.confirmed_at = t
        if green:
            # Keep checking the same bar until pavement and the continuous
            # lane observations have also been accepted by MarkedLane.
            return "release" if consistent and straight and gap <= 8. else None
        if gap <= 2.65:
            self.stopped = True
        # Acquiring a distant bar for the first time should not itself
        # cause braking while the prior, stricter lane test still holds.
        acquired = (pending is not None and aligned and pending.matches(t, heads, signal.state)
                    and -.5 <= pending.gap_m-gap <= 1.8 and gap <= self.closest+.55)
        zebra_bar = (crossing_gap is not None and observed_stop and 1. <= crossing_gap-gap <= 3.6
                     and (consistent or (long_lane and gap > 8. and gap <= self.closest+.55)))
        bar.approach = bool(speed > 0. and straight and not self.stopped and
                            (zebra_bar or (pair and (consistent or acquired or
                                                     (continuing and 8. < gap <= self.closest+.55)))))
        if self.stop_pair and bar.approach:
            self.stop_pair.gap_m = gap
        self.current = bar
        return "bar" if consistent and straight and gap <= 8. else None
