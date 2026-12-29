"""Low-speed local route selection using only current camera observations."""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from ..types import RoadGuidanceOutput
from ..perception.side_opening import _parallel_divider
from .advisory import can_approach_stop
from .marked_lane import PaintedLaneGuidance
from .observation import interrupted
from .visual_stop import _clear_approach, front_pair, transverse_bar, zebra_edge


_MAX_EXIT_SHIFT_M = .55
_AT_REST_MPS = .03  # Same speed tolerance as AdvisoryFSM.
_LATERAL_GRID_M = np.linspace(-9., 9., 181)


@dataclass(frozen=True)
class _PendingExit:
    """A moving camera can follow one candidate while fresh votes accumulate."""

    key: tuple[int, int]
    first_m: float
    last_m: float

    def follows(self, key, end, half):
        return (key == self.key and abs(end - self.last_m) <= _MAX_EXIT_SHIFT_M
                and abs(end - self.first_m) <= half)


class VisualRoaming:
    """Track a choice between distinct exits, never between offsets on one road.

    Only the branch identity persists. Each exposure must provide its own
    full-width band. The caller still applies the usual light and obstacle FSM.
    """

    def __init__(self, road, camera):
        self.road, self.cam = road, camera
        self.rng = random.Random()
        options = road.options
        self.half = .5 * float(road.vehicle.get('width_m', options['width_m'])) + options['margin_m']
        self.confirm = options['confirm_s']
        self.gap = options['max_gap_s']
        self.scale = 1. if camera.calibrated else road.height_m / camera.height_m
        self.grid = None
        self.reset()

    def reset(self):
        self.times = deque(maxlen=6)
        self.votes = {}
        self.chosen_end = None
        self._pending_exit = None
        self._last_exit = None
        self._closing_steps = 0
        self.through = False
        self._crossing = False
        self._green_at = None
        self._lane_after_green = False
        self._stop_lane = None
        self._clear_lane_at = None
        self._divider = None
        self._flanks = []
        self.mask = None

    def _confirmed(self, key, value, t):
        # Votes are per exit. Requiring the endpoint to stay put prevents
        # unrelated strips of road on successive frames becoming a route.
        start, n, last = self.votes.get(key, (t, 0, value))
        if abs(last - value) > _MAX_EXIT_SHIFT_M:
            start, n = t, 0
        self.votes[key] = start, n + 1, value
        return n >= 2 and t - start >= self.confirm - 1e-9

    def _band(self, points):
        checked = self.road._checked_band(points, self.half, self.cam, self.scale, self.mask,
                                         check_sections=True)
        if checked is None:
            return None
        _, pixels = checked
        if np.all((pixels >= 0) & (pixels < [self.cam.width - .5, self.cam.height - .5])):
            return checked
        return None

    def _matches_exit(self, key, end, pending):
        return (abs(end - self.chosen_end) <= self.half
                or (pending is not None and pending.follows(key, end, self.half)))

    def _exits(self, pavement, pending=None):
        # Look for separated *road* components before removing objects.
        # Cutting a hole behind a parked car must not create two exits.
        h, w = pavement.shape
        if self.grid is None or self.grid[0] != (h, w):
            x, y = np.meshgrid(np.arange(9., 11.1, .25), _LATERAL_GRID_M, indexing='ij')
            u, v = self.cam.ground_to_image(x / self.scale, y / self.scale)
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                return []
            self.grid = ((h, w), (u * w / self.cam.width).reshape(x.shape).astype(np.float32),
                         (v * h / self.cam.height).reshape(x.shape).astype(np.float32))
        _, u, v = self.grid
        strips = cv2.remap(pavement, u, v, cv2.INTER_NEAREST)
        count, labels = cv2.connectedComponents((strips >= .5).astype(np.uint8))
        if count < 2 or (count == 2 and self.chosen_end is None):
            return []
        exits = []
        components = 0
        for label in range(1, count):
            present = labels == label
            widths = present.sum(axis=1) * .1
            # A disconnected speckle outside the route cannot form even
            # half a driving band. Keep full-length strips and incomplete
            # broad roads as possible conflicts. Never fill a gap in a band.
            if widths.min() == 0. and widths.max() < self.half:
                continue
            components += 1
            if (widths.min() < 2 * self.half or widths.max() > 6. or present[:, [0, -1]].any()):
                continue
            first = present.argmax(axis=1)
            last = present.shape[1]-1-present[:, ::-1].argmax(axis=1)
            if np.any(last - first + 1 != present.sum(axis=1)):
                continue
            centres = (first + last) * .05 + _LATERAL_GRID_M[0]
            if abs(centres[-1]) < abs(centres[0]) - .3:
                continue
            exits.append(float(np.median(centres)))
        # Once the car has entered a turn, the other exit can leave the
        # camera view. A single, unfragmented road can only continue the
        # previously selected exit. Its new topology needs fresh votes.
        if (self.chosen_end is not None and components == 1 and exits
                and self._matches_exit((1, 0), exits[0], pending)):
            return exits
        if len(exits) < 2 or max(exits) - min(exits) < 2 * self.half + .8:
            return []
        return sorted(exits)

    @staticmethod
    def _tracked_lane(lane, marked):
        return (marked and marked.valid and marked.source == 'painted_lane'
                and not (isinstance(marked, PaintedLaneGuidance) and marked.green_crossing)
                and not marked.partially_visible and marked.observation_age_s == 0. and not marked.pavement_unverified
                and lane and lane.valid and lane.reason == 'tracking'
                and min(lane.left_rows, lane.right_rows) >= 7 and lane.extent_m >= 9.5
                and max(lane.left_continuous_m, lane.right_continuous_m) >= 5.
                and lane.residual_m <= .05)

    def _continuation(self, lane, marked):
        # A flank can look like a junction despite a clear through lane. A
        # painted line or a green signal alone cannot establish that lane.
        if not self._tracked_lane(lane, marked) or not abs(lane.quadratic) <= .006:
            return False
        # Require independent, uninterrupted semantic road beyond the 7 m
        # paint target. Do not use the extrapolated part to steer.
        x = np.arange(2.25, 12.01, .25)
        y = -lane.center(x)
        return bool(np.max(np.abs(y)) < .9 and self._band(np.column_stack((x, y))) is not None)

    def _straight_crossing(self, lane, marked, signal, speed, obstacles, continuing):
        """Verify the entrance and the full path independently of the crossing fit."""
        if (not isinstance(marked, PaintedLaneGuidance) or not marked.green_crossing
                or not marked.valid or marked.source != 'painted_lane' or marked.partially_visible
                or marked.observation_age_s != 0. or marked.pavement_unverified
                or not (marked.target_x_m == 7. and abs(marked.target_y_m) < .28)
                or not self.cam.calibrated or speed > 3. or obstacles or signal.stop is not None
                or not front_pair(signal, self.cam, 'green') or signal.green_pair_frames < 4):
            return False
        heads = [l for l in signal.lamps if l.relevant and l.color != 'off']
        centres = sorted(.5*(l.box[0]+l.box[2]) for l in heads)
        if (len(heads) != 2 or any(l.color != 'green' or l.shape not in ('round', 'arrow_up') for l in heads)
                or not centres[0] < self.cam.cx < centres[1]):
            return False
        # The near bar eventually passes out of sight. Only uninterrupted
        # progress under current green heads may then carry the same path.
        if not (continuing and speed > _AT_REST_MPS):
            if not (marked.entry_markings and lane and lane.reason in ('tracking', 'one_side')
                    and lane.extent_m >= 7. and lane.residual_m < .06
                    and max(lane.left_rows, lane.right_rows) >= 16
                    and max(lane.left_continuous_m, lane.right_continuous_m) >= 5.
                    and max(abs(lane.center(d)) for d in (3., 5., 7.)) < .28):
                return False
        x = np.arange(2.25, 15.01, .25)
        return self._band(np.column_stack((x, np.zeros_like(x)))) is not None

    def _marked_bend(self, lane, marked, signal, speed, obstacles, pavement):
        """Reacquire the measured lane on a bend beside a latched side opening."""
        if (not self.cam.calibrated or speed > 3. or obstacles or signal.lamps or signal.stop is not None
                or signal.state != 'none' or signal.observation_age_s != 0.
                or not self._tracked_lane(lane, marked) or not isinstance(marked, PaintedLaneGuidance)
                or not (.006 < abs(lane.quadratic) <= .02 and lane.extent_m >= 10.
                        and marked.target_x_m == 7. and abs(marked.target_y_m + lane.center(7.)) < .05
                        and abs(lane.center(3.)) <= .5 and .5 <= abs(marked.target_y_m) <= 1.25)):
            return False
        # A short glimpse of the other edge cannot distinguish an opening
        # from a continuing lane. Require a full solid edge opposite another
        # solid edge or two independently verified dashes in this exposure.
        if (not (marked.clear_solid_bend or marked.paired_dashes)
                or max(lane.left_continuous_m, lane.right_continuous_m) < 7. or self._exits(pavement)):
            return False
        x = np.arange(2.25, 12.01, .25)
        y = -lane.center(x)
        # Check pavement beyond the measured target without moving it.
        return (np.all(np.diff(y)*marked.target_y_m > 0.)
                and self._band(np.column_stack((x, y))) is not None)

    @staticmethod
    def _wait():
        return RoadGuidanceOutput(source='visual_fork', reason='岔路通行范围待确认')

    @staticmethod
    def _turn(end):
        x = np.arange(2.25, 11.01, .25)
        return np.column_stack((x, end * (x / 10.)**2))

    def _same_turn(self, lane, marked, signal, obstacles):
        # Both edges must be observed on the selected bend. Compare the
        # entire measured centre, including the actual steering target.
        if not (self._tracked_lane(lane, marked) and lane.extent_m >= 10.
                and marked.target_x_m == 7. and abs(marked.target_y_m + lane.center(7.)) < .05):
            return False
        if not min(lane.left_continuous_m, lane.right_continuous_m) >= 5.:
            # Two dashes may replace one continuous edge only on an empty,
            # unlit bend. Both road edges must independently trace the paint
            # and the selected exit. An open plaza or another lane cannot.
            if not (isinstance(marked, PaintedLaneGuidance) and marked.paired_dashes
                    and not obstacles and not signal.lamps and signal.stop is None
                    and signal.observation_age_s == 0. and self.cam.calibrated):
                return False
            road = self._single_road()
            if road is None:
                return False
            forward, centres, widths = road
            observed = forward <= lane.extent_m
            x = forward[observed]
            half = 1.75*np.hypot(1., lane.slope + 2.*lane.quadratic*x)
            # A matching centre alone could hide two edges inside the paint.
            error = np.abs(centres[observed] + lane.center(x)) + np.abs(.5*widths[observed] - half)
            if not (np.max(error) <= .25 and
                    np.max(np.abs(centres-self.chosen_end*(forward/10.)**2)) <= _MAX_EXIT_SHIFT_M):
                return False
        x = np.arange(2.25, 10.01, .25)
        y = -lane.center(x)
        return (np.max(np.abs(y - self.chosen_end * (x / 10.)**2)) <= _MAX_EXIT_SHIFT_M
                and self._band(np.column_stack((x, y))) is not None
                and self._band(self._turn(self.chosen_end)) is not None)

    def _open_handoff(self, speed):
        # A parallel road can be clear straight ahead while the chosen exit
        # is blocked. If not yet aligned, require uninterrupted, unmarked
        # pavement between both directions. Only veto a handoff here, never
        # steer from the previous endpoint or a band between the two roads.
        if abs(self.chosen_end) <= self.half:
            return True
        # Mere open pavement cannot complete a turn while braked. The
        # original exit can still be observed and followed from a stop.
        if speed <= _AT_REST_MPS:
            return False
        steps = math.ceil(abs(self.chosen_end) / self.half)
        ends = np.linspace(self.chosen_end, 0., steps, endpoint=False)
        return all(self._band(self._turn(end)) is not None for end in ends)

    def _single_road(self):
        """Measure a single contiguous road bounded on both sides in this frame."""
        # A broad junction or parallel road also has clear pavement ahead.
        # Require two visible edges on every section, too close together
        # for two full driving bands, from the near road to beyond the turn.
        x, y = np.meshgrid(np.arange(2.25, 11.01, .25), _LATERAL_GRID_M, indexing='ij')
        u, v = self.cam.ground_to_image(x/self.scale, y/self.scale)
        h, w = self.mask.shape
        u = (u*w/self.cam.width).reshape(x.shape).astype(np.float32)
        v = (v*h/self.cam.height).reshape(x.shape).astype(np.float32)
        road = cv2.remap(self.mask, u, v, cv2.INTER_NEAREST) > 0
        counts = road.sum(axis=1)
        if counts.min()*.1 < 2*self.half or counts.max()*.1 >= 4*self.half or road[:, [0, -1]].any():
            return None
        first = road.argmax(axis=1)
        last = road.shape[1]-1-road[:, ::-1].argmax(axis=1)
        rows = np.arange(len(first))
        visible = (u >= 0.) & (u < w-.5) & (v >= 0.) & (v < h-.5)
        if (np.any(last-first+1 != counts) or not visible[rows, first-1].all()
                or not visible[rows, last+1].all()):
            return None
        centres = (first+last)*.05 + _LATERAL_GRID_M[0]
        return x[:, 0], centres, counts*.1

    def _returning_road(self, speed):
        """A single bend returning towards the camera axis is no longer a fork."""
        road = self._single_road()
        if road is None:
            return None
        forward, centres, _ = road
        # The far section must be on the selected side, continuous with
        # its last observed exit and curving back, never across the axis.
        side = np.sign(self.chosen_end)*centres
        far = side[forward >= 9.]
        if (side.min() < -.1 or side.max() > self.half or np.max(np.abs(np.diff(side))) > .25
                or far.min() <= 0. or far[0]-far[-1] <= .3
                or abs(self.chosen_end)-far[0] > _MAX_EXIT_SHIFT_M
                or self._band(self._turn(0.)) is None or not self._open_handoff(speed)):
            return None
        return float(np.median(centres[forward >= 9.]))

    def _current_signal(self, signal, t, speed, lane, marked, blocked):
        # The recognizer reports time since the last confirmed colour even
        # on empty images long after that light has left the field of view.
        # Track its provenance only. A prior green never grants a crossing.
        if signal is None or not signal.enabled:
            self._green_at = None
            return False
        if (signal.state not in ('none', 'green') or signal.raw_state not in ('none', 'green')
                or signal.stop is not None
                or any(l.relevant and l.color not in ('off', 'green') for l in signal.lamps)):
            self._green_at = None
        elif (not blocked and not signal.turning and signal.state == signal.raw_state == 'green'
              and signal.observation_age_s == 0.
              and any(l.relevant and l.color == 'green' and l.shape in ('round', 'arrow_up') for l in signal.lamps)):
            self._green_at = t
            self._lane_after_green = False
        if signal.state != signal.raw_state:
            return False
        if signal.observation_age_s == 0.:
            return True
        # First re-establish a moving, two-sided lane on current empty
        # images. A stop, lost light, or unrelated timestamp cannot do so.
        return (signal.state == 'none' and not signal.lamps and self._green_at is not None
                and signal.observation_age_s > 0.
                and abs(t - signal.observation_age_s - self._green_at) < 1e-6
                and (self._lane_after_green or (speed > _AT_REST_MPS and self._tracked_lane(lane, marked))))

    def _distant_vote(self, signal, t, speed, lane, marked, image, offset_m):
        """Keep an established straight lane during a brief, unresolved colour vote."""
        if (self._clear_lane_at is None or 'lane' not in self.votes
                or not 0. < t-self._clear_lane_at <= .5 or not .8 < speed <= 3.
                or not self.cam.calibrated or image is None or not 0. <= offset_m < math.inf
                or image.shape != (self.cam.height, self.cam.width, 3)
                or signal is None or not signal.enabled or signal.turning or signal.state != 'none'
                or signal.raw_state not in ('red', 'yellow') or signal.observation_age_s != 0.
                or signal.stop is not None or signal.stop_measured
                or not self._tracked_lane(lane, marked) or lane.residual_m > .03
                or max(abs(lane.center(x)) for x in (3., 7., 9.)) > .35):
            return False
        heads = [l for l in signal.lamps if l.relevant and l.color != 'off']
        if len(heads) != 1:
            return False
        lamp = heads[0]
        x, y, u, v = lamp.box
        # A single small housing close to the horizon cannot select a fork,
        # join a crossing or grant a restart. Check the pavement again now.
        return (lamp.color == signal.raw_state and lamp.shape == 'unknown' and 0. < lamp.score < .35
                and 0. <= x < u <= self.cam.width and 0. <= y < v
                and 0. < self.cam.horizon_v()-v < .1*self.cam.fy
                and u-x <= .02*self.cam.fx and v-y <= .04*self.cam.fy
                and _clear_approach(image, self.cam, offset_m)
                and transverse_bar(image, self.cam, offset_m) is None
                and zebra_edge(image, self.cam, offset_m) is None)

    def update(self, pavement, t, speed, *, signal, obstacles, marked, lane, blocked, verified_mask=None,
               unmarked_fork=False, image=None, offset_m=math.nan):
        self.through = False
        continuing, self._crossing = self._crossing, False
        self._stop_lane = None
        self._flanks.clear()
        self.mask = None
        committed = self.chosen_end is not None
        pending, self._pending_exit = self._pending_exit, None
        previous_exit, self._last_exit = self._last_exit, None
        closing_steps, self._closing_steps = self._closing_steps, 0
        if not math.isfinite(t) or (self.times and t <= self.times[-1]):
            self._divider = None
            self.votes.pop('crossing', None)
            self._clear_lane_at = None
            if not self.times or t != self.times[-1]:
                self.votes.clear()
                self._green_at = None
            return self._wait() if committed else None
        if interrupted(t, self.times, self.gap):
            self._divider = None
            self.times.clear()
            self.votes.clear()
            pending = None
            previous_exit = None
            continuing = False
            closing_steps = 0
        self.times.append(t)
        if speed <= _AT_REST_MPS:
            pending = None
        # Yaw alone sets turning even on unlit roads. Only continue an
        # already moving, uninterrupted choice with absolutely no heads,
        # stops or obstacles. Never acquire a new exit or hand off here.
        current = self._current_signal(signal, t, speed, lane, marked, blocked)
        voting = (not current and not committed and not blocked
                  and self._distant_vote(signal, t, speed, lane, marked, image, offset_m))
        if ((not current and not voting)
                or blocked or not 0. <= speed <= 4.5 or not 0. < self.scale < math.inf
                or pavement is None or pavement.ndim != 2 or not pavement.size
                or (signal.turning and (previous_exit is None or speed <= _AT_REST_MPS or obstacles
                                        or signal.state != 'none' or signal.lamps or signal.stop is not None))):
            self.votes.clear()
            return self._wait() if committed else None
        stopping = signal.state in ('red', 'yellow')
        if stopping:
            # Range and queue selection run after anchoring. Keep only this
            # frame's geometry for that check, never a turn or crossing vote.
            self.votes.clear()
            if committed:
                return self._wait()
            if (not self.cam.calibrated or not self._tracked_lane(lane, marked)
                    or not front_pair(signal, self.cam, signal.state)
                    or any(l.color != signal.state or l.shape not in ('round', 'arrow_up')
                           for l in signal.lamps if l.relevant and l.color != 'off')):
                return None
        elif not voting and (signal.state not in ('none', 'green')
                             or any(l.relevant and l.color in ('red', 'yellow') for l in signal.lamps)):
            self.votes.clear()
            return self._wait() if committed else None
        # Follow measured paint on marked roads. Do not turn across a
        # divider, across a controlled intersection or into a parallel lane.
        # The tracker can return None before its first lock even with one
        # divider or a stop bar in view. In a fork veto a generic fallback
        # until the current image independently establishes an unmarked road.
        search = ((marked is None and lane is None)
                  or (unmarked_fork and not (marked and marked.valid) and lane is not None
                      and lane.reason == 'no_markings' and not lane.valid))
        if not search and not (marked and marked.valid) and (committed or self._exits(pavement)):
            self.votes.clear()
            return self._wait()
        exits = self._exits(pavement, pending) if (search and signal.state == 'none' and signal.stop is None
                                                  and not any(l.relevant and l.color != 'off' for l in signal.lamps)) else []
        if not exits and not committed and not (marked and marked.valid):
            self.votes.clear()
            return None
        mask = self.mask = (pavement >= .5).astype(np.uint8)
        h, w = mask.shape
        # Only the measured straight lane can use its own verified empty
        # corners. Every candidate turn still sees the complete rectangles.
        use_corners = (not committed and verified_mask is not None and verified_mask.shape == mask.shape
                       and verified_mask.dtype == np.bool_ and self._tracked_lane(lane, marked)
                       and abs(lane.quadratic) <= .006)
        for ob in obstacles:
            if not all(math.isfinite(value) for value in ob.box):
                self.votes.clear()
                return self._wait() if committed else None
            a, b, c, d = ob.box
            x1, x2 = np.clip([int(a*w/self.cam.width)-3, int(c*w/self.cam.width)+4], 0, w)
            y1, y2 = np.clip([int(b*h/self.cam.height)-3, int(d*h/self.cam.height)+4], 0, h)
            if (use_corners and ob.cls == 'car' and ob.track_id is not None
                    and ob.detection_source == 'detector' and ob.observation_age_s == 0.
                    and not ob.wiper_overlap and not ob.wiper_contact_occluded
                    and ((a <= 3 and c < self.cam.cx) or (a > self.cam.cx and c >= self.cam.width-3))):
                corner = verified_mask[y1:y2, x1:x2]
                if corner.any():
                    # Intersection only. A missing road pixel or another
                    # obstacle cannot be painted back into the route.
                    mask[y1:y2, x1:x2] &= corner
                    self._flanks.append(ob)
                    continue
            mask[y1:y2, x1:x2] = 0
        if voting:
            # No new route votes and no extension of the half-second window.
            # A lost lane or obstacle immediately breaks continuity.
            if (abs(self.votes['lane'][2] - marked.target_y_m) <= _MAX_EXIT_SHIFT_M
                    and self._continuation(lane, marked)):
                self.through = True
            else:
                self.votes.clear()
            return None
        if stopping:
            if self._continuation(lane, marked):
                self._stop_lane = signal, lane
            return None
        if not committed and self._straight_crossing(lane, marked, signal, speed, obstacles, continuing):
            self.votes = {k: v for k, v in self.votes.items() if k == 'crossing'}
            self._crossing = self.through = self._confirmed('crossing', marked.target_y_m, t)
            return None
        clear = False
        if committed and len(exits) <= 1:
            x = np.arange(2.25, 10.01, .25)
            clear = self._band(np.column_stack((x, np.zeros_like(x)))) is not None
            if clear and abs(self.chosen_end) <= self.half:
                # Once aligned with the road, confirm the normal handoff.
                exits = []
        if not exits:
            # No fork was visible this frame. Keep the choice but never
            # carry a confirmed exit through a missing view of the road.
            if signal.turning:
                self.votes.clear()
                return self._wait()
            if committed and marked is not None and abs(self.chosen_end) > self.half:
                # A paint lock survives the loss of stripes. Only an
                # explicit absence after moving into the same single exit
                # can begin a separate, three-frame unmarked handoff.
                if (search and clear and speed > _AT_REST_MPS and not obstacles
                        and signal.state == 'none' and not signal.lamps and signal.stop is None
                        and (closing_steps >= 2 or 'return' in self.votes)):
                    key, end = 'return', self._returning_road(speed)
                elif signal.state == 'none' and self._same_turn(lane, marked, signal, obstacles):
                    key, end = 'bend', marked.target_y_m
                else:
                    end = None
                if end is None:
                    self.votes.clear()
                    return self._wait()
                self.votes = {k: v for k, v in self.votes.items() if k == key}
                if not self._confirmed(key, end, t):
                    return self._wait()
                self.chosen_end = None
                self.votes.clear()
                return None
            self.votes = {k: v for k, v in self.votes.items() if k in ('lane', 'straight', 'marked_bend')}
            if committed and not self._open_handoff(speed):
                self.votes.clear()
                return self._wait()
            if self._continuation(lane, marked):
                self.votes.pop('marked_bend', None)
                self.through = self._confirmed('lane', marked.target_y_m, t)
                self._clear_lane_at = t if self.through and signal.state == 'none' else None
                if (self.through and signal.state == 'none' and self._green_at is not None
                        and speed > _AT_REST_MPS and not obstacles):
                    self._lane_after_green = True
            else:
                self.votes.pop('lane', None)
                if not committed and self._marked_bend(lane, marked, signal, speed, obstacles, pavement):
                    self.through = self._confirmed('marked_bend', marked.target_y_m, t)
                else:
                    self.votes.pop('marked_bend', None)
            if committed:
                # Require a current continuous road before handing control
                # back to the ordinary follower. A dropout is not an exit.
                if not clear:
                    self.votes.pop('straight', None)
                if not self.through and not (clear and self._confirmed('straight', 0., t)):
                    return self._wait()
                self.chosen_end = None
                self.votes.pop('straight', None)
            return None

        current = {}
        # An exit moves from left/right to ahead as we turn into it. Track
        # its order in the full fork, before removing occupied branches.
        # A different number of exits cannot inherit the old votes.
        for index, end in enumerate(exits):
            key = len(exits), index
            if committed and not self._matches_exit(key, end, pending):
                continue
            path = self._turn(end)
            band = self._band(path)
            if band is not None:
                current[key] = (path, band, end)
        if committed and len(current) != 1:
            self.votes.clear()
            return self._wait()
        ready = [k for k, (_, _, end) in current.items() if self._confirmed(k, end, t)]
        self.votes = {k: v for k, v in self.votes.items() if k in current}
        if committed:
            selected = next(iter(current))
        elif ready:
            selected = self.rng.choice(ready) if len(ready) > 1 else ready[0]
        else:
            return self._wait() if not current else None
        path, (polygon, pixels), end = current[selected]
        if signal.turning and (selected != previous_exit or selected not in ready):
            self.votes.clear()
            return self._wait()
        if selected not in ready:
            # Never move the chosen endpoint on a WAIT. Only a continuous
            # series on the same branch can track the turn while rolling.
            # Bound both frame-to-frame motion and total provisional drift.
            if pending is not None and pending.follows(selected, end, self.half):
                self._pending_exit = _PendingExit(selected, pending.first_m, end)
            elif speed > _AT_REST_MPS and abs(end - self.chosen_end) <= _MAX_EXIT_SHIFT_M:
                self._pending_exit = _PendingExit(selected, end, end)
            return self._wait()
        # At rest, small fluctuations of the measured centre must not
        # accumulate into a different branch. A later frame still needs
        # current clearance at its own observed centre, even at zero speed.
        if (selected == previous_exit == (1, 0) and not obstacles
                and speed > _AT_REST_MPS and self.chosen_end*end > 0.
                and .1 <= abs(self.chosen_end)-abs(end) <= _MAX_EXIT_SHIFT_M):
            self._closing_steps = closing_steps+1
        if not committed or speed > _AT_REST_MPS:
            self.chosen_end = end
        if speed > _AT_REST_MPS:
            self._last_exit = selected
        side = '左' if end > 1.25 else '右' if end < -1.25 else '前'
        target = path[np.searchsorted(path[:, 0], 7.)]
        return RoadGuidanceOutput(valid=True, source='visual_fork', speed_mps=speed, confidence=.75,
                                  reason=f'岔路已选{side}方，减速通过', near_connected=True,
                                  center_ground=path, polygon_ground=polygon, polygon_px=pixels,
                                  target_x_m=target[0], target_y_m=target[1], width_m=self.half*2,
                                  lookahead_m=float(np.linalg.norm(target)),
                                  distance_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()))

    def can_approach(self, signal, guidance, speed, fsm):
        """A visible side opening can precede a measured stop bar in our lane."""
        if (self._stop_lane is None or signal is not self._stop_lane[0]
                or not fsm.signal_enabled or fsm.waiting_for_green or fsm.start_signal_pending
                or signal.stop is None or signal.stop.kind != 'stop_line'
                or not 0. <= signal.stop.row_v < self.cam.height
                or guidance.polygon_ground is None or not self.supports(guidance)):
            return False
        lane = self._stop_lane[1]
        depth, _ = self.cam.image_to_ground([self.cam.cx], [signal.stop.row_v])
        # The range uses the bumper origin. The image row and measured
        # paint extent use the camera origin. Never pass an earlier queue
        # or assume a distant lamp is a stopping point.
        if (not signal.stop.distance_m <= depth[0]+.1 or not depth[0] <= lane.extent_m
                or not abs(guidance.target_y_m + lane.center(guidance.target_x_m)) <= .35):
            return False
        return can_approach_stop(signal, speed, verified_path=True, moving=fsm.moving,
                                 reaction=fsm.reaction, decel=fsm.decel, signal_near=fsm.signal_near)

    def divided_lane(self, side, t, speed, image, markings, marked, guidance, signal, obstacles):
        """Recheck the current straight lane beside a possible opening.

        A short opposite dash cannot establish a route. Require a measured
        double divider *on the opening side* and the obstacle-masked pavement
        of this exposure all the way past the target. Never clear the latch.
        """
        previous, self._divider = self._divider, None
        if (side not in ('左', '右') or self.chosen_end is not None or self.mask is None
                or not self.times or self.times[-1] != t or not 0. <= speed <= 3.
                or image is None or not self.cam.calibrated or guidance is None or not self.supports(guidance)
                or not guidance.restart_path_verified or guidance.restart_path_blocked
                or signal is None or not signal.enabled or signal.turning or signal.stop is not None
                or signal.state != 'none' or signal.raw_state != 'none' or signal.observation_age_s != 0.
                or signal.stop_measured or signal.distant_stop_candidate or signal.unresolved_amber
                or any(l.relevant and l.color != 'off' for l in signal.lamps)
                or marked is None or not marked.valid or marked.source != 'painted_lane'
                or marked.partially_visible or marked.pavement_unverified or marked.observation_age_s != 0.
                or not math.isfinite(marked.target_y_m) or getattr(marked, 'green_crossing', False)
                or markings is None or not markings.locked or not markings.straight_entry
                or not markings.times or markings.times[-1] != t or markings.unmarked_fork
                or any(ob.in_corridor or (ob.cls in ('person', 'bicycle', 'motorcycle')
                       and ob.box[0] <= .65*self.cam.width and ob.box[2] >= .35*self.cam.width)
                       for ob in obstacles)):
            return False
        lane = markings.lane
        if (not lane or not lane.valid or lane.reason != 'tracking' or not lane.extent_m >= 10.
                or not lane.residual_m <= .025 or not abs(lane.quadratic) <= .003
                or min(lane.left_rows, lane.right_rows) < 4
                or min(lane.left_continuous_m, lane.right_continuous_m) < .5
                or not (lane.left_continuous_m if side == '左' else lane.right_continuous_m) >= 7.):
            return False
        x = np.arange(2.25, 12.01, .25)
        y = -lane.center(x)
        if (not np.max(np.abs(y)) <= .35 or self._band(np.column_stack((x, y))) is None
                or not _parallel_divider(image, self.cam, lane, side, self.mask, adjacent=True)
                or not markings._clear_of_crossings(image)
                or zebra_edge(image, self.cam, markings.offset_m) is not None):
            return False
        start, count = t, 1
        if (previous and previous[0] == side and 0. < t-previous[1] <= min(.4, self.gap)
                and len(self.times) >= 2 and self.times[-2] == previous[1]
                and abs(previous[2]-marked.target_y_m) <= .15):
            start, count = previous[3], previous[4]+1
        self._divider = side, t, marked.target_y_m, start, count
        return count >= 3 and t-start >= self.confirm-1e-9

    def supports(self, guidance):
        """Revalidate the actual anchored path, including its near blend."""
        if (not guidance.valid or not guidance.vehicle_anchored or guidance.partially_visible
                or guidance.pavement_unverified or guidance.observation_age_s != 0.
                or guidance.center_ground is None or self.mask is None
                or any(ob.in_corridor or not ob.lane_outside for ob in self._flanks)
                or guidance.source != ('visual_fork' if self.chosen_end is not None else 'painted_lane')):
            return False
        path = guidance.center_ground
        if (len(path) < 3 or path[-1, 0] < guidance.target_x_m - .25
                or abs(np.interp(guidance.target_x_m, *path.T) - guidance.target_y_m) > .55):
            return False
        # The anchored restart check already covered the visible ground
        # up to the measured path. Re-check that path from its first station
        # without projecting the display base onto the bonnet again.
        start = 2.25 if guidance.restart_path_verified else 2.
        return self._band(path[path[:, 0] >= start]) is not None
