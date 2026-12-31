"""Keep current pavement evidence and its original moving references together."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..planning.braking import braking_speed as _braking_speed
from .hazards import _contrast_boxes, pavement_cover, same_stopped_cover
from .passing import (HAZARD_CLASSES, HazardAssessor, confirmed_low_profile, consistent_outline,
                      object_size, profiled_component, registered_range, same_outline)
from .pavement_patch import (advancing_outline, compact_ground_match, full_colour_width, growth_observation,
                             pavement_patch, same_road_component, same_stopped_patch)
from .road_loss import ego_ground_homography
from .road_motion import passage_advance, passage_view
from .road_profile import ContactHistory, RoadProfiles, camera_geometry


def visible_braking_speed(camera, horizon, zone_mid, bottom, reaction, decel):
    """Speed in m/s for stopping inside the camera's mid-to-near road span.

    The bumper offset cancels because both limits are on the same ground
    plane. This can only reduce propulsion. It never certifies a clear path.
    """
    if (camera is None or not camera.calibrated or not 0. < zone_mid < 1.
            or not 0. < bottom <= 1. or not 0. < decel < math.inf
            or not 0. <= reaction < math.inf or not 0. <= horizon < camera.height):
        return None
    far = horizon + zone_mid*(camera.height-horizon)
    near = bottom*camera.height-1.
    if not far < near:
        return None
    depths, _ = camera.image_to_ground([camera.cx]*2, [far, near])
    if not 0. < depths[1] < depths[0] < math.inf:
        return None
    return _braking_speed(float(depths[0]-depths[1]), reaction, decel)


@dataclass(frozen=True)
class SurfaceMatch:
    reference: object
    warp: object
    older: tuple
    anchor: object
    box: tuple
    kind: str


def valid_cover_range(ob):
    return (ob.track_id is not None and ob.detection_source == 'detector'
            and ob.observation_age_s == 0. and not ob.wiper_contact_occluded and not ob.wiper_overlap
            and ob.distance_valid and ob.distance_status in ('measured', 'estimated', 'low')
            and ob.distance_source != 'track_predicted' and 0. < ob.distance_observation_m < math.inf
            and not ob.distance_conflict and not ob.distance_borrowed and not ob.distance_limited)


def rolling_patch_support(obstacles, matches, camera, assessor, speed):
    """Keep the observed ground under an isolated moving footprint for fitting only."""
    if not matches or not .8 < speed <= 3. or not camera.calibrated or not assessor.enabled:
        return set()
    accepted = set()
    for ob in obstacles:
        match = matches.get(id(ob))
        if (match is None or match.kind != 'patch' or tuple(ob.box) != match.box
                or ob.cls != 'object' or not valid_cover_range(ob)
                or not 0. < ob.distance_forward_m <= assessor.within):
            continue
        # Even a flat-looking, well registered centre cannot shrink a box
        # touching another hazard. Apply the configured height to the union.
        whole, _ = assessor._cluster(ob, obstacles)
        width, height = object_size(camera, whole.box, assessor.size)
        if whole is ob and 0. < width <= assessor.small_w and 0. < height <= assessor.low:
            accepted.add(id(ob))
    return accepted


def moving_patches_outside_path(pending, obstacles, t, markings, marked, prediction,
                                predicted_corridor, planned, guidance):
    """Keep an existing restart verification only for positively separated flanks."""
    if (not pending or not math.isfinite(t) or markings is None or not markings.locked or not markings.straight_entry
            or markings.crossing or markings.boundary_hold or not markings.times or markings.times[-1] != t
            or not markings.lane or not markings.lane.valid or markings.lane.reason != 'tracking'
            or min(markings.lane.left_rows, markings.lane.right_rows) < 8
            or prediction is None or not prediction.valid or prediction.source != 'constant_speed_yaw'
            or prediction.motion_observation_status != 'observed' or prediction.motion_observation_age_s != 0.
            or prediction.wiper_guard_active or guidance is None or not guidance.vehicle_anchored
            or guidance.restart_path_blocked or not guidance.restart_path_verified):
        return False
    camera = markings.camera
    paths = (marked, planned, guidance)
    if (camera is None or not camera.calibrated or not 0. < markings.body_width <= prediction.width_m < math.inf
            or any(path is None or not path.valid or path.source != 'painted_lane'
                   or path.observation_age_s != 0. or path.pavement_unverified or path.partially_visible
                   or not markings.body_width <= path.width_m < math.inf for path in paths)
            or marked.polygon_px is not markings.band):
        return False
    targets = {id(ob): ob for ob in obstacles if id(ob) in pending}
    if len(targets) != len(pending) or any(ob.in_corridor for ob in targets.values()):
        return False

    # Each band already includes the vehicle and its configured margins. Use
    # their entire lateral extent, but only rows observed in ALL four bands.
    # A negative occupancy vote alone can mean clipping or a partial overlap.
    left, right, top, bottom = camera.width, 0., 0., camera.height
    for band in (markings.band, predicted_corridor, planned.polygon_px, guidance.polygon_px):
        px = np.ascontiguousarray(band, np.float32)
        if (px.ndim != 2 or px.shape[1] != 2 or len(px) < 4 or not np.isfinite(px).all()
                or cv2.contourArea(px) < 2.):
            return False
        x0, y0 = px.min(axis=0)
        x1, y1 = px.max(axis=0)
        if not (0. <= x0 < x1 < camera.width and 0. <= y0 < y1 < camera.height):
            return False
        left, right = min(left, x0), max(right, x1)
        top, bottom = max(top, y0), min(bottom, y1)

    pad = max(4, round(.007*camera.width))  # same surround as pavement_patch
    width = max(path.width_m for path in paths)
    for ob in targets.values():
        if (not abs(ob.distance_lateral_m) <= ob.distance_m or not 0. < ob.size_width_m < math.inf
                or not 0. < ob.distance_scale < math.inf):
            return False
        # A manual scale may increase a reported distance. Either the scaled
        # or original range can veto the image evidence, never enlarge it.
        lateral = ob.distance_lateral_m / max(1., ob.distance_scale)
        boxes = (ob.box,) if ob.detector_box is None else (ob.box, ob.detector_box)
        for box in boxes:
            if np.shape(box) != (4,):
                return False
            a, y, b, end = box
            if not (0. < a < b < camera.width-1 and top < y < end < bottom):
                return False
            side = 1 if b+pad < left else -1 if a-pad > right else 0
            if not .5*(width+ob.size_width_m) < side*lateral:
                return False
    return True


@dataclass
class PassageLimit:
    """Only restrict propulsion while a measured low contact passes under the car."""

    remaining_m: float = 0.
    limit_mps: float = math.inf
    speed_key: object = None
    view: tuple | None = None
    geometry: tuple | None = None
    span_s: float = 0.
    span_m: float = 0.

    def retain(self, camera, footprint, rear_axle, limit):
        left, top, right, _ = footprint
        far, _ = camera.image_to_ground([left, right], [top-1.]*2)
        if not (np.isfinite(far).all() and min(far) > 0. and 0. < limit < math.inf):
            return
        # A missing rear offset cannot certify clearance of the rear wheels.
        back = rear_axle if rear_axle is not None and 0. < rear_axle < math.inf else math.inf
        # Never credit travel before the latest footprint measurement.
        if self.span_s:
            self.interrupt()
        self.remaining_m = max(self.remaining_m, float(max(far))+back)
        self.limit_mps = min(self.limit_mps, limit)

    def interrupt(self):
        """Discard travel evidence without changing the speed cap or remaining clearance."""
        self.view = self.geometry = None
        self.span_s = self.span_m = 0.

    def advance(self, cam, motion, dt, previous, speed, key, view):
        old_view, self.view = self.view, view
        span_s, span_m = self.span_s, self.span_m
        self.span_s = self.span_m = 0.
        old_geometry, self.geometry = self.geometry, camera_geometry(cam) if view is not None else None
        old_key = self.speed_key
        if key is None or old_key is None or key > old_key:
            self.speed_key = key
        if (not self.remaining_m or cam is None or not cam.calibrated or not 0. < dt <= .35
                or self.geometry != old_geometry
                or not (0. < previous <= 3. and 0. < speed <= 3.) or not getattr(motion, 'valid', False)
                or not abs(motion.observation_dt_s-dt) <= .01 or not abs(motion.yaw_rate_deg_s) < 6.):
            return
        if (old_view is None or view is None or (key is None) != (old_key is None)
                or (key is not None and not key > old_key) or span_s+dt > .6):
            return
        # At crawl speed the rigid fit cannot resolve consecutive exposures.
        # Keep a single, non-overlapping baseline across continuous samples.
        # Speed bounds the measurement but never supplies distance by itself.
        bound = span_m + min(previous, speed)*dt
        if bound < .03 and span_s+dt < .35:
            self.view = old_view
            self.span_s, self.span_m = span_s+dt, bound
            return
        step = min(bound, passage_advance(old_view, view, cam))
        self.remaining_m = max(0., self.remaining_m-step)
        if not self.remaining_m:
            self.limit_mps = math.inf


class NearFieldGuard:
    """A lost near contact may be below the visible road after braking.

    Project only to detect a loss of visibility. Neither the projection nor
    elapsed time can prove that an obstruction has cleared. Keep this state
    separate from the detector and the short-lived pavement fit history.
    """

    def __init__(self, rear_axle=None):
        self.rear_axle = rear_axle
        self.reset()

    def reset(self):
        self.passage = PassageLimit()
        self.contacts = {}
        self.hidden = set()
        self.braking = set()
        self.contact_limit_mps = None
        self.approach_at = None
        self.stamp = None
        self.speed = math.nan

    def easing_off(self, detected, t, speed):
        """Suppress throttle chatter across one short association gap while moving."""
        previous = self.approach_at
        if not math.isfinite(t) or (previous is not None and t <= previous):
            return bool(detected or previous is not None)
        if detected:
            self.approach_at = t
            return True
        self.approach_at = None
        return previous is not None and t-previous <= .4 and 0. < speed < math.inf

    def _record_braking(self, obstacles, camera, bottom, speed, reaction, decel, covers, *, current):
        """Share the current contact budget between propulsion and the brake latch.

        An ordinary contact must be stoppable before the last visible road
        row. For a positively remeasured low surface, bound progress by the
        nearer of the current contact and fused bumper distances instead.
        Loss of a measurement immediately restores the visible-edge bound.
        """
        self.contact_limit_mps = None
        if (camera is None or not camera.calibrated or not 0. < bottom <= 1.
                or not 0. < decel < math.inf or not 0. <= reaction < math.inf):
            return
        limit = camera.height*bottom-1.
        for ob in obstacles:
            if (ob.cls not in HAZARD_CLASSES or not ob.in_corridor or ob.zone not in ('mid', 'near', 'truncated')
                    or ob.track_id is None or ob.detection_source != 'detector' or ob.observation_age_s != 0.
                    or id(ob) in covers):
                continue
            left, _, right, foot = HazardAssessor.footprint(ob)
            span = 0.
            if foot < limit:
                depth, _ = camera.image_to_ground([left, right]*2, [foot, foot, limit, limit])
                if np.isfinite(depth).all():
                    span = float(min(depth[:2]-depth[2:]))
            if (current and confirmed_low_profile(ob) and profiled_component(ob)
                    and registered_range(ob) and 0. < ob.distance_scale < math.inf
                    and sum(o.track_id == ob.track_id for o in obstacles) == 1):
                # The ROI ends before the image does. Ground and depth
                # distances are unscaled bumper ranges. Include the lateral
                # offset so a flank cannot lengthen the available span.
                lateral = abs(ob.distance_lateral_m)
                distance = min(ob.distance_ground_m, ob.distance_depth_m) * min(1., ob.distance_scale)
                if 0. <= lateral < distance and foot < camera.height-3:
                    forward = math.sqrt(distance**2-lateral**2)
                    if span <= forward:
                        self.passage.retain(camera, HazardAssessor.footprint(ob), self.rear_axle,
                                            _braking_speed(min(ob.distance_forward_m, forward), reaction, decel))
                    span = max(span, min(ob.distance_forward_m, forward))
            cap = _braking_speed(span, reaction, decel)
            if self.contact_limit_mps is None or cap < self.contact_limit_mps:
                self.contact_limit_mps = cap
            if 0. < speed < math.inf and speed >= cap and not confirmed_low_profile(ob):
                self.braking.add(ob.track_id)

    def _can_see(self, box, camera, bottom, speed, t):
        if (camera is None or not camera.calibrated or self.stamp is None
                or not 0. < t-self.stamp <= .5 or not 0. <= self.speed < math.inf
                or not 0. <= speed < math.inf or not 0. < bottom <= 1.):
            return False
        left, _, right, foot = box
        limit = camera.height*bottom
        if not (1. < left < right < camera.width-2 and foot+1. < limit):
            return False
        cols = [left-1., right+1.]
        forward, lateral = camera.image_to_ground(cols, [foot+1.]*2)
        # Use the faster of the two samples during braking. A late speed
        # drop must not erase the travel since the last detector exposure.
        remaining = np.asarray(forward)-max(speed, self.speed)*(t-self.stamp)
        if not np.all(np.isfinite(remaining) & (remaining > 0.)):
            return False
        u, v = camera.ground_to_image(remaining, lateral)
        return bool(np.all((u > 0.) & (u < camera.width-1) & (v > 0.) & (v < limit)))

    def update(self, obstacles, camera, bottom, speed, t, *, covers=(), clear=True,
               reaction=math.nan, decel=math.nan, motion=None, speed_key=None, image=None, pavement=None):
        # Slowing shrinks the stopping distance and stops image growth. Neither
        # event is a clearance measurement, even if the contact was mid-zone.
        fresh = math.isfinite(t) and (self.stamp is None or t > self.stamp)
        if fresh:
            view = (passage_view(image, pavement, obstacles, camera, bottom)
                    if clear and self.passage.remaining_m else None)
            self.passage.advance(camera, motion if clear else None, t-self.stamp if self.stamp is not None else 0.,
                                 self.speed, speed, speed_key, view)
        else:
            self.passage.interrupt()
        self._record_braking(obstacles, camera, bottom, speed, reaction, decel, covers,
                             current=clear and fresh and self.stamp is not None and t-self.stamp <= .35)
        if self.passage.remaining_m:
            self.contact_limit_mps = min(self.passage.limit_mps, self.contact_limit_mps
                                         if self.contact_limit_mps is not None else math.inf)
        observed = {}
        for ob in obstacles:
            if (ob.cls not in HAZARD_CLASSES or ob.track_id is None or ob.detection_source != 'detector'
                    or ob.observation_age_s != 0. or ob.wiper_contact_occluded or ob.wiper_overlap != 0.):
                continue
            observed.setdefault(ob.track_id, []).append(ob)
        current = {}
        for key, box in self.contacts.items():
            hits = observed.get(key, ())
            if (not fresh or not clear or len(hits) != 1) and (
                    not clear or not self._can_see(box, camera, bottom, speed, t)):
                self.hidden.add(key)
        for key, hits in observed.items():
            for ob in hits:
                if (clear and fresh and len(hits) == 1 and (id(ob) in covers or confirmed_low_profile(ob))):
                    self.hidden.discard(key)
                    self.braking.discard(key)
                elif key in self.braking or (ob.in_corridor and ob.zone in ('near', 'truncated')):
                    current[key] = HazardAssessor.footprint(ob)
        if fresh:
            self.contacts, self.stamp, self.speed = current, t, speed
        return bool(self.hidden or self.braking)


@dataclass(frozen=True)
class _MovingOutline:
    image: np.ndarray
    box: tuple
    speed: float
    stopped_warp: np.ndarray | None = None
    multiple_views: bool = False
    stopped_box: tuple | None = None


@dataclass(frozen=True)
class _RoadView:
    image: np.ndarray
    paved: np.ndarray
    occupied: tuple
    warp: np.ndarray
    geometry: tuple
    step: float

    def contact_before(self, outline):
        """Find one unassigned component in the preceding exposure."""
        x, y, r, b = outline.box
        choices = [box for box in _contrast_boxes(self.image)
                   if box[0] < r and box[2] > x and 0 < b-box[3] <= 2*(b-y)]
        if len(choices) != 1:
            return None
        box, = choices
        prior = replace(outline, box=box)
        if growth_observation(self.image, self.paved, prior, self.occupied) is None:
            return None
        return prior


def _approach_pair(views, image, pavement, outline, scene):
    """Collect unassigned proposals for later registration, without assigning a vote."""
    if len(views) != 2 or growth_observation(image, pavement, outline, scene) is None:
        return ()
    first, second = views
    middle = second.contact_before(outline)
    if middle is None:
        return ()
    start = first.contact_before(middle)
    if start is None:
        # One complete view can only anchor a later two-baseline fit.
        # It cannot qualify a range or supply the missing detector vote.
        x, y, r, b = middle.box
        left, top, right, bottom = outline.box
        if (r-x < right-left and b-y < bottom-top and bottom-b >= 4
                and same_road_component(image, second.image, outline.box, middle.box)):
            return (middle,)
        return ()
    a, b, c = start.box, middle.box, outline.box
    widths = [box[2]-box[0] for box in (a, b, c)]
    heights = [box[3]-box[1] for box in (a, b, c)]
    if (widths != sorted(widths) or heights != sorted(heights)
            or widths[-1] <= widths[0] or heights[-1] <= heights[0]
            or min(b[3]-a[3], c[3]-b[3]) < 3 or c[3]-a[3] < 7):
        return ()
    return start, middle


def _verified_pair(views, pair, image, pavement, outline, scene, transform):
    """Only two independent road matches can qualify a newly published contact."""
    if not pair or len(pair) != 2:
        return False
    first, second = views
    start, middle = pair
    a, b, c = start.box, middle.box, outline.box
    if min(box[3]-box[1] for box in (a, b, c)) < 8:
        # Short outlines require the same two measurable advances as
        # continuously published components. No size vote is copied.
        valid = (advancing_outline(second.image, first.image, b, a, second.warp)
                 and advancing_outline(image, second.image, c, b, transform))
    else:
        valid = (compact_ground_match(second.image, first.image, second.paved, middle, second.occupied,
                                      second.warp, anchor_box=a, require_advance=True)
                 and compact_ground_match(image, second.image, pavement, outline, scene, transform,
                                          anchor_box=b, require_advance=True))
    return valid


class SurfaceEvidence:
    """Use consecutive moving exposures. At rest only recheck the fixed reference."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_t = None
        self.baseline = ()
        self.stationary = {}
        self.compact = {}
        self.reacquiring = {}
        self.growing = {}
        self.unresolved = {}
        self.views = self.road_history = ()
        self.profiles = RoadProfiles()
        self.contact_history = ContactHistory()

    @staticmethod
    def _stopped_contact(image, pavement, ob, obstacles, anchor):
        """Require a full new observation registered to the original moving view.

        No speed integration across a gap. The identity matrix gives zero
        predicted travel, so only independently measured local flow can
        account for the residual brake pitch. Reject a displaced footprint.
        """
        if (ob.classification_source != 'contrast' or not anchor.multiple_views
                or growth_observation(image, pavement, ob, obstacles) is None
                or max(abs(i-j) for i, j in zip(ob.box, anchor.box)) > 2):
            return False
        return compact_ground_match(image, anchor.image, pavement, ob, obstacles, np.eye(3),
                                    anchor_box=anchor.box, multiple_views=True, require_flow=True)

    def update(self, image, pavement, obstacles, camera, t, motion, speed, *, clear, low_height_m):
        prior_compact, self.compact = self.compact, {}
        pending, self.reacquiring = self.reacquiring, {}
        growth, self.growing = self.growing, {}
        unresolved, self.unresolved = self.unresolved, {}
        views, self.views = self.views, ()
        road_history, self.road_history = self.road_history, ()
        for ob in obstacles:
            ob.compact_ground_match = False
            ob.compact_multiview = False
            ob.road_profile_m = ob.road_profile_key = None
        if not clear or not camera.calibrated or not math.isfinite(t):
            self.reset()
            return {}, {}
        previous, previous_t, baseline, anchors = self.previous, self.previous_t, self.baseline, self.stationary
        # Exposures are immutable within the pipeline. Copy for callers that
        # recycle camera buffers as soon as the analysis result is delivered.
        self.previous, self.previous_t = image.copy(), t
        self.baseline, self.stationary = (), {}
        if any(ob.cls == 'object' for ob in obstacles):
            outlines = (tuple(_contrast_boxes(image, extend_near=True)) if any(
                ob.cls == 'object' and ob.classification_source == 'detector' for ob in obstacles) else ())
            self.contact_history.observe(self.previous, pavement, obstacles, camera, t, motion, speed, outlines)
        else:
            self.contact_history = ContactHistory()
        if (previous is not None and .35 < t-previous_t <= .40 and 0. <= speed <= .03
                and not motion.valid):
            # The motion estimator expired. Keep the brake applied, discard
            # all ranging votes and require another *timely* stopped view.
            # A missing detector exposure or stale rolling reference is final.
            for ob in obstacles:
                anchor = prior_compact.get(ob.track_id)
                if (anchor is not None and anchor.image is previous and anchor.stopped_warp is None
                        and .03 < anchor.speed <= 3. and sum(o.track_id == ob.track_id for o in obstacles) == 1
                        and self._stopped_contact(image, pavement, ob, obstacles, anchor)):
                    self.reacquiring[ob.track_id] = replace(anchor, stopped_box=tuple(ob.box))
            return {}, {}
        if previous is None or not 0. < t-previous_t <= .35:
            return {}, {}
        dt = t-previous_t
        patches, covers = {}, {}
        rolling = (motion.valid and .05 <= dt <= .35 and abs(motion.observation_dt_s-dt) <= .01
                   and abs(motion.yaw_rate_deg_s) < 6. and 0. < speed <= 3.)
        transform = (ego_ground_homography(camera, 1., speed*dt, math.radians(motion.yaw_rate_deg_s)*dt)
                     if rolling else None)
        if rolling and speed > .4 and transform is not None and pavement is not None:
            view = _RoadView(self.previous, pavement >= .95, tuple(obstacles), transform,
                             camera_geometry(camera), speed*dt)
            self.views = (*views[-1:], view)
            self.road_history = (*road_history[-4:], view)
            for ob in obstacles:
                self.contact_history.unassigned_views(camera, ob, road_history, speed*dt)
        # Only motion can establish the correspondence. At rest a fresh
        # match of this same track can maintain it but cannot create it.
        for ob in obstacles:
            if (ob.cls != 'object' or ob.track_id is None
                    or not 0. <= speed <= 3. or sum(o.track_id == ob.track_id for o in obstacles) != 1):
                continue
            if ob.track_id in self.contact_history.recheck:
                # Identity only. Do not switch to another estimator on an
                # exposure whose full registration region was occupied.
                continue
            if ob.road_profile_m is not None:
                self.compact[ob.track_id] = _MovingOutline(self.previous, ob.compact_box or tuple(ob.box), speed,
                                                           multiple_views=True)
                continue
            anchor = prior_compact.get(ob.track_id)
            if dt < .05:
                # Too close in time for an independent height vote. Do not
                # discard a fixed stationary reference solely because the
                # camera delivered an extra exposure. Recheck the original
                # moving view with road flow and both colours. No vote,
                # motion estimate, range or new reference on this frame.
                if (anchor is not None and anchor.stopped_warp is not None and anchor.stopped_box is not None
                        and speed <= .03 and anchor.multiple_views and ob.classification_source == 'contrast'
                        and same_road_component(image, previous, ob.box, anchor.stopped_box)
                        and compact_ground_match(image, anchor.image, pavement, ob, obstacles,
                                                 anchor.stopped_warp, anchor_box=anchor.box,
                                                 multiple_views=True, require_flow=True)):
                    self.compact[ob.track_id] = replace(anchor, stopped_box=tuple(ob.box))
                continue
            if ob.track_id in pending:
                # Check both the original moving view and the preceding
                # stopped view. The intervening exposure supplied no vote.
                attempt = pending[ob.track_id]
                if (speed <= .03 and motion.valid and abs(motion.observation_dt_s-dt) <= .01
                        and abs(motion.yaw_rate_deg_s) < 6.
                        and self._stopped_contact(image, pavement, ob, obstacles, attempt)
                        and same_road_component(image, previous, ob.box, attempt.stopped_box)):
                    self.compact[ob.track_id] = replace(attempt, stopped_warp=np.eye(3), stopped_box=tuple(ob.box))
                    ob.compact_multiview = ob.compact_ground_match = True
                continue
            multiple = anchor is not None and anchor.multiple_views
            if anchor is None and ob.track_id in unresolved:
                # Two independent advances, but the vertical extent was
                # quantised. Only the very next exposure may complete it.
                # Never use this history to range an unresolved silhouette,
                # bridge a detector handoff or seed a stationary search.
                reference = unresolved[ob.track_id]
                if (reference.image is previous and transform is not None
                        and ob.classification_source == 'contrast' and ob.score == 0.
                        and ob.box[3]-ob.box[1] >= 6
                        and ob.box[2]-ob.box[0] >= reference.box[2]-reference.box[0]
                        and growth_observation(image, pavement, ob, obstacles) is not None
                        and compact_ground_match(image, previous, pavement, ob, obstacles, transform,
                                                 anchor_box=reference.box, multiple_views=True, require_flow=True)):
                    self.compact[ob.track_id] = _MovingOutline(self.previous, tuple(ob.box), speed,
                                                               multiple_views=True)
                    ob.compact_multiview = ob.compact_ground_match = True
                    continue
            if rolling and speed > .8 and not multiple:
                box = growth_observation(image, pavement, ob, obstacles)
                if box is not None:
                    chain = growth.get(ob.track_id, ())
                    if chain and not advancing_outline(image, previous, box, chain[-1], transform):
                        chain = ()
                    self.growing[ob.track_id] = (*chain[-1:], box)
                    expanded = len(chain) == 2 and box[2]-box[0] > chain[0][2]-chain[0][0]
                    if (expanded and anchor is None and box[2]-box[0] >= 14
                            and box[3]-box[1] == chain[0][3]-chain[0][1] == 5):
                        self.unresolved[ob.track_id] = _MovingOutline(self.previous, box, speed)
                        continue
                    pair = (anchor is None and not chain and self.views
                            and _approach_pair(views, image, pavement, ob, obstacles))
                    if pair:
                        self.contact_history.add_approach(camera, ob, views, pair, speed*dt)
                    resolved = box[3]-box[1] >= 6 and box[2]-box[0] >= 14
                    verified = resolved and _verified_pair(views, pair, image, pavement, ob, obstacles, transform)
                    if (expanded and box[3]-box[1] > chain[0][3]-chain[0][1]) or verified:
                        # A short face needs two independently registered
                        # advances before it can supply a ground contact.
                        self.compact[ob.track_id] = _MovingOutline(self.previous, box, speed, multiple_views=True)
                        ob.compact_multiview = True
                        ob.compact_ground_match = box[3]-box[1] >= 6 and box[2]-box[0] >= 14
                        continue
            if anchor is None and speed <= .8 and ob.classification_source == 'contrast':
                continue
            # Use the same complete measured width for registration, ranging,
            # clustering, pavement masking and braking. A second segmentation
            # can widen a known face, never shrink it or qualify a new track.
            widened = False
            if multiple and ob.classification_source == 'contrast':
                measured = full_colour_width(image, ob)
                widened = tuple(measured) != tuple(ob.box)
                if widened:
                    ob.box = measured
            outline, scene = ob, obstacles
            aligned = True
            if ob.classification_source != 'contrast':
                if (ob.classification_source != 'detector' or not .1 <= ob.score <= 1.
                        or ob.compact_box is None):
                    continue
                aligned = same_outline(ob.compact_box, ob.box)
                if not aligned and (anchor is None or not consistent_outline(ob.compact_box, ob.box)):
                    continue
                outline = replace(ob, box=ob.compact_box, classification_source='contrast', score=0.)
                scene = [outline if other is ob else other for other in obstacles]
                if anchor is None:
                    pair = self.views and _approach_pair(views, image, pavement, outline, scene)
                    if (pair and ob.score >= .2 and outline.box[3]-outline.box[1] >= 6
                            and outline.box[2]-outline.box[0] >= 14 and _verified_pair(
                                views, pair, image, pavement, outline, scene, transform)):
                        self.compact[ob.track_id] = _MovingOutline(self.previous, tuple(outline.box), speed,
                                                                   multiple_views=True)
                        ob.compact_multiview = ob.compact_ground_match = True
                    continue
            # Do not lose the last usable road registration when a short
            # footprint straddles the transition to standstill. A reference
            # on its own cannot qualify a contact or vote for clearance.
            height = outline.box[3]-outline.box[1]
            short = height < 8 and (not multiple or height < 6 or outline.box[2]-outline.box[0] < 14)
            detector_box = ob.box if ob is not outline else None
            retained = False
            if speed <= .03:
                if anchor.stopped_warp is None:
                    # Travel between the last rolling and first stopped
                    # exposure is not zero. Integrate the two speed samples
                    # once. The two asphalt strips must verify the result.
                    if not (motion.valid and abs(motion.observation_dt_s-dt) <= .01
                            and abs(motion.yaw_rate_deg_s) < 6.):
                        continue
                    warp = ego_ground_homography(camera, 1., .5*(speed+anchor.speed)*dt,
                                                 math.radians(motion.yaw_rate_deg_s)*dt)
                    anchor = replace(anchor, stopped_warp=warp)
                matched = compact_ground_match(image, anchor.image, pavement, outline, scene,
                                               anchor.stopped_warp, anchor_box=anchor.box,
                                               reference_only=short, multiple_views=multiple, detector_box=detector_box,
                                               require_flow=not aligned or widened)
                if not matched and not short and ob.classification_source == 'contrast':
                    retained = compact_ground_match(image, anchor.image, pavement, outline, scene,
                                                    anchor.stopped_warp, anchor_box=anchor.box,
                                                    reference_only=True, multiple_views=multiple)
                anchor = replace(anchor, stopped_box=tuple(outline.box) if matched else None)
            elif rolling:
                # On resuming, verify the first moving exposure against
                # the last visible footprint. Do not reuse a stationary
                # warp as a model for travel after a stop.
                matched = False
                need_flow = (widened or not aligned or (anchor is not None and
                             (anchor.stopped_warp is not None or speed > anchor.speed)))
                prior_box = None
                if anchor is not None:
                    if anchor.stopped_warp is not None:
                        prior_box = anchor.stopped_box
                    elif anchor.image is previous:
                        prior_box = anchor.box
                if prior_box is not None:
                    # Consecutive frames may share a feedback sample while
                    # braking. Check the measured previous outline, even on
                    # handoff. A partial fringe can only retain the reference.
                    matched = compact_ground_match(image, previous, pavement, outline, scene, transform,
                                                   anchor_box=prior_box, reference_only=short, multiple_views=multiple,
                                                   detector_box=detector_box,
                                                   require_flow=need_flow)
                    if not matched and not short and ob.classification_source == 'contrast':
                        retained = compact_ground_match(image, previous, pavement, outline, scene, transform,
                                                        anchor_box=prior_box, reference_only=True,
                                                        multiple_views=multiple, require_flow=need_flow)
                # A failed independent flow check must not fall through to
                # the unanchored, integer-registration bootstrap path.
                if not matched and not multiple and not need_flow:
                    matched = compact_ground_match(image, previous, pavement, outline, scene, transform,
                                                   reference_only=short)
                anchor = _MovingOutline(self.previous, tuple(outline.box), speed, multiple_views=multiple)
            else:
                continue
            if matched or retained:
                usable = aligned and (ob.classification_source == 'contrast' or ob.score >= .2)
                ob.compact_ground_match = bool(matched and not short and usable)
                ob.compact_multiview = bool(multiple and matched and usable)
                self.compact[ob.track_id] = anchor
        if rolling and speed > .4:
            warp = transform
            if warp is None:
                return {}, {}
            history = [(stamp, frame, warp @ prior) for stamp, frame, prior in baseline if 0. < t-stamp <= .8]
            self.baseline = ((previous_t, previous, warp), *history[:3])
            older = tuple((frame, matrix) for _, frame, matrix in history)
            for ob in obstacles:
                if ob.cls != 'object':
                    continue
                if pavement_cover(image, previous, pavement, ob, obstacles, camera, warp, older=older):
                    covers[id(ob)] = SurfaceMatch(previous, warp, older, self.previous, tuple(ob.box), 'cover')
                elif speed > .8 and pavement_patch(image, previous, pavement, ob, camera, warp,
                                                     older=older, obstacles=obstacles, low_height_m=low_height_m):
                    patches[id(ob)] = SurfaceMatch(previous, warp, older, self.previous, tuple(ob.box), 'patch')
        elif 0. <= speed <= .03:
            for ob in obstacles:
                match = anchors.get(ob.track_id)
                if match is None:
                    continue
                if match.kind == 'cover':
                    if (same_stopped_cover(image, match.anchor, match.box, ob, camera)
                            and pavement_cover(image, match.reference, pavement, ob, obstacles, camera,
                                               match.warp, older=match.older)):
                        covers[id(ob)] = match
                elif (same_stopped_patch(image, match.anchor, match.box, ob)
                        and pavement_patch(image, match.reference, pavement, ob, camera, match.warp,
                                           older=match.older, obstacles=obstacles, low_height_m=low_height_m)):
                    patches[id(ob)] = match
        return patches, covers

    def retain(self, obstacles, matches):
        """Retain only verified matches and their original exposure and box."""
        self.stationary = {ob.track_id: matches[id(ob)] for ob in obstacles
                           if ob.track_id is not None and id(ob) in matches}
