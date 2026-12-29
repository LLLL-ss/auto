"""Keep current pavement evidence and its original moving references together."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .hazards import pavement_cover, same_stopped_cover
from .passing import HAZARD_CLASSES, confirmed_low_profile, object_size, same_outline
from .pavement_patch import compact_ground_match, pavement_patch, same_stopped_patch
from .road_loss import ego_ground_homography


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


class NearFieldGuard:
    """A lost near contact may be below the visible road after braking.

    Project only to detect a loss of visibility. Neither the projection nor
    elapsed time can prove that an obstruction has cleared. Keep this state
    separate from the detector and the short-lived pavement fit history.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.contacts = {}
        self.hidden = set()
        self.braking = set()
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

    def _record_braking(self, obstacles, camera, bottom, speed, reaction, decel, covers):
        """Brake before losing sight of an unresolved, published obstacle.

        Measure both ends on the same road plane. This is the available
        travel before the camera loses the contact, not its bumper range.
        A tentative detector vote cannot enter this test or clear a stop.
        """
        if (camera is None or not camera.calibrated or not 0. < bottom <= 1.
                or not 0. < speed < math.inf or not 0. < decel < math.inf
                or not 0. <= reaction < math.inf):
            return
        stopping = speed*reaction + speed**2/(2.*decel)
        limit = camera.height*bottom-1.
        for ob in obstacles:
            if (ob.cls not in HAZARD_CLASSES or not ob.in_corridor or ob.zone not in ('mid', 'near', 'truncated')
                    or ob.track_id is None or ob.detection_source != 'detector' or ob.observation_age_s != 0.
                    or confirmed_low_profile(ob) or id(ob) in covers):
                continue
            left, _, right, foot = ob.box
            if foot >= limit:
                self.braking.add(ob.track_id)
                continue
            depth, _ = camera.image_to_ground([left, right]*2, [foot, foot, limit, limit])
            if np.isfinite(depth).all() and min(depth[:2]-depth[2:]) <= stopping:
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
               reaction=math.nan, decel=math.nan):
        # Slowing shrinks the stopping distance and stops image growth. Neither
        # event is a clearance measurement, even if the contact was mid-zone.
        self._record_braking(obstacles, camera, bottom, speed, reaction, decel, covers)
        observed = {}
        for ob in obstacles:
            if (ob.cls not in HAZARD_CLASSES or ob.track_id is None or ob.detection_source != 'detector'
                    or ob.observation_age_s != 0. or ob.wiper_contact_occluded or ob.wiper_overlap != 0.):
                continue
            observed.setdefault(ob.track_id, []).append(ob)
        fresh = math.isfinite(t) and (self.stamp is None or t > self.stamp)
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
                    current[key] = tuple(ob.box)
        if fresh:
            self.contacts, self.stamp, self.speed = current, t, speed
        return bool(self.hidden or self.braking)


@dataclass(frozen=True)
class _MovingOutline:
    image: np.ndarray
    box: tuple
    speed: float
    stopped_warp: np.ndarray | None = None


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

    def update(self, image, pavement, obstacles, camera, t, motion, speed, *, clear, low_height_m):
        prior_compact, self.compact = self.compact, {}
        for ob in obstacles:
            ob.compact_ground_match = False
        if not clear or not camera.calibrated or not math.isfinite(t):
            self.reset()
            return {}, {}
        previous, previous_t, baseline, anchors = self.previous, self.previous_t, self.baseline, self.stationary
        # Exposures are immutable within the pipeline. Copy for callers that
        # recycle camera buffers as soon as the analysis result is delivered.
        self.previous, self.previous_t = image.copy(), t
        self.baseline, self.stationary = (), {}
        if previous is None or not 0. < t-previous_t <= .35:
            return {}, {}
        dt = t-previous_t
        patches, covers = {}, {}
        # Only motion can establish the correspondence. At rest a fresh
        # match of this same track can maintain it but cannot create it.
        for ob in obstacles:
            if (ob.cls != 'object' or ob.track_id is None or not .05 <= dt <= .35
                    or not 0. <= speed <= 3. or sum(o.track_id == ob.track_id for o in obstacles) != 1):
                continue
            anchor = prior_compact.get(ob.track_id)
            if anchor is None and speed <= .8:
                continue
            outline, scene = ob, obstacles
            if ob.classification_source != 'contrast':
                if (anchor is None or ob.classification_source != 'detector' or not .2 <= ob.score <= 1.
                        or ob.compact_box is None or not same_outline(ob.compact_box, ob.box)):
                    continue
                outline = replace(ob, box=ob.compact_box, classification_source='contrast', score=0.)
                scene = [outline if other is ob else other for other in obstacles]
            # Do not lose the last usable road registration when a short
            # footprint straddles the transition to standstill. A reference
            # on its own cannot qualify a contact or vote for clearance.
            short = outline.box[3]-outline.box[1] < 8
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
                                               reference_only=short)
                if not matched and not short and ob.classification_source == 'contrast':
                    retained = compact_ground_match(image, anchor.image, pavement, outline, scene,
                                                    anchor.stopped_warp, anchor_box=anchor.box,
                                                    reference_only=True)
            elif motion.valid and abs(motion.observation_dt_s-dt) <= .01 and abs(motion.yaw_rate_deg_s) < 6.:
                transform = ego_ground_homography(camera, 1., speed*dt, math.radians(motion.yaw_rate_deg_s)*dt)
                matched = compact_ground_match(image, previous, pavement, outline, scene, transform,
                                               reference_only=short)
                if (not matched and anchor is not None and anchor.image is previous
                        and anchor.stopped_warp is None and speed < anchor.speed
                        and ob.classification_source == 'contrast'):
                    # Brake pitch also shifts the asphalt. Check both strips,
                    # the projected old outline and the stricter texture score
                    # before transferring this last moving observation.
                    retained = compact_ground_match(image, previous, pavement, outline, scene, transform,
                                                    anchor_box=anchor.box, reference_only=True)
                anchor = _MovingOutline(self.previous, tuple(outline.box), speed)
            else:
                continue
            if matched or retained:
                ob.compact_ground_match = bool(matched and not short)
                self.compact[ob.track_id] = anchor
        if (motion.valid and dt >= .05 and abs(motion.observation_dt_s-dt) <= .01
                and .4 < speed <= 3. and abs(motion.yaw_rate_deg_s) < 6.):
            warp = ego_ground_homography(camera, 1., speed*dt, math.radians(motion.yaw_rate_deg_s)*dt)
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
