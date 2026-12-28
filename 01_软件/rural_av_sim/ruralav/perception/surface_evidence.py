"""Keep current pavement evidence and its original moving references together."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .hazards import pavement_cover, same_stopped_cover
from .passing import object_size
from .pavement_patch import pavement_patch, same_stopped_patch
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


class SurfaceEvidence:
    """Use consecutive moving exposures. At rest only recheck the fixed reference."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_t = None
        self.baseline = ()
        self.stationary = {}

    def update(self, image, pavement, obstacles, camera, t, motion, speed, *, clear, low_height_m):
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
