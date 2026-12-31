"""单帧处理流水线：分割 → 路面边界 → 中线拟合与平滑 → 转向参考 → 障碍物 → 行为建议。"""
from __future__ import annotations

import logging
import copy
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from dataclasses import replace

import numpy as np

from .config import apply_camera_profile, configure_opencv, npu_runtime, resolve_device
from .geometry.calibration import build_camera, load_calibration, vehicle_params
from .geometry.horizon import load_or_estimate
from .perception.centerline import CenterlineTracker
from .perception.obstacles import ObstacleDetector, apply_vehicle_observations, approaching_in_path, assign_zones
from .perception.person_review import PersonSemanticReview, human_candidate
from .perception.ranging import ObstacleRanger
from .perception.metric_depth import build_metric_depth
from .perception.road_extract import RoadExtractor
from .perception.segmentation import build_segmenter, build_refiner, build_turn_specialist
from .perception.quality import (ClippedReview, clipped_near_rows, clipped_pavement, needs_refinement,
                                 prefer_refinement, refinement_can_win)
from .perception.motion import VisualMotionTracker, use_motion_direction
from .perception.surface import PavedSurfaceRecovery
from .perception.shadow import ShadowPavementReview
from .perception.road_loss import LostPavementReview, ego_ground_homography
from .perception.display_centerline import DisplayCenterline
from .perception.display_mask import DisplayMaskStabilizer
from .frontend_process import FrontEndError, FrontEndProcess, front_detect, front_motion, front_segment
from .perception.road_motion import ground_motion, TurnPathTracker, PathContinuityFilter
from .perception.turn_geometry import TurnGeometryGuard,prefer_turn_specialist,reversal_amplitude
from .perception.visible_verge import VisibleVergeTracker
from .perception.side_opening import SideOpening
from .perception.preview_verge import preview_road
from .perception.wiper import WiperOcclusion
from .perception.traffic_light import TrafficLightRecognizer, split_lights
from .perception.passing import confirmed_low_profile
from .perception.passing import BypassFinder, HazardAssessor, HAZARD_CLASSES
from .perception.surface_evidence import (NearFieldGuard, SurfaceEvidence, rolling_patch_support,
                                          valid_cover_range, visible_braking_speed)
from .perception.occlusion_support import OcclusionSupport, mask_boxes, mark_obstacles, resized_mask
from .planning.advisory import AdvisoryFSM
from .planning.camera_decision import camera_decision
from .planning.steering import SteeringEstimator
from .planning.prediction import MotionPredictor
from .planning.road_preview import RoadPreviewEstimator
from .planning.steering_wheel import SteeringWheelEstimator
from .planning.corridor_steering import CorridorSteeringEstimator
from .planning.turn_wording import TurnWording
from .planning.corridor_display import CorridorDisplayFilter
from .planning.driving_tip import DrivingTip
from .perception.reference_offset import reference_fraction_from_left
from .planning.paired_support import paired_over_connector
from .planning.verge_confidence import with_primary_check
from .planning.road_guidance import (VisibleRoadGuidance, PavementSupportedMotionGuidance,
                                     CrawlSpeedGate, visible_guidance_pair)
from .planning.guidance_selection import (RoadGuidanceSelector, RoadMotionGuidanceSelector,
                                          GuidanceRangeFilter, extend_painted_guidance)
from .planning.anchored_guidance import VehicleAnchoredGuidance
from .planning.roaming import VisualRoaming
from .selfcalib.store import load_selfcal
from .speed import SpeedSource
from .types import FrameResult,RoadGeometry
from .types import VisualMotion, VehicleTurn

log = logging.getLogger(__name__)
# Current-frame CPU flow can run while the GPU processes this same frame.
# One shared pool bounds thread creation when multiple videos are opened.
_MOTION_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="visual-motion")


# One function, whether the measurement runs on this process's motion thread or in the front-end process.
_timed_motion = front_motion


def _bind_depth_device(index):
    npu_runtime().set_device(index)


def _read_depth(model, image, fx):
    # Return only host memory. Device work and readback stay on the same thread.
    return model.submit(image, fx).cpu().numpy()


def _frame_ground_transform(transform, observation_dt_s, previous_t, timestamp):
    """Transport a one-frame road only with motion from that same interval."""
    if (transform is None or previous_t is None
            or not math.isfinite(observation_dt_s)
            or not 0. < timestamp-previous_t <= .35
            or abs(observation_dt_s-(timestamp-previous_t)) > .01):
        return None
    return transform


def _placeable(obstacles):
    """The objects whose box has four finite corners.

    A box with a not-a-number or infinite corner cannot be placed in the image, ranged or drawn, and a single
    one used to end the processing of the frame with an exception. The detector removes such detections
    before tracking (classification.distinct_detections); this is the same check for whatever comes after
    it: the tracker's filter, optical-flow following, the second detector, the front-end process.
    """
    kept = [ob for ob in obstacles if len(ob.box) == 4 and all(math.isfinite(float(value)) for value in ob.box)]
    return obstacles if len(kept) == len(obstacles) else kept


_SIDE_VEHICLE_CLASSES = frozenset(("car", "truck", "bus", "motorcycle", "bicycle"))


def _guidance_scale(road, projection, selfcal_height):
    """Return the road-ground to metre scale used by visible-road guidance."""
    if projection is None:
        return math.nan
    if getattr(road, "unit", "h") == "m":
        return 1.0
    try:
        value = float(selfcal_height) / float(projection.height_m)
    except (TypeError, ValueError, ZeroDivisionError):
        return math.nan
    return value if math.isfinite(value) and value > 0. else math.nan


def _road_reference(road):
    """Choose a monotonic centre path in the same ground coordinates as ``road``."""
    for name in ("ref_ground", "center_ground"):
        value = getattr(road, name, None)
        if value is None:
            continue
        points = np.asarray(value, dtype=float)
        if (points.ndim == 2 and points.shape[1:] == (2,) and len(points) >= 3
                and np.isfinite(points).all() and np.all(np.diff(points[:, 0]) > 1e-6)):
            return points
    return None


def _obstacle_contact_ground(obstacle, projection):
    """Project the visible contact span of a detection into camera-ground coordinates."""
    if projection is None:
        return None
    try:
        x1, _y1, x2, y2 = (float(value) for value in obstacle.box)
        if not (x2 > x1 and y2 > 0.):
            return None
        xs, ys = projection.image_to_ground(
            np.asarray([x1, (x1 + x2) * .5, x2], dtype=float),
            np.asarray([y2, y2, y2], dtype=float))
    except (AttributeError, TypeError, ValueError, IndexError):
        return None
    values = np.column_stack((xs, ys))
    values = values[np.isfinite(values).all(axis=1)]
    return values if len(values) == 3 and np.all(values[:, 0] > 0.) else None


def _road_pixel_span(road, row):
    """Interpolate the measured road span at an image row, when available."""
    rows = getattr(road, "rows_v", None)
    left = getattr(road, "left_u", None)
    right = getattr(road, "right_u", None)
    if rows is None or left is None or right is None:
        return None
    rows, left, right = (np.asarray(value, dtype=float) for value in (rows, left, right))
    valid = (np.isfinite(rows) & np.isfinite(left) & np.isfinite(right)
             & (right > left))
    if np.count_nonzero(valid) < 2:
        return None
    rows, left, right = rows[valid], left[valid], right[valid]
    if not rows.min() <= row <= rows.max():
        return None
    order = np.argsort(rows)
    rows, left, right = rows[order], left[order], right[order]
    return float(np.interp(row, rows, left)), float(np.interp(row, rows, right))


def _side_vehicle_outside_guidance(obstacle, road, projection, vehicle=None, selfcal_height=math.nan):
    """Whether a fresh passing vehicle is wholly outside the current guidance path.

    This is deliberately a conservative pre-classification. It runs before the
    full guidance polygon exists, so only a detector-backed vehicle whose
    ground-contact span is clearly outside the fitted centre path is ignored.
    Any stale, central, or ambiguous object remains a hard road occlusion.
    """
    if (getattr(obstacle, "cls", "") not in _SIDE_VEHICLE_CLASSES
            or getattr(obstacle, "detection_source", "detector") != "detector"
            or float(getattr(obstacle, "observation_age_s", 0.)) != 0.
            or getattr(obstacle, "wiper_contact_occluded", False)):
        return False
    try:
        x1, y1, x2, bottom = map(float, obstacle.box)
    except (TypeError, ValueError):
        return False
    if not (all(map(math.isfinite, (x1, y1, x2, bottom))) and x1 < x2 and y1 < bottom and bottom > 0.):
        return False
    # A queue can hide our pavement and leave the parallel lane as the
    # only road fit. Never discard an occluder across the optical axis.
    if x1 <= getattr(projection, "cx", math.nan) <= x2:
        return False
    span = _road_pixel_span(road, bottom)
    if span is not None:
        left, right = span
        margin = max(3., .015*(right-left))
        if x1-margin <= left <= x2+margin or x1-margin <= right <= x2+margin:
            return False
    # A contact inside the fitted bend takes precedence over a straight-line
    # image gate and over conflicting verge pixels. Test the whole footprint.
    path_camera = getattr(road, "path_camera", None) or projection
    reference = _road_reference(road)
    contact = _obstacle_contact_ground(obstacle, path_camera)
    if reference is not None and contact is not None:
        scale = _guidance_scale(road, path_camera, selfcal_height)
        if not math.isfinite(scale):
            return False
        x, y = contact.T
        if x.min() >= reference[0, 0]-.5/scale and x.max() <= reference[-1, 0]+.5/scale:
            delta = y - np.interp(x, *reference.T)
            half = (.5*float((vehicle or {}).get("width_m", 1.8)) + .55) / scale
            return bool(delta.min() > half or delta.max() < -half)
    if span is None or right-left < max(12., .03*float(getattr(projection, "width", 0.) or 0.)):
        return False
    return x2 < left-margin or x1 > right+margin


def _guidance_obstacles(road, obstacles, projection, vehicle=None, selfcal_height=math.nan, scraps=None):
    """Return objects that may remove pavement support for a visible corridor."""
    scraps = scraps or set()
    return [ob for ob in obstacles
            if id(ob) not in scraps
            and not _side_vehicle_outside_guidance(ob, road, projection, vehicle, selfcal_height)]


def _anchor_obstacles(obstacles, guidance, corridor, markings, marked, image, lane_pixels, scraps, contacts=None):
    """Union current motion, measured lane and planned path before display clipping."""
    from .perception.obstacles import _box_in_corridor, _box_in_parametric_corridor
    boxes = []
    paint = markings.band if markings is not None else None
    planned = guidance.polygon_px if guidance.valid else None
    for ob in obstacles:
        a, _, b, bottom = ob.box
        separated = marked is not None and marked.valid and id(ob) in markings.separated
        if separated:
            # A proven empty corner applies only to the measured stripe.
            # An independent path toward the flank still sees its contact span.
            left, right = (contacts[id(ob)] if contacts is not None and id(ob) in contacts
                           else markings.contact_span(ob, image, lane_pixels))
            trimmed = left > a or right < b
            if (ob.in_corridor or trimmed) and corridor is not None and len(corridor) >= 4:
                ob.in_corridor = _box_in_parametric_corridor(corridor, left, right, bottom, trimmed=trimmed)
            if planned is not None and planned is not paint and len(planned) >= 4:
                ob.in_corridor |= _box_in_parametric_corridor(planned, left, right, bottom, trimmed=trimmed)
            if not ob.in_corridor:
                continue
        for polygon in (paint, planned):
            if polygon is not None and len(polygon) >= 4:
                ob.in_corridor |= _box_in_corridor(polygon, a, b, bottom, ob.zone == "truncated")
        if id(ob) in scraps:
            continue
        # A new pedestrian, cut-in or lead must also clip a carried path when
        # neither prediction nor a new polygon is available. _blocked checks
        # the actual anchored band, including its blend at the vehicle nose.
        boxes.append(ob.box)
    return boxes


def _guidance_road_and_occlusion(road, evidence, occlusion, obstacles, width, height,
                                 projection=None, vehicle=None, selfcal_height=math.nan,
                                 scraps=None, *, blocking=None):
    """Known object holes remain forbidden even where a blade overlaps them.

    A fresh vehicle wholly outside the current fitted path is a passing flank.
    It remains visible to obstacle and display logic, but cannot turn the
    pavement support of the ego path into a one-frame hole.
    """
    support = np.asarray(road.support_mask)
    support = (evidence >= .5).astype(np.uint8) if support.ndim != 2 or not support.size else support.copy()
    allowed = None if occlusion is None else occlusion.copy()
    h, w = support.shape
    if blocking is None:
        blocking = _guidance_obstacles(road, obstacles, projection, vehicle, selfcal_height, scraps)
    for obstacle in blocking:
        if not all(math.isfinite(value) for value in obstacle.box):
            continue
        x1, y1, x2, y2 = obstacle.box
        a, c = np.clip([int(x1*w/width)-3, int(x2*w/width)+4], 0, w)
        b, d = np.clip([int(y1*h/height)-3, int(y2*h/height)+4], 0, h)
        support[b:d, a:c] = 0
        if allowed is not None:
            # Cover the same conservative working-resolution object margin.
            mh, mw = allowed.shape
            aa, cc = np.clip([int(a*mw/w), int(math.ceil(c*mw/w))], 0, mw)
            bb, dd = np.clip([int(b*mh/h), int(math.ceil(d*mh/h))], 0, mh)
            allowed[bb:dd, aa:cc] = 0
    return replace(road, support_mask=support), allowed


def _paint_observation(pavement, original, obstacles, candidates, width, height):
    """Only let the paint fit observe current road pixels under an isolated low candidate."""
    if not candidates:
        return pavement
    h, w = pavement.shape
    if original.shape != pavement.shape:
        candidates.clear()
        return pavement
    result = pavement.copy()
    for ob in obstacles:
        if id(ob) not in candidates:
            continue
        x, y, r, b = ob.box
        a, c = int(x*w/width)-3, int(r*w/width)+4
        top, end = int(y*h/height)-3, int(b*h/height)+4
        if (a < 0 or top < 0 or c > w or end > h or not np.all(original[top:end, a:c] >= .95)
                or any(other is not ob and int(other.box[0]*w/width)-3 < c and int(other.box[2]*w/width)+4 > a
                       and int(other.box[1]*h/height)-3 < end and int(other.box[3]*h/height)+4 > top
                       for other in obstacles)):
            candidates.discard(id(ob))
            continue
        result[top:end, a:c] = original[top:end, a:c]
    return result


def _review_near_pavement(pavement, review):
    """Recheck a small enclosed uncertainty on this exposure with the larger road model."""
    h, w = pavement.shape
    y0, y1 = int(.68*h), int(.87*h)
    x0, x1 = int(.36*w), int(.64*w)
    band = pavement[y0:y1, x0:x1]
    y, x = np.nonzero(band < .5)
    if (not len(x) or len(x) > .0005*h*w or np.ptp(x) > .03*w or np.ptp(y) > .04*h
            or x.min() < 3 or y.min() < 3 or x.max()+3 >= band.shape[1] or y.max()+3 >= band.shape[0]
            or not np.all(band >= .3)):
        return pavement
    # Never interpolate across a gap. The independent model must see
    # the whole patch and its surrounding ring as pavement now.
    second = review()
    area = np.s_[y0+y.min()-3:y0+y.max()+4, x0+x.min()-3:x0+x.max()+4]
    if second is None or second.shape != pavement.shape or not np.all(second[area] >= .98):
        return pavement
    result = pavement.copy()
    result[y+y0, x+x0] = second[y+y0, x+x0]
    return result


class Pipeline:
    def __init__(self, cfg: dict, video_path: str | Path, width: int, height: int, progress=None,
                 front_process: bool = False):
        try:
            self._build(cfg, video_path, width, height, progress, front_process)
        except BaseException:
            # The front-end process is started first and loads its own models. When building the rest fails
            # (missing weights, unreadable video, out of memory) nobody holds this object to close it.
            self.close()
            raise

    def _build(self, cfg: dict, video_path: str | Path, width: int, height: int, progress, front_process: bool) -> None:
        self.cfg, self.profile = apply_camera_profile(cfg, video_path)
        self.device = resolve_device(self.cfg)
        self.W, self.H = width, height
        self._remote = None
        if front_process and self.cfg.get("frontend_process", True) and self.device == "cuda":
            # Started first: it loads its models while this process loads the rest.
            self._start_remote()
        self.wiper = WiperOcclusion(self.cfg, width, height)
        self.wiper_support = OcclusionSupport(self.cfg)
        self.segmenter = build_segmenter(self.cfg, self.device, width, height)
        self.refiner = build_refiner(self.cfg, self.device, width, height)
        self.turn_specialist = build_turn_specialist(self.cfg,self.device,width,height)
        self.refine_conf = float(self.cfg["segmentation"].get("refinement", {}).get("trigger_confidence", 0.65))
        ww, wh = self.segmenter.work_size
        self.extractor = RoadExtractor(self.cfg, width, height, ww, wh)
        self.surface_recovery = PavedSurfaceRecovery(self.cfg)
        self.shadow_review = ShadowPavementReview(self.cfg)
        self.loss_review = LostPavementReview(self.cfg)
        self.center_display = DisplayCenterline()
        self.mask_display = DisplayMaskStabilizer(self.cfg)
        self._refined_frame = None
        self._expect_refinement = False
        self._clipped_review = None
        self._front_jobs: dict = {}
        self._front_next: int | None = None
        self.calib = load_calibration(self.cfg)
        self.vp = load_or_estimate(self.cfg, video_path, self.segmenter, self.extractor, progress)
        self.extractor.reset()
        self.selfcal = load_selfcal(self.cfg, self.profile, width, height)
        self.cam = build_camera(self.cfg, width, height, self.calib, self.vp, self.selfcal)
        self.vehicle = vehicle_params(self.calib)
        self.ranger = ObstacleRanger(self.cfg, self.cam, self.calib, self.selfcal)
        self.metric_depth = build_metric_depth(self.cfg, self.device)
        self._depth_pool = self._depth_job = None
        if (self.metric_depth and self.device.startswith("npu:")
                and self.cfg.get("parallel_npu_depth", False)):
            self._depth_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="metric-depth", initializer=_bind_depth_device,
                initargs=(int(self.device.split(":")[1]),))
        self.horizon_v = self.cam.horizon_v()
        self.tracker = CenterlineTracker(self.cfg, self.cam)
        self.turn_path = TurnPathTracker(self.cfg,self.cam)
        self.path_filter = PathContinuityFilter(self.cfg,self.cam)
        self.turn_guard = TurnGeometryGuard(self.cfg,self.cam)
        self.visible_verge = VisibleVergeTracker(self.cfg,self.cam,video_path)
        self.motion_tracker = (VisualMotionTracker(self.cfg,self.cam)
                               if self.cfg.get("motion_tracking",{}).get("enabled",True) else None)
        self.steer = SteeringEstimator(self.cfg, self.cam, self.vehicle)
        self.fsm = AdvisoryFSM(self.cfg)
        self.side_opening = SideOpening() if self.cfg["camera"].get("detect_side_opening") else None
        self.speed = SpeedSource(self.cfg, video_path)
        self.local_camera = None
        self.marked_lane = None
        if self.cfg["road_guidance"]["enabled"]:
            from .planning.marked_lane import MarkedLane
            self.marked_lane = MarkedLane(self.cfg, self.visible_verge.cam, self.vehicle,
                                          offset_m=self.ranger.offset)
        self.predictor = MotionPredictor(self.cfg, self.cam, self.selfcal, self.vehicle)
        self.road_preview = RoadPreviewEstimator(self.cfg, self.cam, self.selfcal)
        self.steering_wheel = SteeringWheelEstimator(self.cfg, video_path, self.vehicle)
        self.corridor_steering = CorridorSteeringEstimator(self.cfg, video_path, self.vehicle)
        # v0.33.0: wording grade of the shown steering-wheel angle (text and colour only).
        self.turn_wording = TurnWording((self.cfg.get("steering_wheel") or {}).get("wording"))
        # v0.33.0: shown corridor source / amber flag held 0.25 s (display only; export keeps per-frame values).
        self.corridor_display = CorridorDisplayFilter((self.cfg.get("road_guidance") or {}).get("display_filter"))
        # v0.33.0: one-line driving tip (display text only; the advisory state and vehicle mapping are unchanged).
        self.driving_tip = DrivingTip((self.cfg.get("advisory") or {}).get("tip"))
        # Half of the horizontal view: a bend beyond it cannot be seen as road geometry.
        self.corridor_steering.view_half_angle = math.atan(.5*width/self.cam.fx)
        # The shared range filter below performs endpoint smoothing once,
        # after selection. Cascading the same filter in each branch shrinks
        # recovery and can leave a permanently short distant fragment.
        self.road_guidance = VisibleRoadGuidance(self.cfg, self.cam, self.selfcal, self.vehicle, stabilize_extent=False)
        self.crawl_gate = CrawlSpeedGate(self.cfg)
        self.road_guidance_primary = VisibleRoadGuidance(self.cfg, self.cam, self.selfcal, self.vehicle, stabilize_extent=False)
        self.roaming = (VisualRoaming(self.road_guidance_primary, self.visible_verge.cam)
                        if self.side_opening and self.marked_lane else None)
        guidance_gap = float(self.cfg.get("road_guidance", {}).get("max_gap_s", .35))
        self.guidance_selector = RoadGuidanceSelector(guidance_gap)
        self.guidance_source_selector = RoadMotionGuidanceSelector(guidance_gap)
        self.guidance_range = GuidanceRangeFilter(self.cfg, height, guidance_gap)
        self.pavement_motion_guidance = PavementSupportedMotionGuidance(self.cfg, self.cam, self.selfcal, self.vehicle, stabilize_extent=False)
        # Road branches may project with the stable verge camera while the motion
        # branch uses the live camera; the anchor stage matches the source polygon.
        self.anchored_guidance = VehicleAnchoredGuidance(
            self.cfg, [self.cam, getattr(self.visible_verge, "cam", None)], self.selfcal, self.vehicle)
        o = self.cfg["obstacles"]
        self.detector = ObstacleDetector(self.cfg, self.device) if o["enabled"] else None
        from .perception.hazards import build_hazard_detector
        self.hazards = build_hazard_detector(self.cfg, self.device)
        # The first Ultralytics import changes the process-wide OpenCV setting.
        configure_opencv(self.cfg)
        self.lights = TrafficLightRecognizer(self.cfg, width, height)
        if not self.lights.enabled or self.detector is None:
            self.lights = None
        self.bypass = BypassFinder(self.cfg, width, height)
        self.hazard_passing = HazardAssessor(self.cfg, width, height)
        self.person_review = PersonSemanticReview(self.cfg)
        self.zone_mid, self.zone_near = float(o["zone_mid"]), float(o["zone_near"])
        self.vehicle_cls = set(o.get("vehicle_classes") or [])
        self.last_idx: int | None = None
        self.previous_road_prob = None
        self.surface_evidence = SurfaceEvidence()
        self.near_field = NearFieldGuard((self.vehicle or {}).get('rear_axle_to_camera_m'))
        self.road_failures = 0
        c = self.cfg["camera"]
        self.dyn = bool(c.get("dynamic_horizon", True)) and not self.cam.calibrated   # 标定后以实测俯仰为准
        self.dyn_tau = float(c.get("dynamic_horizon_tau_s", 1.0))
        self.dyn_lim = float(c.get("dynamic_horizon_max_ratio", 0.06)) * height
        self.dyn_straight = float(c.get("dynamic_horizon_straight_deg", 5.0))
        self.prev_straight = False
        self.v0 = self.horizon_v
        self.last_t: float | None = None
        log.info("相机：%s；地平线 v=%.1f px；俯仰 %.2f°，偏航 %.2f°", self.cam.note, self.horizon_v,
                 np.degrees(self.cam.pitch), np.degrees(self.cam.yaw))
        if self._remote is not None and self.motion_tracker and self.cfg.get("frontend_motion", True):
            # Optical flow joins the image-only work the front-end process does ahead: see _provide_pitch.
            try:
                self._remote.start_motion(self.cfg, self.cam)
            except FrontEndError as exc:
                self._remote_failed(exc)

    def describe(self) -> dict:
        return {
            "profile": self.profile, "device": self.device, "segmenter": self.segmenter.label,
            "refiner": self.refiner.label if self.refiner else None,
            "turn_specialist":self.turn_specialist.label if self.turn_specialist else None,
            "turn_specialist_policy":"current-frame weak/curved road candidate; retain baseline on loss or worse score",
            "segmentation_inference": (self.segmenter.inference.describe()
                                        if hasattr(self.segmenter, "inference") else None),
            "refinement_inference": (self.refiner.inference.describe()
                                      if self.refiner and hasattr(self.refiner, "inference") else None),
            "detector": str(self.cfg["obstacles"]["weights"]) if self.detector else "关闭",
            "obstacle_tracking": self.detector.describe() if self.detector else None,
            "hazard_detector": self.hazards.describe() if getattr(self, "hazards", None) else None,
            "traffic_lights": ({"source": "general detector class 'traffic light' + shared lamp classifier",
                                "decision": "for going straight; multi-frame confirmation",
                                "stop_position": "lead vehicle, stop line or crosswalk in the band straight ahead; estimated",
                                "color_backend": getattr(self.lights, "color_backend", "legacy"),
                                "autoware_color": (self.lights.autoware_color.describe()
                                                    if getattr(self.lights, "autoware_color", None) else None),
                                "config": self.cfg["obstacles"].get("traffic_lights", {})}
                               if getattr(self, "lights", None) else None),
            "person_review": self.person_review.describe(),
            "wiper_occlusion": self.wiper.describe(),
            "camera_note": self.cam.note, "calibrated": self.cam.calibrated, "unit": self.cam.unit,
            "obstacle_distance": self.ranger.describe(),
            "metric_depth": self.metric_depth.describe() if self.metric_depth else {"available": False},
            "horizon_v_px": round(self.horizon_v, 1), "horizon_v_px_base": round(self.v0, 1),
            "dynamic_horizon": self.dyn, "pitch_deg": round(float(np.degrees(self.cam.pitch)), 3),
            "yaw_deg": round(float(np.degrees(self.cam.yaw)), 3), "hfov_deg_nominal": self.cfg["camera"]["hfov_deg"],
            "focal_px": round(float(self.cam.fx), 2),
            "hfov_deg_effective": round(float(np.degrees(2 * np.arctan(self.W / 2 / self.cam.fx))), 2),
            "selfcal": None if not self.selfcal else {
                k: self.selfcal.get(k) for k in ("_path", "note", "f_px", "f_ci95", "foe_u", "foe_v", "accepted_focal",
                                                  "accepted_foe", "verified", "cam_height_m", "cam_height_ci95")},
            "vanishing_point": self.vp, "speed_source": self.speed.label,
            "motion_prediction": {"model": "constant_speed_yaw", "version": "0.14.0",
                "config": self.cfg.get("prediction", {}), "speed_source": self.speed.prediction_label,
                "origin": "camera_ground", "scale_source": self.predictor.scale_source,
                "band_definition": "assumed vehicle width plus margin; not a full calibrated swept body",
                "road_mask_clipped": False, "road_center_required": False},
            "displayed_turn": {"model": "sensor_or_corridor_steering_wheel_suggestion", "version": "0.18.0",
                "config": self.cfg.get("steering_wheel", {}),
                "road_geometry_required": self.cfg.get("road_guidance", {}).get("enabled", True),
                "road_guidance": self.cfg.get("road_guidance", {}),
                "effective_parameters": {"wheelbase_m": self.steering_wheel.wheelbase,
                    "steering_ratio": self.steering_wheel.ratio,
                    "parameters_estimated": self.steering_wheel.parameters_estimated},
                "kinematic_formula": "atan(wheelbase * yaw_rate_rad_s / speed_mps) * steering_ratio",
                "corridor_formula": "steering_ratio * atan(wheelbase * 2*y_target/(x_target^2+y_target^2))",
                "corridor_origin_assumption": "camera ground origin; painted_lane adds rear_axle_to_camera_m to target x when available",
                "marked_lane_projection": bool(self.marked_lane and self.marked_lane.detector),
                "model_filter": "current visible road target + bounded smooth entry; conflicting old direction withheld",
                "confidence_definition": ("median over confidence_window_s of the frame evidence; frame evidence = the higher of "
                                          "the road evidence score and the support of the displayed angle by the measured turn "
                                          "(motion_support); heuristic grades, not probabilities"),
                "filter_limits_calibrated": False,
                "raw_observations_preserved": True,
                "legacy_kinematic_speed_confirmation": "elapsed persistence and independent OSD row identities",
                "selected_mode": ("sensor" if self.steering_wheel.sensor_configured else
                                  self.cfg.get("steering_wheel", {}).get("mode", "corridor")),
                "historical_yaw_column": "recent_yaw_angle_deg", "vehicle_control": False},
            "reference_path": self.cfg["reference_path"], "preview_distance_h": self.cfg["steering"]["preview_distance_h"],
            "steering_reference": {"version": "0.9.0", "filter": "median + 1 Euro + bounded rate/acceleration",
                "config": self.cfg["steering"], "visible_path_only": True, "vehicle_interface": False,
                "parallel_current_frame_motion": self.cfg.get("parallel_motion", True),
                "motion_measured_ahead_in_front_process": bool(getattr(getattr(self, "_remote", None), "motion", False)),
                "path_reference_definition": "preview bearing in degrees; not a wheel angle"},
            "road_tracking": {"version":"0.9.9","paved_surface_recovery":self.surface_recovery.enabled,
                             "midpoint_fit":"observed_verges_only_prefer_paired",
                             "fit_models":"affine_quadratic_cubic_bic",
                             "nonlinear_x_max_h":self.tracker.local_x_max,
                             "affine_search_x_max_h":self.tracker.x_max,
                             "final_filter_checks_current_midpoints":True,
                             "corridor_overlay_clipped_to_visible_road":self.cfg.get("road_guidance", {}).get("enabled", True),
                             "visible_verge_geometry":self.visible_verge.enabled,
                             "approach_connection":"pavement_supported_low_confidence_no_new_center_observations",
                             "shared_path_corridor_extent":False,
                             "displayed_corridor_source":"visible_road_guidance_when_enabled_otherwise_motion_prediction",
                             "obstacle_corridor_source":"time_prediction_only",
                             "width_history_note":self.visible_verge.widths.note,
                             "stable_geometry_horizon_px":self.visible_verge.cam.horizon_v(),
                             "geometry_projection_independent_of_dynamic_horizon":self.visible_verge.enabled,
                             "path_models":["polynomial","polyline_with_normal_cross_sections"],
                             "near_pavement_consensus":self.surface_recovery.near_enabled,
                             "motion_compensation":"current_ground_feature_homography",
                             "final_path_tau_s":self.path_filter.tau,"unobserved_corridor":False,
                             "inferred_turn_path":"low_confidence_current_motion_and_pavement",
                             "turn_geometry_guard":self.turn_guard.enabled,
                             "maximum_turn_reversal_px":self.turn_guard.max_reversal,
                             "turn_guard_definition":"weak-boundary inferred path; current pavement and turn sign; not a measured midpoint",
                             "corridor_smoothing":"current contiguous full_width pavement support; timed motion kept separate"},
        }

    def reset(self) -> None:
        """跳转或后退后清空所有时域状态。"""
        self._drain_depth()
        self._drain_front()
        self._refined_frame = None
        self._expect_refinement = False
        self._clipped_review = None
        if getattr(self, "_remote", None) is not None:
            try:
                self._remote.reset()
            except FrontEndError as exc:
                self._remote_failed(exc)
        if getattr(self, "center_display", None) is not None:
            self.center_display.reset()
        self.extractor.reset()
        self.tracker.reset()
        if getattr(self,"turn_path",None):
            self.turn_path.reset()
        if getattr(self,"path_filter",None):
            self.path_filter.reset()
        if getattr(self,"turn_guard",None):
            self.turn_guard.reset()
        if getattr(self,'visible_verge',None):self.visible_verge.reset()
        if getattr(self,"motion_tracker",None):
            self.motion_tracker.reset()
        self.steer.reset()
        self.road_preview.reset()
        self.steering_wheel.reset()
        self.corridor_steering.reset()
        if getattr(self, "turn_wording", None) is not None:
            self.turn_wording.reset()
        if getattr(self, "corridor_display", None) is not None:
            self.corridor_display.reset()
        if getattr(self, "driving_tip", None) is not None:
            self.driving_tip.reset()
        self.road_guidance.reset()
        self.crawl_gate.reset()
        self.road_guidance_primary.reset()
        if getattr(self, 'roaming', None):
            self.roaming.reset()
        self.guidance_selector.reset()
        self.guidance_source_selector.reset()
        self.guidance_range.reset()
        self.pavement_motion_guidance.reset()
        self.anchored_guidance.reset()
        if getattr(self, "marked_lane", None):
            self.marked_lane.reset()
        self.predictor.reset()
        self.wiper.reset()
        if getattr(self, "shadow_review", None) is not None:
            self.shadow_review.reset()
        if getattr(self, "loss_review", None) is not None:
            self.loss_review.reset()
        if getattr(self, "mask_display", None) is not None:
            self.mask_display.reset()
        self.wiper_support.reset()
        self.fsm.reset()
        if getattr(self, "side_opening", None):
            self.side_opening.reset()
        self.ranger.reset()
        if self.detector:
            self.detector.reset()
        if getattr(self, "hazards", None):
            self.hazards.reset()
        if getattr(self, "lights", None):
            self.lights.reset()
        if getattr(self, "bypass", None):
            self.bypass.reset()
        if getattr(self, "hazard_passing", None):
            self.hazard_passing.reset()
        self.person_review.reset()
        self.last_idx = self.last_t = None
        self.previous_road_prob = None
        if getattr(self, 'surface_evidence', None) is not None:
            self.surface_evidence.reset()
        if getattr(self, 'near_field', None) is not None:
            self.near_field.reset()
        self.road_failures = 0
        self.prev_straight = False
        self._set_horizon(self.v0)

    def _front_detect(self, img, t):
        return front_detect(self.wiper, self.detector, img, t, getattr(self, "hazards", None))

    def _front_segment(self, img, obstacles):
        return front_segment(self.segmenter, img, obstacles, self.person_review.enabled,
                             getattr(self, "surface_recovery", None) is not None)

    def _drain_depth(self):
        # If road fitting aborted before readback, discard that observation.
        # No prior exposure can queue ahead of a new one after a seek.
        if getattr(self, "_depth_job", None) is not None:
            wait([self._depth_job])
            self._depth_job = None

    def _submit_depth(self, img, obstacles):
        """Start one measurement for this exposure. Never carry a failed handle forward."""
        self._drain_depth()
        if not (self.metric_depth and self.ranger.method == "hybrid"
                and any(ob.detection_source == "detector" for ob in obstacles)):
            return None, 0.
        started = time.perf_counter()
        try:
            if getattr(self, "_depth_pool", None) is not None:
                handle = self._depth_job = self._depth_pool.submit(
                    _read_depth, self.metric_depth, img.copy(), self.cam.fx)
            else:
                handle = self.metric_depth.submit(img, self.cam.fx)
        except (RuntimeError, ValueError) as exc:
            self.metric_depth.last_error = str(exc)
            log.warning("当前帧深度推理失败，退回几何观测：%s", exc)
            handle = None
        return handle, (time.perf_counter() - started) * 1e3

    def _range_exposure(self, obstacles, t, pending, occlusion):
        """Read the current depth once and commit the current ranges."""
        started = time.perf_counter()
        depth = None
        if pending is not None:
            try:
                if isinstance(pending, Future):
                    try:
                        depth = pending.result()
                    finally:
                        self._depth_job = None
                else:
                    depth = pending.cpu().numpy()
                if depth is not None and occlusion is not None:
                    depth = depth.copy()
                    depth[resized_mask(occlusion, depth.shape)] = np.nan
            except (RuntimeError, ValueError) as exc:
                depth = None
                self.metric_depth.last_error = str(exc)
                log.warning("当前帧深度推理失败，退回几何观测：%s", exc)
        self.ranger.update(obstacles, t, depth)
        return (time.perf_counter() - started) * 1e3

    def _start_remote(self) -> None:
        """Run the image-only front end in its own process (see frontend_process)."""
        try:
            self._remote = FrontEndProcess(self.cfg, self.device, self.W, self.H,
                                           PersonSemanticReview(self.cfg).enabled, True)
        except Exception as exc:
            self._remote = None
            log.warning("前端进程启动失败，改为单进程处理：%s", exc)

    def _remote_failed(self, exc) -> None:
        """Fall back to single-process operation; the front-end history restarts as after a seek."""
        log.warning("前端进程不可用，改为单进程处理：%s", exc)
        remote, self._remote = self._remote, None
        self._front_jobs = {}
        if remote is not None:
            remote.close()
            if getattr(remote, "motion", False) and getattr(self, "motion_tracker", None):
                self.motion_tracker.reset()      # the motion history was kept by the front-end process
        self.wiper.reset()
        if self.detector:
            self.detector.reset()
        if getattr(self, "hazards", None):
            self.hazards.reset()

    def prefetch(self, idx: int, t: float, img: np.ndarray) -> bool:
        """Start the image-only work of the next frame while the current one is finished.

        Optional, and only with the front-end process. Accepted only for the
        frame that directly follows the last one started, so the detector,
        tracker and wiper history advance in frame order exactly as without it;
        process() then picks the result up. Any other call order ends in
        process() resetting the pipeline as on a seek. Results are identical
        with and without prefetching.
        """
        remote = getattr(self, "_remote", None)
        if remote is None or self._front_next != idx or self._front_jobs:
            return False
        try:
            self._front_jobs[idx] = remote.submit(np.asarray(img), t)
        except FrontEndError as exc:
            self._remote_failed(exc)
            return False
        self._front_next = idx+1
        return True

    def _drain_front(self) -> None:
        """Finish and discard image-only work started for frames that will not be processed."""
        jobs, self._front_jobs = getattr(self, "_front_jobs", {}), {}
        for job in jobs.values():
            try:
                job.result()
            except FrontEndError as exc:
                self._remote_failed(exc)
        self._front_next = None

    def _provide_pitch(self) -> None:
        """Give the front-end process the camera pitch for the frame it is working on ahead.

        A motion measurement made in this process reads the pitch at the start
        of its frame, which is the pitch left by the previous frame's horizon
        update. That update has just run and nothing else changes the pitch
        before the next frame, except a reset, which discards the work started
        ahead. So the value is final here, and the front-end process can measure
        the next frame's motion while this frame is still being finished.
        """
        for job in list(self._front_jobs.values()):
            try:
                job.provide(self.cam.pitch)
            except FrontEndError as exc:
                self._remote_failed(exc)
                break

    def close(self) -> None:
        """Stop the front-end process, if any. The pipeline must not be used afterwards."""
        pool, self._depth_pool = getattr(self, "_depth_pool", None), None
        if pool is not None:
            pool.shutdown(wait=True)
            self._depth_job = None
        remote, self._remote = getattr(self, "_remote", None), None
        self._front_jobs = {}
        if remote is not None:
            remote.close()

    def _refiner_predict(self, img, pending=None):
        """The larger model's road probability for this frame, computed at most once per frame."""
        if getattr(self, "_refined_frame", None) is None:
            handle = self.refiner.submit(img) if pending is None else pending
            self._refined_frame = self.refiner.collect(handle)
        return self._refined_frame[0].copy()

    def _refiner_surface(self):
        """Sidewalk channel of the same forward pass as _refiner_predict."""
        frame = getattr(self, "_refined_frame", None)
        return None if frame is None or frame[1] is None else frame[1].copy()

    def _set_horizon(self, v: float) -> None:
        import math

        self.horizon_v = v
        if self.cam.H is None:
            self.cam.pitch = math.atan((self.cam.cy - v) / self.cam.fy)

    def _adapt_horizon(self, scan, t: float) -> None:
        """在线修正俯仰：用本帧路宽线性模型的零点（局部路面的消失线）做慢速指数平滑，并限制在名义值附近。
        只在直道帧更新：弯道上远处行的水平路宽被拉长，零点会偏高；而地平线误差不会让直道变弯，
        所以用上一帧“道路方向角和近处方向都接近 0”判断直道是可靠的。"""
        import math

        if not self.dyn or not self.prev_straight or not scan.ok or scan.width_zero_v is None:
            return
        if scan.width_fit_n < 8 or scan.width_fit_rel_rms is None or scan.width_fit_rel_rms > 0.06:
            return
        z = float(np.clip(scan.width_zero_v, self.v0 - self.dyn_lim, self.v0 + self.dyn_lim))
        dt = 1.0 / 16 if self.last_t is None else max(1e-3, t - self.last_t)
        a = 1.0 - math.exp(-dt / self.dyn_tau)
        self._set_horizon(self.horizon_v + a * (z - self.horizon_v))

    def _lane_frame(self, *args, **kwargs):
        """Offline compatibility for archived lane experiments. No runtime dispatch."""
        from .legacy_lane_replay import lane_frame
        return lane_frame(self, *args, **kwargs)

    def _reset_discontinuity(self):
        """A gap breaks visual evidence. Preserve active live prohibitions only."""
        if not getattr(self.speed, 'live', False):
            self.reset()
            return
        guard = getattr(self, 'near_field', None)
        if guard is not None:
            lost = guard.hidden.union(guard.contacts, guard.braking)
            passage = guard.passage
            passage.interrupt()
        fsm = getattr(self, 'fsm', None)
        waiting = bool(getattr(fsm, 'waiting_for_green', False) or getattr(fsm, 'start_signal_pending', False))
        self.reset()
        if guard is not None:
            guard.passage = passage
            guard.hidden.update(lost)
        if waiting:
            # The first image after a gap may already be missing the lamp.
            # Invalidate all cached votes and require a new green sequence.
            self.fsm.waiting_for_green = True
            self.fsm.restart.require_green()

    def process(self, idx: int, t: float, img: np.ndarray, lookahead=None) -> FrameResult:
        """Process one frame. `lookahead` = (idx+1, time, image) of the next frame, if the
        caller has already decoded it: its image-only work then runs on another
        thread while this frame is finished. Results do not depend on it."""
        # Drop ndarray subclasses (including annotations on old JPEG replays).
        img = np.asarray(img)
        if self.last_idx is not None and idx != self.last_idx + 1:
            # Seeking in a recording begins a new replay. A dropped live
            # frame must not clear a hazard under the bumper with the tracker.
            self._reset_discontinuity()
        # Freeze one observation before starting inference. Every consumer
        # sees the same speed and key even if a new reading arrives mid-frame.
        speed_mps, speed_source, speed_key = self.speed.sample_at(t)
        previous_frame_t = self.last_t
        self.last_idx = idx
        tm: dict[str, float] = {}
        # Image-only work (wiper, detector, segmentation) may already have been
        # done for this frame by prefetch() while the previous frame was being
        # finished; the computation and its order are the same either way.
        job = getattr(self, "_front_jobs", {}).pop(idx, None)
        tm["prefetched"] = int(job is not None)
        front = None
        motion_ahead = None
        if getattr(self, "_remote", None) is not None:
            try:
                if job is None:
                    job = self._remote.submit(img, t)
                # A frame started ahead already has its pitch: see _provide_pitch.
                job.provide(self.cam.pitch)
                if job.pitch is not None and job.pitch != self.cam.pitch:
                    log.error("前端进程测量运动时使用的俯仰角与当前值不一致：%r / %r", job.pitch, self.cam.pitch)
                front = job.result()
            except FrontEndError as exc:
                self._remote_failed(exc)
        motion_tracker = getattr(self, "motion_tracker", None)
        parallel_motion = motion_tracker and motion_ahead is None and self.cfg.get("parallel_motion", True)
        prepared = None
        if front is None:
            # Only the immutable previous exposure is needed for corner
            # selection. The flow fit still waits for current masks and boxes.
            corners = None
            if (parallel_motion and isinstance(motion_tracker, VisualMotionTracker)
                    and motion_tracker.prev is not None and motion_tracker.prev_occlusion is None):
                corners = _MOTION_POOL.submit(motion_tracker.prepare_points)
            try:
                wiper, occlusion, obstacles, wiper_ms, detect_ms, approaching_boxes = self._front_detect(img, t)
            finally:
                if corners is not None:
                    prepared = corners.result()
        else:
            (wiper, occlusion, obstacles, wiper_ms, detect_ms, approaching_boxes), segmented, motion_ahead = front
        placeable = _placeable(obstacles)
        if placeable is not obstacles:
            tm["boxes_dropped"] = len(obstacles)-len(placeable)
            if not getattr(self, "_boxes_dropped_reported", False):
                self._boxes_dropped_reported = True
                log.warning("第 %d 帧有 %d 个目标框的坐标不是有限数值，已忽略（此后不再逐帧提示）", idx, tm["boxes_dropped"])
        # Light housings come from the detector's forward pass but are not obstacles.
        obstacles, light_boxes = split_lights(placeable)
        # Publish the same camera detections before road fitting and ranging.
        # One tuple pairs immutable coordinates with their original exposure.
        preview = getattr(self, 'preview_input', None)
        if preview is not None and preview[0] == idx:
            observed = tuple((ob.cls, ob.score, tuple(ob.detector_box if ob.detector_box is not None else ob.box))
                             for ob in obstacles if ob.detection_source == 'detector')
            self.preview_output = (preview[1], preview[2], observed)
        self._front_next = idx+1
        if lookahead is not None:
            self.prefetch(*lookahead)
        occluded_boxes = mask_boxes(occlusion)
        tm["wiper"] = wiper_ms
        tm["wiper_active"] = int(wiper.active)
        tm["wiper_coverage"] = wiper.coverage
        motion_future = (_MOTION_POOL.submit(_timed_motion, motion_tracker, img, t, obstacles, occlusion, prepared)
                         if parallel_motion else None)
        if front is None:
            try:
                segmented = self._front_segment(img, obstacles)
            except BaseException:
                # Complete outstanding state mutation before reset/close is possible.
                if motion_future is not None:
                    motion_future.result()
                raise
        prob, person_context, surface_context, segment_ms = segmented
        t1 = time.perf_counter()
        self._refined_frame = None
        tm["shadow_model"] = 0
        tm["shadow_recovered_fraction"] = 0.
        shadow = getattr(self, "shadow_review", None)
        if shadow is not None and shadow.enabled and self.refiner is not None:
            # Shaded pavement the fast model rejects: ask the larger model, only
            # when this frame shows a broad dark patch beside the road.
            patch = shadow.suspect(prob, img, self.horizon_v, [o.box for o in obstacles], occlusion)
            if patch is not None:
                if shadow.wants_model(t):
                    try:
                        shadow.observe(self._refiner_predict(img), t)
                        tm["shadow_model"] = 1
                    except BaseException:
                        if motion_future is not None:
                            motion_future.result()
                        raise
                prob = shadow.apply(prob, patch, t)
                tm["shadow_recovered_fraction"] = shadow.last_fraction
        # Enqueue the same exposure's optional GPU review while optical
        # flow is still in flight. The frame-local handle is only consumed
        # if road quality requires it. Join the tracker even on failure.
        pending_review = None
        last_trial = getattr(self, '_clipped_review', None)
        # Expiry alone does not request another trial. The current fit may
        # have recovered, and a speculative GPU submission cannot be undone.
        if (getattr(self, "_expect_refinement", False) and self.refiner is not None
                and self._refined_frame is None and not wiper.active):
            try:
                pending_review = self.refiner.submit(img)
            except BaseException:
                if motion_future is not None:
                    motion_future.result()
                raise
        t2 = time.perf_counter()
        motion_start = time.perf_counter()
        tm["motion_ahead"] = int(motion_ahead is not None)
        if motion_ahead is not None:
            motion, motion_ms = motion_ahead
        elif motion_future is not None:
            motion, motion_ms = motion_future.result()
        else:
            motion = ((motion_tracker.update(img,t,obstacles,occlusion_mask=occlusion) if occlusion is not None
                       else motion_tracker.update(img,t,obstacles)) if motion_tracker else VisualMotion())
            motion_ms = (time.perf_counter()-motion_start)*1e3
        tm["motion"] = motion_ms
        tm["motion_wait"] = (time.perf_counter()-motion_start)*1e3
        signal_start = time.perf_counter()
        lights = getattr(self, "lights", None)
        signal = (lights.update(img, light_boxes, t, motion.yaw_rate_deg_s if motion.valid else math.nan, self.cam.fx)
                  if lights is not None else None)
        tm["signal"] = (time.perf_counter()-signal_start)*1e3
        # A detected blade supplies no road support for estimating ground motion.
        current_evidence = self.wiper_support.exclude(prob, occlusion)
        transform = (ground_motion(motion,getattr(self,"previous_road_prob",None),current_evidence,self.cam)
                     if wiper.active else None)
        prior_probability = self.wiper_support.prior(prob.shape, occlusion, transform, t, motion.observation_dt_s)
        protect = lambda values: self.wiper_support.protect(values, occlusion, prior_probability)
        exclude = lambda values: self.wiper_support.exclude(values, occlusion)
        prob = protect(prob)
        tm["wiper_inferred_road_fraction"] = self.wiper_support.inferred_fraction
        tm["loss_model"] = 0
        tm["loss_recovered_fraction"] = 0.
        loss = getattr(self, "loss_review", None)
        if loss is not None and loss.enabled:
            # Road the fast model had in the previous frame and drops in this one (rutted dirt,
            # construction surfaces): the larger model may restore it, nothing else.
            if self.refiner is not None and not wiper.active:
                moved = None
                step = t-loss.previous_t if loss.previous_t is not None else math.nan
                if (motion.valid and math.isfinite(motion.yaw_rate_deg_s) and math.isfinite(speed_mps)
                        and math.isfinite(step) and abs(motion.observation_dt_s-step) <= .01):
                    try:
                        metres = 1. if self.cam.calibrated else float((self.selfcal or {}).get("cam_height_m"))/self.cam.height_m
                    except (TypeError, ValueError, ZeroDivisionError):
                        metres = math.nan
                    moved = ego_ground_homography(self.cam, metres, speed_mps*step, math.radians(motion.yaw_rate_deg_s)*step)
                if loss.begin(prob, t, moved, (self.W, self.H)):
                    lost = loss.suspect(prob, (self.W, self.H), [o.box for o in obstacles], occlusion)
                    if lost is not None:
                        if loss.wants_model(t):
                            loss.observe(self._refiner_predict(img, pending_review), t)
                            tm["loss_model"] = 1
                        prob = loss.apply(prob, lost, t)
                        tm["loss_recovered_fraction"] = loss.last_fraction
            loss.commit(prob, t, usable=not wiper.active)
        review_start = time.perf_counter()
        if self.person_review.enabled and any(
                human_candidate(ob) or ob.cls in self.person_review.animal_classes for ob in obstacles):
            context = person_context
            obstacles = self.person_review.update(obstacles, context, (self.W, self.H), t, img,
                                                  horizon_v=self.horizon_v)
        else:
            self.person_review.update([], None, (self.W, self.H), t)
        mark_obstacles(obstacles, occlusion)
        tm["person_review"] = (time.perf_counter() - review_start) * 1e3
        # Membership is final. The CUDA review has already enqueued its own
        # readback fence, so depth cannot delay collection of the road maps.
        depth_pending, range_submit_ms = self._submit_depth(img, obstacles)
        selfcal_height = (self.selfcal or {}).get("cam_height_m", math.nan)
        # A passing flank can leave the image faster than the tracker
        # contracts. Keep its ID, but use this exposure for the footprint,
        # range, pavement exclusions, advisory and the displayed rectangle.
        apply_vehicle_observations(obstacles, self.W, self.H)
        assessor = getattr(self, 'hazard_passing', None)
        surface = getattr(self, 'surface_evidence', None)
        patches, covers = {}, {}
        if surface is not None:
            patches, covers = surface.update(
                img, prob, obstacles, self.cam, t, motion, speed_mps,
                clear=not wiper.active and occlusion is None,
                low_height_m=assessor.low if isinstance(assessor, HazardAssessor) else .12)
        boxes = [o.box for o in obstacles if o.cls in self.vehicle_cls]
        recovery = getattr(self, "surface_recovery", None)
        primary_sidewalk=None
        primary_paved=exclude(prob.copy())
        primary_road=primary_paved
        if recovery is not None:
            context = surface_context
            if context is not None:
                context = exclude(context)
                primary_paved=exclude(np.clip(prob+context,0.,1.))
            primary_sidewalk=context
            prob = protect(recovery.refine(prob, context, img, self.horizon_v, [o.box for o in obstacles]))
            tm["surface_recovered_fraction"] = recovery.last_fraction
        if not wiper.active:
            transform = ground_motion(motion,getattr(self,"previous_road_prob",None),prob,self.cam)
        tracking_transform = (transform if motion.valid and abs(motion.yaw_rate_deg_s)>=
                              float(self.cfg["road"]["smoothing"].get("motion_comp_min_rate_deg_s",2.)) else None)
        tm["road_motion_compensated"] = int(self.tracker.warp_prior(tracking_transform))
        specialist=getattr(self,'turn_specialist',None)
        turn_eligible=(specialist is not None and motion.valid and motion.confidence>=.6
                       and abs(motion.yaw_rate_deg_s)>=2.)
        near_request=(specialist is not None and recovery is not None
                      and recovery.needs_near_review(prob,primary_sidewalk))
        verge=getattr(self,'visible_verge',None)
        visible_enabled=verge is not None and verge.enabled
        specialist_needed=turn_eligible or near_request or (visible_enabled and specialist is not None)
        prior = (copy.deepcopy(self.extractor), copy.deepcopy(self.tracker)) if self.refiner or specialist_needed else None
        turn_prior=prior if specialist_needed else None
        scan_started = time.perf_counter()
        scan = self.extractor.extract(prob, self.horizon_v, boxes, occlusion_mask=occlusion)
        track_started = time.perf_counter()
        tm['road_scan'] = (track_started - scan_started) * 1e3
        if not wiper.active:
            self._adapt_horizon(scan, t)
        self._provide_pitch()
        self.last_t = t
        road = self.tracker.update(scan, t)
        tm['road_track'] = (time.perf_counter() - track_started) * 1e3
        refined, adopted = False, False
        refine_ms = 0.0
        # A temporal fit rejection on a wide road can request the larger
        # segmenter for every exposure even when neither model sees a verge.
        # Only suppress another geometry trial. Never borrow an older scan,
        # upgrade the current fit, or suppress shadow / loss / lane reviews.
        request = self.refiner is not None and needs_refinement(road, self.refine_conf)
        clipped = None
        straight = motion.valid and abs(motion.yaw_rate_deg_s) < 2.
        if (request and road.status == 'low' and road.confidence >= .35
                and road.conf_parts.get('coverage', 0.) >= .95
                and clipped_near_rows(scan)
                and not wiper.active and occlusion is None and not near_request
                and straight
                and not getattr(signal, 'turning', False)
                and 0. <= speed_mps <= 4. and not any(o.box[3] >= .67*self.H for o in obstacles)
                and self._refined_frame is None):
            clipped = clipped_pavement(scan)
        # Centerline fits omit full-width rows, so the fit residuals here
        # describe distant edges. Test current near pavement directly.
        repeated = last_trial is not None and last_trial.redundant(
            t, clipped, speed_mps, img, motion)
        if not repeated:
            self._clipped_review = None
        tm['refinement_redundant'] = int(repeated)
        if request and not repeated:
            refined = True
            refine_start = time.perf_counter()
            refine_prob = protect(self._refiner_predict(img, pending_review))
            if recovery is not None:
                context = self._refiner_surface()
                if context is not None:
                    context = exclude(context)
                refine_prob = protect(recovery.refine(refine_prob, context, img, self.horizon_v, [o.box for o in obstacles]))
            trial_ex = copy.deepcopy(prior[0]) if specialist_needed else prior[0]
            trial_scan = trial_ex.extract(refine_prob, self.horizon_v, boxes, occlusion_mask=occlusion)
            # Keep the untouched prior for any subsequent specialist or repair.
            if refinement_can_win(trial_scan):
                trial_tr = copy.deepcopy(prior[1]) if specialist_needed else prior[1]
                trial_tr.cam = self.cam
                trial_road = trial_tr.update(trial_scan, t)
                if prefer_refinement(road, trial_road, prob, refine_prob, self.W, self.H,
                                     self.cfg["segmentation"]["prob_threshold"]):
                    self.extractor, self.tracker = trial_ex, trial_tr
                    scan, road, prob, adopted = trial_scan, trial_road, refine_prob, True
            elif (clipped is not None and clipped_near_rows(trial_scan)
                  and clipped_pavement(trial_scan) is not None):
                self._clipped_review = ClippedReview.record(t, clipped, speed_mps, img)
            refine_ms = (time.perf_counter() - refine_start) * 1e3
        self._expect_refinement = (refined and self._clipped_review is None
                                   and getattr(self, "device", None) == "cuda")
        tm["refinement_submitted_early"] = int(pending_review is not None)
        turn_attempted=turn_adopted=False
        turn_ms=0.
        baseline_status=road.status
        near_review=(specialist_needed and recovery is not None and recovery.needs_near_review(prob,primary_sidewalk))
        turn_prob=None
        turn_raw_prob=None
        verge_hint=(visible_enabled and (road.status!='ok' or road.conf_parts.get('bilateral',0.)<.75))
        if specialist_needed and (near_review or verge_hint or (turn_eligible and (needs_refinement(road,self.refine_conf)
                or max(reversal_amplitude(road.center_px),reversal_amplitude(road.ref_px))>.04*self.W))):
            turn_attempted=True;turn_started=time.perf_counter()
            turn_prob=protect(specialist.predict(img))
            turn_raw_prob=turn_prob.copy()
            if recovery is not None:
                specialist_context = specialist.surface_context()
                if specialist_context is not None:
                    specialist_context = exclude(specialist_context)
                turn_prob=protect(recovery.refine(turn_prob,specialist_context,img,self.horizon_v,[o.box for o in obstacles]))
            # The B2 trial may already have advanced the original prior objects.
            # A fresh copy of the untouched pre-frame state is required here.
            turn_ex,turn_tr=copy.deepcopy(turn_prior)
            turn_tr.cam=self.cam
            turn_scan=turn_ex.extract(turn_prob,self.horizon_v,boxes,occlusion_mask=occlusion)
            turn_road=turn_tr.update(turn_scan,t)
            if prefer_turn_specialist(road,turn_road,prob,turn_prob,self.cam):
                # Keep baseline width/Kalman history independent. A specialist
                # candidate must not poison future baseline observations.
                scan,road,prob,turn_adopted=turn_scan,turn_road,turn_prob,True
            turn_ms=(time.perf_counter()-turn_started)*1e3
        tm['turn_specialist_attempted']=int(turn_attempted)
        tm['turn_specialist_adopted']=int(turn_adopted)
        tm['turn_specialist_ms']=turn_ms
        tm["ranging_submit"] = range_submit_ms
        tm['near_pavement_recovered_fraction']=0.
        if turn_prob is not None and recovery is not None and recovery.near_enabled:
            repaired=protect(recovery.recover_near(prob,primary_sidewalk,turn_prob,img,self.horizon_v,[o.box for o in obstacles]))
            fraction=recovery.last_near_fraction
            if fraction>0:
                repair_ex,repair_tr=copy.deepcopy(prior)
                repair_tr.cam=self.cam
                repair_scan=repair_ex.extract(repaired,self.horizon_v,boxes,occlusion_mask=occlusion)
                repair_road=repair_tr.update(repair_scan,t)
                if repair_scan.ok:
                    if repair_road.usable:
                        road=repair_road
                    else:
                        road=replace(road,rows_v=repair_scan.rows_v,left_u=repair_scan.left_u,right_u=repair_scan.right_u,
                            left_ok=repair_scan.left_ok,right_ok=repair_scan.right_ok,mid_u=repair_scan.mid_u,row_w=repair_scan.weight,
                            support_mask=repair_scan.mask)
                    road=replace(road,status='low' if road.usable else road.status,confidence=min(road.confidence,.55),
                        conf_parts={**road.conf_parts,'near_pavement_repaired':fraction,
                                    'inferred_fraction':max(.25,road.conf_parts.get('inferred_fraction',0.))})
                else:
                    # Correct pavement remains correct even without enough
                    # visible verges to measure a midpoint. Do not let a failed
                    # row scan resurrect the old false-sidewalk mask/edges.
                    road=RoadGeometry(status='fail',unit=self.cam.unit,
                        reason='路面已修补；当前边界不足，中线暂不输出',support_mask=repair_scan.mask,
                        conf_parts={'near_pavement_repaired':fraction})
                scan,prob=repair_scan,repaired
                tm['near_pavement_recovered_fraction']=fraction
        # 扫描仍能找到远处几行时，extractor 不会自行报失败，但这些行
        # 可能已无法支持中线。让几何失败也能清理过时的路宽，避免出路口
        # 后继续拿入路口前的宽度推算另一侧，产生反向大弯。
        self.road_failures = getattr(self, "road_failures", 0) + 1 if baseline_status == "fail" else 0
        if self.road_failures >= self.extractor.reset_frames:
            self.extractor.reset()
            self.road_failures = 0
        range_elapsed = None
        profile_options = {}
        road_bottom = self.cfg.get('road', {}).get('roi_bottom_ratio', 1.)
        low_support = set()
        paint_only = set()
        moving_patches = set()
        if self.cam.calibrated and (patches or covers or (isinstance(assessor, HazardAssessor)
                                         and assessor.enabled and any(o.cls in HAZARD_CLASSES for o in obstacles))):
            # Freeze same-exposure ranges once. Exclusion from the pavement
            # mask needs current contact evidence before any path uses it.
            range_elapsed = self._range_exposure(obstacles, t, depth_pending, occlusion)
            height = getattr(self.ranger, 'height_m', None)
            early_cam = replace(self.visible_verge.cam, height_m=height) if height else None
            if early_cam is not None and not wiper.active and occlusion is None and isinstance(assessor, HazardAssessor):
                if isinstance(surface, SurfaceEvidence):
                    profile_options['profiles'] = surface.profiles.measure(
                        surface.previous, obstacles, early_cam, speed_mps, t, previous_frame_t, road_bottom)
                stopped = (0. <= speed_mps <= .03 and signal is not None and signal.state == signal.raw_state == 'none'
                           and not signal.unresolved_amber and not signal.distant_stop_candidate)
                low_support = assessor.current_low_support(
                    obstacles, early_cam, t, paint_only=paint_only if stopped else None, **profile_options)
                moving_patches = rolling_patch_support(obstacles, patches, early_cam, assessor, speed_mps)
        # Preserve the objects and their ranges. These IDs affect pavement
        # holes only, and are separately checked before releasing the brakes.
        scraps = low_support | moving_patches | {id(o) for o in obstacles if id(o) in covers and valid_cover_range(o)}
        guidance_obstacles = _guidance_obstacles(
            road, obstacles, self.cam, self.vehicle, selfcal_height, scraps)
        handled=False
        if visible_enabled:
            evidence=primary_road.copy()
            if turn_raw_prob is not None:
                consensus=(primary_paved>.90)&(turn_raw_prob>.85)
                evidence[consensus]=np.maximum(evidence[consensus],turn_raw_prob[consensus])
            # Object bodies are not observed pavement, including when they
            # touch the edge of the view or obscure one verge.
            eh,ew=evidence.shape
            for ob in guidance_obstacles:
                x1,y1,x2,y2=ob.box
                a,c=np.clip([int(x1*ew/self.W)-3,int(x2*ew/self.W)+4],0,ew)
                b,d=np.clip([int(y1*eh/self.H)-3,int(y2*eh/self.H)+4],0,eh)
                evidence[b:d,a:c]=0
            evidence = exclude(evidence)
            road=verge.update(road,motion,primary_paved,evidence,t,
                              [o.box for o in guidance_obstacles]+occluded_boxes)
            handled=verge.handled
            if handled:
                from .perception.approach_path import connect_approach
                road=connect_approach(road,motion,verge.cam,evidence,self.cfg)
                if (road.usable and road.ref_px is not None and not road.conf_parts.get('approach_connector')
                        and np.max(road.ref_px[:,1])<.80*self.H):
                    road=replace(road,reason=road.reason+'；近车段依据不足，仅显示远处可见参考段',
                        conf_parts={**road.conf_parts,'near_approach_unavailable':1.})
                prob=evidence
                scan=replace(scan,mask=(evidence>=self.cfg['segmentation']['prob_threshold']).astype(np.uint8))
                tm['visible_verge_geometry']=int(road.conf_parts.get('visible_verge',0))
                tm['paired_visible_geometry']=int(road.conf_parts.get('paired_visible',0))
        if not handled:
            if getattr(self,"turn_path",None):
                road = self.turn_path.update(road,motion,transform,prob,t)
                tm["motion_guided_path"] = int(road.conf_parts.get("motion_guided",0))
            if getattr(self,"path_filter",None):road = self.path_filter.update(road,tracking_transform,t)
            if getattr(self,"turn_guard",None):
                road = self.turn_guard.update(road,motion,prob,t)
                tm["turn_geometry_constrained"] = int(road.conf_parts.get("turn_constrained",0))
        t3 = time.perf_counter()
        if wiper.active:
            road = replace(road, status="low" if road.usable else road.status,
                           confidence=min(road.confidence, .55),
                           reason=road.reason+"；雨刷区域不作为当前道路观测",
                           conf_parts={**road.conf_parts, "wiper_coverage": wiper.coverage,
                                       "wiper_inferred_fraction": self.wiper_support.inferred_fraction})
        corridor = None
        if road.path_model=='polyline' and road.usable:
            from .perception.visible_verge import prepare_parametric_corridor
            road,corridor=prepare_parametric_corridor(road,self.cam,self.cfg,self.vehicle)
        elif visible_enabled and road.usable:
            from .perception.obstacles import prepare_polynomial_corridor
            road,corridor=prepare_polynomial_corridor(road,self.cam,self.cfg,self.vehicle)
        # Other cases need no additional projection. The motion predictor
        # constructs the obstacle corridor after these geometry adjustments.
        guidance_obstacles = _guidance_obstacles(
            road, obstacles, self.cam, self.vehicle, selfcal_height, scraps)
        steer = self.steer.update(road, speed_mps, t)
        use_motion_direction(steer,road,motion)
        self.previous_road_prob = prob.copy()
        self.wiper_support.commit(exclude(prob), t, wiper.active)
        self.prev_straight = (road.status == "ok" and road.coef is not None
                              and abs(steer.road_heading_deg) < self.dyn_straight
                              and abs(math.degrees(math.atan(road.coef[1]))) < self.dyn_straight)
        # Use current semantic pavement and true visible verges for the road
        # preview and road guidance. Timed motion remains an independent output.
        preview_started = time.perf_counter()
        preview_evidence = prob.copy()
        preview_paved = primary_paved.copy()
        preview_evidence = exclude(preview_evidence)
        preview_paved = exclude(preview_paved)
        # A brief segmentation disagreement can erase a locked lane for
        # three frames. Only recheck during an existing straight approach,
        # before occupancy masking. Never use this to initiate a restart.
        lane_model = getattr(self, "marked_lane", None)
        if (self.refiner is not None and not adopted and not turn_adopted
                and self.cam.calibrated and not wiper.active and occlusion is None and not obstacles
                and lane_model is not None and lane_model.locked and lane_model.straight_entry
                and not lane_model.crossing and not lane_model.boundary_hold
                and .8 < speed_mps <= 3. and signal is not None and not signal.turning
                and signal.state == signal.raw_state and signal.state in ("red", "yellow", "green")
                and signal.observation_age_s == 0.):
            checked = _review_near_pavement(preview_evidence, lambda: self._refiner_predict(img, pending_review))
            tm["near_review_changed"] = int(checked is not preview_evidence)
            preview_evidence = checked
        del pending_review
        lane_pixels = preview_evidence.copy() if obstacles else None
        ph, pw = preview_evidence.shape
        for ob in guidance_obstacles:
            x1, y1, x2, y2 = ob.box
            a, c = np.clip([int(x1 * pw / self.W) - 3, int(x2 * pw / self.W) + 4], 0, pw)
            b, d = np.clip([int(y1 * ph / self.H) - 3, int(y2 * ph / self.H) + 4], 0, ph)
            preview_evidence[b:d, a:c] = 0
            preview_paved[b:d, a:c] = 0
        preview_camera = self.visible_verge.cam
        preview_geometry = preview_road(road, motion, preview_paved, preview_evidence, preview_camera, self.cfg,
                                        excluded_boxes=[ob.box for ob in guidance_obstacles]+occluded_boxes)
        tm['preview_fit'] = (time.perf_counter() - preview_started) * 1e3
        road_turn = self.road_preview.update(preview_geometry, t, speed_mps)
        tm["road_preview"] = (time.perf_counter() - preview_started) * 1e3
        tm["road_preview_verge"] = int(preview_geometry.conf_parts.get("preview_only", 0))
        prediction, predicted_corridor = self.predictor.predict(
            motion, speed_mps, speed_source, t_s=t, wiper_active=wiper.active,
            speed_observation_key=speed_key)
        if predicted_corridor is not None:
            corridor = predicted_corridor
        guidance_started = time.perf_counter()
        preview_guidance_road, preview_guidance_occlusion = _guidance_road_and_occlusion(
            preview_geometry, preview_evidence, occlusion, obstacles, self.W, self.H,
            projection=preview_camera, vehicle=self.vehicle, selfcal_height=selfcal_height, scraps=scraps)
        primary_guidance_road, primary_guidance_occlusion = _guidance_road_and_occlusion(
            road, exclude(prob), occlusion, obstacles, self.W, self.H,
            blocking=guidance_obstacles)
        # A preview that added no geometry can still have different object
        # holes. Require the final support pixels to match before sharing.
        if (preview_geometry is road and np.array_equal(preview_guidance_road.support_mask,
                                                        primary_guidance_road.support_mask)):
            preview_guidance_road = primary_guidance_road
        guidance_transform = _frame_ground_transform(
            transform, motion.observation_dt_s, previous_frame_t, t)
        # Crawling and short stops keep the corridor (whole-km/h readout, hairpins, three-point turns).
        guidance_speed = self.crawl_gate.update(speed_mps, t)
        preview_guidance, primary_guidance = visible_guidance_pair(
            self.road_guidance, self.road_guidance_primary, preview_guidance_road, primary_guidance_road,
            t, guidance_speed, guidance_transform, preview_guidance_occlusion, primary_guidance_occlusion)
        paired_support = (preview_guidance.verge_evidence is not None and paired_over_connector(
            road, primary_guidance, preview_guidance, self.road_guidance_primary, self.road_guidance,
            t, reference_fraction_from_left(self.cfg)))
        guidance = self.guidance_selector.update(primary_guidance, preview_guidance, t, paired_support=paired_support)
        visible_road = guidance
        preview_mask = (preview_evidence >= .5).astype(np.uint8)
        supported_motion = self.pavement_motion_guidance.update(prediction, t, preview_mask, speed_mps)
        guidance = self.guidance_source_selector.update(guidance, supported_motion, self.cfg, t)
        markings = getattr(self, "marked_lane", None)
        marked = None
        if markings is not None:
            # Elevated dark structures can trigger the blade detector. Keep its
            # mask, but interrupt lane samples only when it obscures the road.
            blocked = wiper.active and (occlusion is None or
                                        np.any(occlusion[max(0, int(self.horizon_v)):]))
            # Confirm the lane and obstacle height on the same exposures.
            # Keep all obstacle holes for the actual guidance and anchor checks.
            paint_evidence = _paint_observation(preview_evidence, segmented[0], obstacles, paint_only, self.W, self.H)
            marked = markings.update(img, paint_evidence, t, speed_mps, blocked,
                                     road_pixels=lane_pixels, obstacles=obstacles,
                                     crossing_signal=signal)
        contacts, verified_mask = {}, None
        if marked is not None and marked.valid:
            if markings.separated:
                contacts, verified_mask = markings.verified_corners(img, lane_pixels, obstacles)
            # Join only geometry supported by both bands and this frame's clear pavement.
            guidance = extend_painted_guidance(
                guidance, marked, preview_camera, preview_mask,
                float(self.vehicle.get("width_m", self.cfg["road_guidance"].get("width_m", 1.8))))
        # Select on the original road class, before any object holes or
        # sidewalk repairs can turn a wide road into an apparent fork.
        roaming = getattr(self, 'roaming', None)
        branch = None
        range_offset = float(getattr(self.ranger, "offset", None) or 0.)
        if roaming is not None:
            branch = roaming.update(primary_road, t, speed_mps, signal=signal, obstacles=obstacles,
                                    marked=marked, lane=markings.lane,
                                    image=img, offset_m=range_offset,
                                    unmarked_fork=markings.unmarked_fork,
                                    verified_mask=verified_mask,
                                    blocked=wiper.active or markings.boundary_hold or bool(occluded_boxes))
            if branch is not None:
                guidance = branch
        guidance = self.guidance_range.update(guidance, t)
        # Determine occupancy before cutting the displayed corridor. An object
        # which cuts the band must remain a hazard after that band is shortened.
        assign_zones(obstacles, corridor, self.horizon_v, self.H, self.zone_mid,
                     self.zone_near, self.cam, parametric=True)
        approaching = approaching_in_path(approaching_boxes, corridor, self.horizon_v, self.H, self.zone_mid)
        planned_guidance = guidance
        anchor_boxes = _anchor_obstacles(obstacles, guidance, corridor, markings, marked,
                                         img, lane_pixels, scraps, contacts)
        anchor_mask = preview_mask.copy()
        if (verified_mask is not None and guidance.valid and guidance.source == 'painted_lane'
                and not any(ob.in_corridor and id(ob) in contacts for ob in obstacles)):
            # Only the checked straight band can use these original road pixels.
            # New paths and the motion estimator retain the complete exclusions.
            anchor_mask[verified_mask] = lane_pixels[verified_mask] >= .5
        if (marked is not None and marked.valid and guidance.valid and guidance.source == 'painted_lane'
                and 0. <= speed_mps <= self.anchored_guidance.restart_speed
                and obstacles and not wiper.active and not occluded_boxes):
            # The anchored band can extend just beyond the paint at the bonnet.
            # Recheck those corners only for the current near-pavement test.
            markings.anchor_corners(img, lane_pixels, obstacles, anchor_mask)
        guidance = self.anchored_guidance.update(
            guidance, prediction, t, anchor_mask, guidance_speed, boxes=anchor_boxes)
        if branch is not None and (not branch.valid or not roaming.supports(guidance)):
            # A clipped band or motion fallback cannot inherit the choice.
            guidance = roaming._wait()
            corridor = None
        if getattr(markings, "boundary_hold", False) and marked is not None:
            # Retain the invalid paint observation through the steering and
            # advisory gates. A motion-only projection cannot disprove it.
            guidance = marked
            corridor = None
        tm['guidance'] = (time.perf_counter() - guidance_started) * 1e3
        outside_lane = set()
        if range_elapsed is None:
            range_elapsed = self._range_exposure(obstacles, t, depth_pending, occlusion)
        tm["ranging"] = range_submit_ms + range_elapsed
        for ob in obstacles:
            ob.lane_outside = False
            ob.edge_flank = bool(not ob.in_corridor and
                                 _side_vehicle_outside_guidance(ob, road, self.cam, self.vehicle, selfcal_height))
        # Stop-target filtering may use a current flank separation while the
        # whole guidance fit is temporarily invalid.  Keep this result local
        # to the stop detector so it cannot relax steering or motion gates.
        current_outside = set()
        if (markings is not None and marked is not None and lane_pixels is not None
                and markings.lane is not None and markings.lane.valid
                and markings.times and markings.times[-1] == t):
            current_outside = markings.beside_approach(img, lane_pixels, obstacles)
        if (markings is not None
                and marked is not None and marked.valid):
            # Use the same pavement-checked lane used for guidance to label a
            # confirmed flank.  This label is consumed by the no-corridor
            # emergency fallback below.  It does not relax the normal
            # in-corridor obstacle checks for a lead vehicle.  Range updates
            # must happen first because beside_approach only trusts measured
            # contact points.
            outside_lane = current_outside
            for ob in obstacles:
                ob.lane_outside = not ob.in_corridor and id(ob) in outside_lane
            outside_lane = {id(ob) for ob in obstacles if ob.lane_outside}
        elif current_outside:
            outside_lane = {id(ob) for ob in obstacles
                            if not ob.in_corridor and id(ob) in current_outside}
        elif marked is not None and not wiper.active and occlusion is None:
            # During lane reacquisition a receding, clipped side surface can
            # look like a stationary queue. Keep the original occupancy and
            # steering veto, and only classify a measured outward movement.
            departing = markings.departing_flanks(img, primary_road, obstacles, t, speed_mps, prediction)
            if not guidance.valid:
                for ob in obstacles:
                    if id(ob) in departing:
                        ob.edge_flank = True
        # Same bumper origin for paint and obstacles. A calibrated ground
        # projection of paint already gives metres, independently of obstacle scale.
        height = getattr(self.ranger, "height_m", None)
        stop_cam = replace(self.visible_verge.cam, height_m=height) if height else None
        range_scale = float(getattr(self.ranger, "reference_scale", 1.) or 1.)
        if signal is not None:
            signal_start = time.perf_counter()
            stop_options = {}
            if marked is not None and signal.state in ("red", "yellow"):
                if outside_lane:
                    stop_options["outside_lane"] = outside_lane
                if marked.valid:
                    if (not blocked and not signal.turning and not wiper.active and occlusion is None
                            and signal.state == signal.raw_state and signal.observation_age_s == 0.
                            and hasattr(markings, "distant_queue_flanks")):
                        # Placement only. Leave the occupied corridor, obstacle
                        # flags, emergency brake and steering checks untouched.
                        separated = markings.distant_queue_flanks(img, lane_pixels, obstacles, t)
                        if separated:
                            stop_options["outside_lane"] = set(outside_lane or ()) | separated
                    if markings.approach.current is not None:
                        stop_options["visual_stop"] = markings.approach.current
                        stop_options["visual_camera"] = markings.camera
                elif (0. <= speed_mps < .1 and markings.separated and markings.times
                      and markings.times[-1] == t):
                    # After a gap the steering fit needs three samples again.
                    # At rest the current verified paint can still distinguish
                    # a side car for stop placement. Do not grant approach,
                    # alter occupancy or suppress the emergency fallback.
                    stop_options["outside_lane"] = markings.separated.intersection(
                        markings.beside_approach(img, lane_pixels, obstacles))
                elif (not signal.turning and not blocked and lane_pixels is not None
                      and hasattr(markings, "queue_flanks") and not markings.times):
                    # The full lane may be blocked by another object. Keep
                    # all motion vetoes, and only refine the queue label.
                    stop_options["outside_lane"] = markings.queue_flanks(img, lane_pixels, obstacles)
            lights.locate_stop(signal, img, stop_cam, obstacles, t, self.vehicle_cls,
                               offset_m=range_offset, scale=range_scale, road_mask=scan.mask, **stop_options)
            if (marked is not None and not signal.stop_measured and signal.stop is not None
                    and signal.stop.kind in ("none", "lead_vehicle") and "visual_stop" not in stop_options
                    and not wiper.active and occlusion is None and previous_frame_t is not None
                    and 0. < t-previous_frame_t <= .4 and 0. <= speed_mps <= .03
                    and (getattr(markings, "crossing", False) or getattr(markings, "lane", None) is not None)
                    and markings.straight_entry
                    and markings.locked and not markings.boundary_hold):
                # A dash can end before entry. Verify the other edge and both
                # lamps, without restoring the steering fit or authorizing motion.
                from .planning.visual_stop import stationary_bar
                bar = stationary_bar(img, markings.camera, range_offset, signal, speed_mps,
                                     entry_lane=None if markings.crossing else markings.lane)
                if bar is not None:
                    signal.stop = bar
            tm["signal"] += (time.perf_counter()-signal_start)*1e3
        approved_covers = set()
        bypass = None
        finder = getattr(self, "bypass", None)
        if (finder is not None and finder.enabled) or (assessor is not None and assessor.enabled):
            bypass_start = time.perf_counter()
            # The thresholded road probability, not the ego-connected component: the latter flips from
            # frame to frame while standing behind a vehicle.
            free_road = exclude(prob.copy()) >= float(self.cfg["segmentation"]["prob_threshold"])
            if finder is not None and finder.enabled:
                bypass = finder.update(obstacles, free_road, stop_cam, t, offset_m=range_offset, scale=range_scale)
            if assessor is not None and assessor.enabled:
                spaces = assessor.update(obstacles, free_road, stop_cam, t, offset_m=range_offset, scale=range_scale,
                                         **profile_options)
                lids = set()
                for ob in obstacles:
                    if id(ob) in covers and ob.clear_kind and valid_cover_range(ob):
                        ob.clear_kind, ob.clear_note = 'low', '连续画面与路面闭合井盖特征一致'
                        ob.pass_side, ob.pass_width_m = '', math.nan
                        lids.add(ob.track_id)
                        approved_covers.add(id(ob))
                if lids:
                    spaces = [space for space in spaces if space.track_id not in lids]
                    if bypass and bypass.track_id in lids:
                        bypass = None
                nearest = {o.track_id: o.distance_m for o in obstacles if o.in_corridor}
                spaces = sorted((s for s in spaces if s.track_id in nearest), key=lambda s: nearest[s.track_id])
                if spaces and (bypass is None or not bypass.confirmed):
                    bypass = spaces[0]
            tm["bypass"] = (time.perf_counter()-bypass_start)*1e3
        confirmed_low = {id(ob) for ob in obstacles if confirmed_low_profile(ob)} if low_support or patches else set()
        if surface is not None:
            surface.retain(obstacles, {key: match for key, match in (patches | covers).items()
                                       if key in confirmed_low or key in approved_covers})
        surface_hold = ''
        if set(covers) - approved_covers:
            conflict = any(id(ob) in covers and ob.distance_conflict for ob in obstacles)
            surface_hold = '疑似井盖的测距结果冲突，停车等待复核' if conflict else '井盖测距或通行条件待当前画面确认'
        # A moving footprint is a pavement observation, never a clearance
        # vote. Preserve the occupied corridor, full range, advisory and
        # the independent post-brake check. A classification change vetoes it.
        pending_patches = moving_patches - confirmed_low
        if pending_patches:
            from .perception.surface_evidence import moving_patches_outside_path
            if any(id(ob) in moving_patches and (ob.zone == 'truncated' or not valid_cover_range(ob)
                   or ob.clear_kind not in ('low', 'pending')) for ob in obstacles):
                surface_hold = surface_hold or '路面目标的占道或高度待当前画面重新确认'
            if (surface_hold or branch is not None or not moving_patches_outside_path(
                    pending_patches, obstacles, t, markings, marked, prediction,
                    predicted_corridor, planned_guidance, guidance)):
                guidance = replace(guidance, restart_path_blocked=True, restart_path_verified=False)
        near_field = getattr(self, 'near_field', None)
        braking_speed = None
        if near_field is not None:
            approaching = near_field.easing_off(approaching, t, speed_mps)
            if near_field.update(obstacles, stop_cam, road_bottom, speed_mps, t,
                                 motion=motion, speed_key=speed_key, image=img, pavement=primary_paved,
                                 reaction=self.fsm.reaction, decel=self.fsm.decel,
                                 covers=approved_covers, clear=not wiper.active and occlusion is None):
                surface_hold = surface_hold or ('近处障碍物进入视野盲区，停车等待复核或人工接管'
                                                if near_field.hidden else '前方障碍物未确认可通行，停车等待复核')
                guidance = replace(guidance, restart_path_blocked=True, restart_path_verified=False)
            if self.cfg.get('obstacles', {}).get('hazards', {}).get('enabled'):
                road_limit = visible_braking_speed(stop_cam, self.horizon_v, self.zone_mid, road_bottom,
                                                   self.fsm.reaction, self.fsm.decel)
                braking_speed = min((v for v in (road_limit, near_field.contact_limit_mps) if v is not None),
                                    default=None)
        opening = ""
        route_note = guidance.reason if branch is not None and guidance.valid else ''
        if getattr(self, "side_opening", None):
            opening_mask = getattr(primary_guidance_road, "support_mask", None)
            if opening_mask is None:
                opening_mask = scan.mask
            # The detector distinguishes measured bends from motion-only
            # projections and owns the three clear frames after a real stop.
            evidence = marked if marked is not None and marked.valid and guidance.valid else guidance
            # times is updated only after the projected lane on this
            # exposure passed the pavement and obstruction checks.
            reacquiring = None
            if (not guidance.valid and marked is not None and markings.locked
                    and markings.times and markings.times[-1] == t):
                reacquiring = (markings.lane, speed_mps)
            opening = self.side_opening.update(
                opening_mask, self.horizon_v / self.H, t, evidence,
                obstacles=obstacles, width=self.W, height=self.H,
                lane=markings.lane if markings is not None and evidence is marked else None,
                image=img if not wiper.active else None,
                camera=markings.camera if marked is not None else None,
                signal=signal, reacquiring=reacquiring,
                visible=visible_road if guidance.valid and guidance.vehicle_anchored else None)
            approaching_line = (opening and roaming and roaming.can_approach(signal, guidance, speed_mps, self.fsm))
            divided = (roaming and roaming.divided_lane(
                opening, t, speed_mps, img if not wiper.active else None, markings, marked,
                guidance, signal, obstacles))
            if opening and (route_note or approaching_line or divided
                            or (roaming and roaming.through and roaming.supports(guidance))):
                # This frame has a separately verified route. Keep the
                # detector latched so a lost path immediately vetoes motion.
                route_note = route_note or (f'{opening}侧有开口，沿本车道减速接近停止线' if approaching_line
                                            else f'{opening}侧有开口，本车道连续，减速通过')
                guidance = replace(guidance, reason=route_note)
                opening = ''
            if opening:
                guidance = replace(guidance, valid=False, polygon_px=None, reason=f"疑似{opening}侧路口，路径待确认")
                corridor = None
        adv, guidance, steering_wheel_turn = self._plan_camera_motion(
            road, guidance, primary_guidance, preview_guidance, motion, obstacles, speed_mps, speed_source, speed_key, t,
            signal=signal, marked=marked, markings=markings, opening=opening, route_note=route_note,
            low_candidates=low_support | {id(ob) for ob in obstacles if id(ob) in paint_only and ob.in_corridor},
            prediction=prediction, surface_hold=surface_hold,
            approved_covers=approved_covers, approaching=approaching, braking_speed=braking_speed,
            passing_low=bool(near_field is not None and near_field.passage.remaining_m))
        wording = getattr(self, "turn_wording", None)
        if wording is not None and steering_wheel_turn is not None:
            grade = wording.update(steering_wheel_turn.angle_deg, t, steering_wheel_turn.valid)
            if grade:
                steering_wheel_turn = replace(steering_wheel_turn, grade=grade)
        if getattr(self, "corridor_display", None) is not None:
            guidance = self.corridor_display.update(guidance, t, speed_mps)
        tipper = getattr(self, "driving_tip", None)
        if tipper is not None and tipper.enabled:
            tip = tipper.update(adv, steering_wheel_turn, t)
            adv = replace(adv, tip=tip.headline, tip_detail=tip.detail, tip_level=tip.level)
        t4 = time.perf_counter()
        # Work time of this frame: the image-only part (possibly done ahead of
        # time on another thread) plus everything from segmentation readback on.
        tm.update(detect=detect_ms, segment=segment_ms + (t2 - t1) * 1e3,
                  road=(t3 - t2) * 1e3, plan=(t4 - t3) * 1e3,
                  pipeline=detect_ms + segment_ms + (t4 - t1) * 1e3,
                  refinement_attempted=int(refined), refinement_adopted=int(adopted))
        tm["refinement"] = refine_ms
        # 内部几何可补全被车辆遮住的路面；显示层仍明确保留车辆遮挡，不把车身涂成可行驶区域。
        display_mask = scan.mask.copy() if scan.mask is not None else None
        if display_mask is not None:
            mh, mw = display_mask.shape
            hidden = resized_mask(occlusion, display_mask.shape)
            stabilizer = getattr(self, "mask_display", None)
            if stabilizer is not None and stabilizer.enabled:
                # Shown mask only: a wiper sweep or one bad frame no longer blinks.
                display_mask = stabilizer.update(display_mask, t, hidden)
            elif hidden is not None:
                display_mask[hidden] = 0
            for x1, y1, x2, y2 in boxes:
                a, c = np.clip([math.floor(x1 * mw / self.W), math.ceil(x2 * mw / self.W)], 0, mw)
                b, d = np.clip([math.floor(y1 * mh / self.H), math.ceil(y2 * mh / self.H)], 0, mh)
                display_mask[b:d, a:c] = 0
        elif getattr(self, "mask_display", None) is not None:
            self.mask_display.reset()

        if getattr(self, "center_display", None) is not None:
            road = replace(road, display_center_px=self.center_display.update(road, t, self.W, self.H, scan.mask))

        if marked is not None and marked.valid:
            road = replace(road, display_center_px=markings.center_px if guidance.valid else None)
        return FrameResult(idx, t, road, steer, obstacles, adv, tm, display_mask, corridor, self.cam.calibrated,
                           horizon_v=self.horizon_v,motion=motion,prediction=prediction,road_turn=road_turn,
                           steering_wheel_turn=steering_wheel_turn, wiper_mask=occlusion,
                           wiper_active=wiper.active, wiper_coverage=wiper.coverage,
                           wiper_confidence=wiper.confidence, wiper_note=wiper.note,
                           road_guidance=guidance, signal=signal, bypass=bypass,
                           lane_estimate=markings.lane if markings else None)

    def _plan_camera_motion(self, road, guidance, primary_guidance, preview_guidance, motion, obstacles,
                            speed_mps, speed_source, speed_key, t, *, signal, marked,
                            markings, opening, route_note, low_candidates, prediction, surface_hold="",
                            approved_covers=(), approaching=False, braking_speed=None, passing_low=False):
        """One behavior/steering transition before display filters, for every input."""
        control_signal = signal
        if (marked is not None and marked.valid
                and signal is not None and signal.state == "yellow" and markings.crossing
                and markings.yellow_at is not None and 0 <= t-markings.yellow_at <= 4.):
            # Retain the actual colour in the UI. The stop line was crossed
            # on green and the current corridor was checked on this frame.
            signal.note = "黄灯，已在绿灯时通过斑马线，驶离路口"
            control_signal = None
        adv = self.fsm.update(road, obstacles, t, self.cam.calibrated, signal=control_signal, speed_mps=speed_mps,
                              opening=opening,
                              # A current, vehicle-anchored corridor remains
                              # a spatial safety reference while crawling or
                              # stopped.  Do not route every low-speed frame
                              # through the no-corridor distance fallback. A
                              # central object is still handled by the normal
                              # in-corridor obstacle rule above, while a
                              # passing flank cannot become a straight-ahead
                              # blocker solely because speed reached zero.
                              corridor_available=bool(guidance is not None and guidance.valid
                                                      and guidance.vehicle_anchored
                                                      and guidance.polygon_ground is not None),
                              # Road evidence of its own: the band was checked on this frame's pavement.
                              corridor_verified=bool(guidance is not None and guidance.valid
                                                     and not guidance.pavement_unverified
                                                     and not guidance.observation_age_s > 0.),
                              yaw_rate_deg_s=motion.yaw_rate_deg_s if motion.valid else math.nan)
        if low_candidates:
            # Never let previous-frame geometry authorize a restart. A lost
            # measurement, new obstruction or a changed cluster vetoes motion.
            current = {id(ob) for ob in obstacles if confirmed_low_profile(ob)}
            if not low_candidates.issubset(current):
                surface_hold = surface_hold or '低矮障碍物待当前画面重新确认'
        if (self.steering_wheel.sensor_configured
                or self.cfg.get("steering_wheel", {}).get("mode", "corridor") == "kinematic"):
            steering_wheel_turn = self.steering_wheel.update(
                motion, t, speed_mps, speed_source, speed_observation_key=speed_key)
        else:
            if (guidance.verge_evidence is not None and guidance.verge_evidence is preview_guidance.verge_evidence
                    and road.status == "ok" and self.corridor_steering.single_verge_evidence_score):
                guidance = with_primary_check(guidance, primary_guidance, self.road_guidance_primary,
                                              self.road_guidance, t)
            if adv.state == "LOST" and guidance.verge_evidence is not None:
                # A measured local width is not evidence that the lost road was reacquired.
                # The FSM is already final; this annotation never feeds back into planning.
                guidance = replace(guidance, verge_evidence=replace(guidance.verge_evidence, primary_lost=True))
            steering_wheel_turn = self.corridor_steering.update(prediction, t, guidance)
            if opening:
                steering_wheel_turn = VehicleTurn(source="steering_wheel_corridor", status="side_opening",
                                                  note=f"疑似{opening}侧路口")
        adv = camera_decision(
            adv, guidance, steering_wheel_turn, opening=opening, route_note=route_note,
            approaching=approaching, visible_braking_speed_mps=braking_speed, passing_low=passing_low,
            occupied_near_path=any(ob.in_corridor and ob.zone in ('near', 'truncated')
                                   and ob.cls in HAZARD_CLASSES and id(ob) not in approved_covers
                                   and not confirmed_low_profile(ob) for ob in obstacles),
            crosswalk=bool(getattr(markings, 'crosswalk', False)), unverified_surface=surface_hold,
            signal_pending=bool(getattr(self.fsm, 'start_signal_pending', False)),
            waiting_for_green=bool(getattr(self.fsm, 'waiting_for_green', False)))
        return adv, guidance, steering_wheel_turn
