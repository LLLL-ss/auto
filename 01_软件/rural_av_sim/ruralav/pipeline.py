"""单帧处理流水线：分割 → 路面边界 → 中线拟合与平滑 → 转向参考 → 障碍物 → 行为建议。"""
from __future__ import annotations

import logging
import copy
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataclasses import replace

import numpy as np

from .config import apply_camera_profile, resolve_device
from .geometry.calibration import build_camera, load_calibration, vehicle_params
from .geometry.horizon import load_or_estimate
from .perception.centerline import CenterlineTracker
from .perception.obstacles import ObstacleDetector, assign_zones, build_corridor
from .perception.person_review import PersonSemanticReview
from .perception.ranging import ObstacleRanger
from .perception.metric_depth import build_metric_depth
from .perception.road_extract import RoadExtractor
from .perception.segmentation import build_segmenter, build_refiner, build_turn_specialist
from .perception.quality import prefer_refinement, needs_refinement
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
from .perception.preview_verge import preview_road
from .perception.wiper import WiperOcclusion
from .perception.traffic_light import TrafficLightRecognizer, split_lights
from .perception.passing import BypassFinder, HazardAssessor
from .perception.occlusion_support import OcclusionSupport, mask_boxes, mark_obstacles, resized_mask
from .planning.advisory import AdvisoryFSM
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
from .planning.road_guidance import VisibleRoadGuidance, PavementSupportedMotionGuidance, CrawlSpeedGate
from .planning.guidance_selection import RoadGuidanceSelector, RoadMotionGuidanceSelector, GuidanceRangeFilter
from .planning.anchored_guidance import VehicleAnchoredGuidance
from .selfcalib.store import load_selfcal
from .speed import SpeedSource
from .types import FrameResult,RoadGeometry
from .types import VisualMotion

log = logging.getLogger(__name__)
# Current-frame CPU flow can run while the GPU processes this same frame.
# One shared pool bounds thread creation when multiple videos are opened.
_MOTION_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="visual-motion")


# One function, whether the measurement runs on this process's motion thread or in the front-end process.
_timed_motion = front_motion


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


def _guidance_road_and_occlusion(road, evidence, occlusion, obstacles, width, height):
    """Known object holes remain forbidden even where a blade overlaps them."""
    support = np.asarray(road.support_mask)
    support = (evidence >= .5).astype(np.uint8) if support.ndim != 2 or not support.size else support.copy()
    allowed = None if occlusion is None else occlusion.copy()
    h, w = support.shape
    for obstacle in obstacles:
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
        self.speed = SpeedSource(self.cfg, video_path)
        self.local_camera = None
        if self.cfg.get('vehicle', {}).get('carla_local_lane') and self.cfg.get('live', {}).get('active'):
            from .perception.local_lane import LaneCamera
            self.local_camera = LaneCamera()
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
        self.guidance_selector = RoadGuidanceSelector()
        self.guidance_source_selector = RoadMotionGuidanceSelector()
        self.guidance_range = GuidanceRangeFilter(self.cfg, height)
        self.pavement_motion_guidance = PavementSupportedMotionGuidance(self.cfg, self.cam, self.selfcal, self.vehicle, stabilize_extent=False)
        # Road branches may project with the stable verge camera while the motion
        # branch uses the live camera; the anchor stage matches the source polygon.
        self.anchored_guidance = VehicleAnchoredGuidance(
            self.cfg, [self.cam, getattr(self.visible_verge, "cam", None)], self.selfcal, self.vehicle)
        o = self.cfg["obstacles"]
        self.detector = ObstacleDetector(self.cfg, self.device) if o["enabled"] else None
        from .perception.hazards import build_hazard_detector
        self.hazards = build_hazard_detector(self.cfg, self.device)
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
            "traffic_lights": ({"source": "general detector class 'traffic light' + lamp colour/shape in the box",
                                "decision": "for going straight; multi-frame confirmation",
                                "stop_position": "lead vehicle, stop line or crosswalk in the band straight ahead; estimated",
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
                "corridor_origin_assumption": "camera ground origin approximates vehicle tracking origin; no measured extrinsic lever arm",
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
        self._drain_front()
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
        self.guidance_selector.reset()
        self.guidance_source_selector.reset()
        self.guidance_range.reset()
        self.pavement_motion_guidance.reset()
        self.anchored_guidance.reset()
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
        self.road_failures = 0
        self.prev_straight = False
        self._set_horizon(self.v0)

    def _front_detect(self, img, t):
        return front_detect(self.wiper, self.detector, img, t, getattr(self, "hazards", None))

    def _front_segment(self, img, obstacles):
        return front_segment(self.segmenter, img, obstacles, self.person_review.enabled,
                             getattr(self, "surface_recovery", None) is not None)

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
            self._front_jobs[idx] = remote.submit(img, t)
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
        remote, self._remote = getattr(self, "_remote", None), None
        self._front_jobs = {}
        if remote is not None:
            remote.close()

    def _refiner_predict(self, img):
        """The larger model's road probability for this frame, computed at most once per frame."""
        if getattr(self, "_refined_frame", None) is None:
            self._refined_frame = self.refiner.collect(self.refiner.submit(img))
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

    def _lane_frame(self, idx, t, img, prob, obstacles, signal, wiper, occlusion, tm):
        """Use one measured corridor for both steering and obstacle checks on the local simulator."""
        from .planning.local_cruise import guidance_for, refine_lane_contacts, REASONS
        from .carla_road_cover import review_road_covers
        from .types import PredictionOutput, SteeringOutput

        started = time.perf_counter()
        lane = self.local_camera.estimate(img)
        speed, source = self.speed.observed_at(t)
        guidance = guidance_for(lane, speed) if lane.valid else None
        mask = (prob >= self.cfg['segmentation']['prob_threshold']).astype(np.uint8)
        for ob in obstacles:
            x1, y1, x2, y2 = ob.box
            h, w = mask.shape
            mask[max(0, int(y1*h/self.H)):math.ceil(y2*h/self.H),
                 max(0, int(x1*w/self.W)):math.ceil(x2*w/self.W)] = 0
        road = RoadGeometry(status='ok' if lane.valid else 'fail', unit='m',
                            confidence=guidance.confidence if guidance else 0.,
                            reason=REASONS.get(lane.reason, '本车道相机跟线'),
                            coef=-np.array([lane.offset_m, lane.slope, lane.quadratic]) if lane.valid else None,
                            x_near=2.25, x_far=lane.extent_m, width=3.5, support_mask=mask)
        tm['road'] = (time.perf_counter() - started) * 1000.
        planned = time.perf_counter()
        corridor = guidance.polygon_px if guidance else None
        assign_zones(obstacles, corridor, self.horizon_v, self.H, self.zone_mid, self.zone_near, self.cam)
        self.ranger.update(obstacles, t)
        refine_lane_contacts(img, lane, obstacles)
        review_road_covers(img, obstacles, self.cam, local_lane=True)
        if signal is not None:
            self.lights.locate_stop(signal, img, self.cam, obstacles, t, self.vehicle_cls,
                                    offset_m=self.ranger.offset, scale=1., road_mask=mask)
        advice = self.fsm.update(road, obstacles, t, self.cam.calibrated, signal=signal, speed_mps=speed,
                                 corridor_available=lane.valid and speed > self.fsm.moving)
        prediction = PredictionOutput(raw_speed_mps=speed, speed_mps=speed, speed_source=source,
                                      reason='无导航模式使用本车道预瞄')
        tm['plan'] = (time.perf_counter() - planned) * 1000.
        tm['pipeline'] = sum(tm[key] for key in ('detect', 'segment', 'road', 'plan'))
        self.last_t = t
        return FrameResult(idx, t, road, SteeringOutput(), obstacles, advice, tm, mask,
                           calibrated=self.cam.calibrated, horizon_v=self.horizon_v, prediction=prediction,
                           wiper_active=wiper.active, wiper_mask=occlusion, signal=signal, lane_estimate=lane,
                           road_guidance=guidance)

    def process(self, idx: int, t: float, img: np.ndarray, lookahead=None) -> FrameResult:
        """Process one frame. `lookahead` = (idx+1, time, image) of the next frame, if the
        caller has already decoded it: its image-only work then runs on another
        thread while this frame is finished. Results do not depend on it."""
        if self.last_idx is not None and idx != self.last_idx + 1:
            self.reset()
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
        if front is None:
            wiper, occlusion, obstacles, wiper_ms, detect_ms = self._front_detect(img, t)
        else:
            (wiper, occlusion, obstacles, wiper_ms, detect_ms), segmented, motion_ahead = front
        placeable = _placeable(obstacles)
        if placeable is not obstacles:
            tm["boxes_dropped"] = len(obstacles)-len(placeable)
            if not getattr(self, "_boxes_dropped_reported", False):
                self._boxes_dropped_reported = True
                log.warning("第 %d 帧有 %d 个目标框的坐标不是有限数值，已忽略（此后不再逐帧提示）", idx, tm["boxes_dropped"])
        # Light housings come from the detector's forward pass but are not obstacles.
        obstacles, light_boxes = split_lights(placeable)
        self._front_next = idx+1
        if lookahead is not None:
            self.prefetch(*lookahead)
        occluded_boxes = mask_boxes(occlusion)
        tm["wiper"] = wiper_ms
        tm["wiper_active"] = int(wiper.active)
        tm["wiper_coverage"] = wiper.coverage
        motion_tracker = getattr(self, "motion_tracker", None)
        motion_future = (_MOTION_POOL.submit(_timed_motion, motion_tracker, img, t, obstacles, occlusion)
                         if motion_tracker and motion_ahead is None and self.cfg.get("parallel_motion", True)
                         else None)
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
                driven, _ = self.speed.observed_at(t)
                if (motion.valid and math.isfinite(motion.yaw_rate_deg_s) and math.isfinite(driven)
                        and math.isfinite(step) and abs(motion.observation_dt_s-step) <= .01):
                    try:
                        metres = 1. if self.cam.calibrated else float((self.selfcal or {}).get("cam_height_m"))/self.cam.height_m
                    except (TypeError, ValueError, ZeroDivisionError):
                        metres = math.nan
                    moved = ego_ground_homography(self.cam, metres, driven*step, math.radians(motion.yaw_rate_deg_s)*step)
                if loss.begin(prob, t, moved, (self.W, self.H)):
                    lost = loss.suspect(prob, (self.W, self.H), [o.box for o in obstacles], occlusion)
                    if lost is not None:
                        if loss.wants_model(t):
                            loss.observe(self._refiner_predict(img), t)
                            tm["loss_model"] = 1
                        prob = loss.apply(prob, lost, t)
                        tm["loss_recovered_fraction"] = loss.last_fraction
            loss.commit(prob, t, usable=not wiper.active)
        review_start = time.perf_counter()
        if self.person_review.enabled and any(ob.cls == "person" or ob.cls in self.person_review.animal_classes
                                              for ob in obstacles):
            context = person_context
            obstacles = self.person_review.update(obstacles, context, (self.W, self.H), t, img,
                                                  horizon_v=self.horizon_v)
        else:
            self.person_review.update([], None, (self.W, self.H), t)
        mark_obstacles(obstacles, occlusion)
        tm["person_review"] = (time.perf_counter() - review_start) * 1e3
        if getattr(self, 'local_camera', None) is not None:
            tm.update(detect=detect_ms, segment=segment_ms)
            return self._lane_frame(idx, t, img, prob, obstacles, signal, wiper, occlusion, tm)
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
        scan = self.extractor.extract(prob, self.horizon_v, boxes, occlusion_mask=occlusion)
        if not wiper.active:
            self._adapt_horizon(scan, t)
        self._provide_pitch()
        self.last_t = t
        road = self.tracker.update(scan, t)
        refined, adopted = False, False
        refine_ms = 0.0
        if self.refiner and needs_refinement(road,self.refine_conf):
            refined = True
            refine_start = time.perf_counter()
            refine_prob = protect(self._refiner_predict(img))
            if recovery is not None:
                context = self._refiner_surface()
                if context is not None:
                    context = exclude(context)
                refine_prob = protect(recovery.refine(refine_prob, context, img, self.horizon_v, [o.box for o in obstacles]))
            trial_ex, trial_tr = copy.deepcopy(prior)
            trial_tr.cam = self.cam
            trial_scan = trial_ex.extract(refine_prob, self.horizon_v, boxes, occlusion_mask=occlusion)
            trial_road = trial_tr.update(trial_scan, t)
            if prefer_refinement(road, trial_road, prob, refine_prob, self.W, self.H,
                                 self.cfg["segmentation"]["prob_threshold"]):
                self.extractor, self.tracker = trial_ex, trial_tr
                scan, road, prob, adopted = trial_scan, trial_road, refine_prob, True
            refine_ms = (time.perf_counter() - refine_start) * 1e3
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
        # All current-frame segmentation readbacks have finished. Enqueue
        # depth now so near-pavement repair, verge/path fitting and corridor
        # construction can run on the CPU while the GPU measures this frame.
        # Submitting before the optional models would stall their readbacks.
        depth_pending = None
        range_submit_start = time.perf_counter()
        if (any(ob.detection_source == "detector" for ob in obstacles)
                and self.metric_depth and self.ranger.method == "hybrid"):
            try:
                depth_pending = self.metric_depth.submit(img, self.cam.fx)
            except (RuntimeError, ValueError) as exc:
                self.metric_depth.last_error = str(exc)
                log.warning("当前帧深度推理失败，退回几何观测：%s", exc)
        range_submit_ms = (time.perf_counter() - range_submit_start) * 1e3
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
        handled=False
        if visible_enabled:
            evidence=primary_road.copy()
            if turn_raw_prob is not None:
                consensus=(primary_paved>.90)&(turn_raw_prob>.85)
                evidence[consensus]=np.maximum(evidence[consensus],turn_raw_prob[consensus])
            # Object bodies are not observed pavement, including when they
            # touch the edge of the view or obscure one verge.
            eh,ew=evidence.shape
            for ob in obstacles:
                x1,y1,x2,y2=ob.box
                a,c=np.clip([int(x1*ew/self.W)-3,int(x2*ew/self.W)+4],0,ew)
                b,d=np.clip([int(y1*eh/self.H)-3,int(y2*eh/self.H)+4],0,eh)
                evidence[b:d,a:c]=0
            evidence = exclude(evidence)
            road=verge.update(road,motion,primary_paved,evidence,t,[o.box for o in obstacles]+occluded_boxes)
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
        if road.path_model=='polyline' and road.usable:
            from .perception.visible_verge import prepare_parametric_corridor
            road,corridor=prepare_parametric_corridor(road,self.cam,self.cfg,self.vehicle)
        elif visible_enabled and road.usable:
            from .perception.obstacles import prepare_polynomial_corridor
            road,corridor=prepare_polynomial_corridor(road,self.cam,self.cfg,self.vehicle)
        else:
            corridor=build_corridor(road,self.cam,self.cfg,self.vehicle)
        steer = self.steer.update(road, self.speed.at(t), t)
        use_motion_direction(steer,road,motion)
        self.previous_road_prob = prob.copy()
        self.wiper_support.commit(exclude(prob), t, wiper.active)
        self.prev_straight = (road.status == "ok" and road.coef is not None
                              and abs(steer.road_heading_deg) < self.dyn_straight
                              and abs(math.degrees(math.atan(road.coef[1]))) < self.dyn_straight)
        speed_mps, speed_source = self.speed.observed_at(t)
        # Use current semantic pavement and true visible verges for the road
        # preview and road guidance. Timed motion remains an independent output.
        preview_started = time.perf_counter()
        preview_evidence = prob.copy()
        preview_paved = primary_paved.copy()
        preview_evidence = exclude(preview_evidence)
        preview_paved = exclude(preview_paved)
        ph, pw = preview_evidence.shape
        for ob in obstacles:
            x1, y1, x2, y2 = ob.box
            a, c = np.clip([int(x1 * pw / self.W) - 3, int(x2 * pw / self.W) + 4], 0, pw)
            b, d = np.clip([int(y1 * ph / self.H) - 3, int(y2 * ph / self.H) + 4], 0, ph)
            preview_evidence[b:d, a:c] = 0
            preview_paved[b:d, a:c] = 0
        preview_camera = self.visible_verge.cam
        preview_geometry = preview_road(road, motion, preview_paved, preview_evidence, preview_camera, self.cfg,
                                        excluded_boxes=[ob.box for ob in obstacles]+occluded_boxes)
        road_turn = self.road_preview.update(preview_geometry, t, speed_mps)
        tm["road_preview"] = (time.perf_counter() - preview_started) * 1e3
        tm["road_preview_verge"] = int(preview_geometry.conf_parts.get("preview_only", 0))
        prediction, corridor = self.predictor.predict(
            motion, speed_mps, speed_source, t_s=t, wiper_active=wiper.active,
            speed_observation_key=self.speed.observation_key_at(t))
        preview_guidance_road, preview_guidance_occlusion = _guidance_road_and_occlusion(
            preview_geometry, preview_evidence, occlusion, obstacles, self.W, self.H)
        primary_guidance_road, primary_guidance_occlusion = _guidance_road_and_occlusion(
            road, exclude(prob), occlusion, obstacles, self.W, self.H)
        guidance_transform = _frame_ground_transform(
            transform, motion.observation_dt_s, previous_frame_t, t)
        # Crawling and short stops keep the corridor (whole-km/h readout, hairpins, three-point turns).
        guidance_speed = self.crawl_gate.update(speed_mps, t)
        preview_guidance = self.road_guidance.update(
            preview_guidance_road, t, guidance_speed, occlusion_mask=preview_guidance_occlusion, transform=guidance_transform)
        primary_guidance = self.road_guidance_primary.update(
            primary_guidance_road, t, guidance_speed, occlusion_mask=primary_guidance_occlusion, transform=guidance_transform)
        paired_support = (preview_guidance.verge_evidence is not None and paired_over_connector(
            road, primary_guidance, preview_guidance, self.road_guidance_primary, self.road_guidance,
            t, reference_fraction_from_left(self.cfg)))
        guidance = self.guidance_selector.update(primary_guidance, preview_guidance, t, paired_support=paired_support)
        supported_motion = self.pavement_motion_guidance.update(
            prediction, t, (preview_evidence >= .5).astype(np.uint8), speed_mps)
        guidance = self.guidance_source_selector.update(guidance, supported_motion, self.cfg, t)
        guidance = self.guidance_range.update(guidance, t)
        guidance = self.anchored_guidance.update(
            guidance, prediction, t, (preview_evidence >= .5).astype(np.uint8), guidance_speed,
            boxes=[ob.box for ob in obstacles])
        assign_zones(obstacles,corridor,self.horizon_v,self.H,self.zone_mid,self.zone_near,self.cam,parametric=True)
        range_start = time.perf_counter()
        depth = None
        if depth_pending is not None:
            try:
                depth = depth_pending.cpu().numpy()
                if occlusion is not None:
                    depth = depth.copy()
                    depth[resized_mask(occlusion, depth.shape)] = np.nan
            except (RuntimeError, ValueError) as exc:
                # A failed observation is never replaced by a stale depth map.
                self.metric_depth.last_error = str(exc)
                log.warning("当前帧深度推理失败，退回几何观测：%s", exc)
        self.ranger.update(obstacles, t, depth)
        tm["ranging"] = range_submit_ms + (time.perf_counter() - range_start) * 1e3
        # Metric ground projection shared by the stop position and the passing space: same origin and
        # manual scale as obstacle distances.
        height = getattr(self.ranger, "height_m", None)
        stop_cam = replace(self.visible_verge.cam, height_m=height) if height else None
        range_offset = float(getattr(self.ranger, "offset", None) or 0.)
        range_scale = float(getattr(self.ranger, "reference_scale", 1.) or 1.)
        if signal is not None:
            signal_start = time.perf_counter()
            lights.locate_stop(signal, img, stop_cam, obstacles, t, self.vehicle_cls,
                               offset_m=range_offset, scale=range_scale, road_mask=scan.mask)
            tm["signal"] += (time.perf_counter()-signal_start)*1e3
        bypass = None
        finder = getattr(self, "bypass", None)
        assessor = getattr(self, "hazard_passing", None)
        if (finder is not None and finder.enabled) or (assessor is not None and assessor.enabled):
            bypass_start = time.perf_counter()
            # The thresholded road probability, not the ego-connected component: the latter flips from
            # frame to frame while standing behind a vehicle.
            free_road = exclude(prob.copy()) >= float(self.cfg["segmentation"]["prob_threshold"])
            if finder is not None and finder.enabled:
                bypass = finder.update(obstacles, free_road, stop_cam, t, offset_m=range_offset, scale=range_scale)
            if assessor is not None and assessor.enabled:
                # Rocks and debris: small ones are driven past slowly, big ones passed on the free side.
                spaces = assessor.update(obstacles, free_road, stop_cam, t, offset_m=range_offset, scale=range_scale)
                nearest = {o.track_id: o.distance_m for o in obstacles if o.in_corridor}
                spaces = sorted((s for s in spaces if s.track_id in nearest), key=lambda s: nearest[s.track_id])
                if spaces and (bypass is None or not bypass.confirmed):
                    bypass = spaces[0]
            tm["bypass"] = (time.perf_counter()-bypass_start)*1e3
        driving_observations = obstacles
        if self.cfg.get('vehicle', {}).get('carla_navigation') and self.cfg.get('live', {}).get('active'):
            from .carla_camera import driving_obstacles, lane_signal
            from .carla_road_cover import review_road_covers
            review_road_covers(img, obstacles, stop_cam)
            driving_observations = driving_obstacles(img, obstacles)
            signal = lane_signal(img, signal)
        adv = self.fsm.update(road, driving_observations, t, self.cam.calibrated, signal=signal, speed_mps=speed_mps,
                              # The advice keeps its own notion of moving: a corridor kept while crawling
                              # or standing does not switch off the rules for a target straight ahead.
                              corridor_available=bool(guidance is not None and guidance.valid
                                                      and (not math.isfinite(speed_mps) or speed_mps > self.fsm.moving)),
                              # Road evidence of its own: the band was checked on this frame's pavement.
                              corridor_verified=bool(guidance is not None and guidance.valid
                                                     and not guidance.pavement_unverified
                                                     and not guidance.observation_age_s > 0.),
                              yaw_rate_deg_s=motion.yaw_rate_deg_s if motion.valid else math.nan)
        if (self.steering_wheel.sensor_configured
                or self.cfg.get("steering_wheel", {}).get("mode", "corridor") == "kinematic"):
            steering_wheel_turn = self.steering_wheel.update(
                motion, t, speed_mps, speed_source, speed_observation_key=self.speed.observation_key_at(t))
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

        return FrameResult(idx, t, road, steer, obstacles, adv, tm, display_mask, corridor, self.cam.calibrated,
                           horizon_v=self.horizon_v,motion=motion,prediction=prediction,road_turn=road_turn,
                           steering_wheel_turn=steering_wheel_turn, wiper_mask=occlusion,
                           wiper_active=wiper.active, wiper_coverage=wiper.coverage,
                           wiper_confidence=wiper.confidence, wiper_note=wiper.note,
                           road_guidance=guidance, signal=signal, bypass=bypass)
