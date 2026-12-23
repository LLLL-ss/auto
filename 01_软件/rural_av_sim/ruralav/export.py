"""导出：逐帧 CSV、障碍物 CSV、标注视频、运行信息 meta.json 和统计 summary.json。"""
from __future__ import annotations

import contextlib
import csv
import json
import logging
import math
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .config import resolve_path
from .pipeline import Pipeline
from .types import FrameResult
from .video import VideoSource, frame_range
from .viz.render import Renderer

log = logging.getLogger(__name__)
TIMING_KEYS = ["decode", "detect", "segment", "road", "plan", "render", "total"]
TURN_ANGLE_DEFINITION = "sensor_or_corridor_steering_wheel_suggestion_see_per_frame_definition"
TURN_REFERENCE_COLUMNS = ["recent_yaw_angle_deg", "turn_angle_source", "turn_reference_status",
                          "turn_reference_raw_deg", "turn_preview_distance_h", "turn_preview_bearing_deg",
                          "turn_preview_u_px", "turn_preview_v_px"]
PREDICTION_COLUMNS = ["prediction_valid", "prediction_source", "prediction_reason", "prediction_horizon_s",
    "prediction_speed_mps", "prediction_speed_source", "prediction_yaw_rate_deg_s",
    "prediction_forward_m", "prediction_left_m", "prediction_heading_change_deg", "prediction_scale_source",
    "prediction_width_m", "prediction_center_ground_m_json", "prediction_polygon_px_json", "prediction_motion_observation_age_s",
    "prediction_wiper_guard_active", "prediction_motion_observation_status", "prediction_raw_speed_mps", "prediction_speed_conditioned",
    "prediction_yaw_rate_std_deg_s", "corridor_display_source", "corridor_display_available",
    "corridor_preview_source", "corridor_preview_reason", "corridor_preview_distance_m",
    "corridor_preview_equivalent_horizon_s", "corridor_preview_polygon_ground_m_json", "corridor_preview_polygon_px_json"]
WHEEL_COLUMNS = ["steering_wheel_angle_deg", "steering_wheel_valid", "steering_wheel_measurement_kind",
    "steering_wheel_noise_std_deg", "steering_wheel_yaw_rate_deg_s", "steering_wheel_speed_mps",
    "steering_wheel_wheelbase_m", "steering_wheel_ratio", "road_preview_angle_deg", "road_preview_valid",
    "steering_wheel_filtered_speed_mps", "steering_wheel_filter_target_deg",
    "steering_wheel_rate_deg_s", "steering_wheel_acceleration_deg_s2",
    "steering_corridor_curvature_1pm", "steering_corridor_lookahead_m",
    "steering_corridor_target_x_m", "steering_corridor_target_y_m", "steering_corridor_source"]
WIPER_COLUMNS = ["wiper_active", "wiper_coverage", "wiper_confidence", "wiper_inferred_road_fraction", "wiper_note"]
ROAD_GUIDANCE_COLUMNS = ["road_guidance_enabled", "road_guidance_valid", "road_guidance_source",
    "road_guidance_reason", "road_guidance_confidence", "road_guidance_speed_mps",
    "road_guidance_target_x_m", "road_guidance_target_y_m", "road_guidance_lookahead_m",
    "road_guidance_distance_m", "road_guidance_width_m", "road_guidance_center_ground_m_json",
    "road_guidance_polygon_ground_m_json", "road_guidance_polygon_px_json",
    "road_guidance_observation_age_s", "road_guidance_temporally_smoothed",
    "road_guidance_partially_visible", "road_guidance_near_connected",
    "road_guidance_vehicle_anchored", "road_guidance_anchor_offset_m", "road_guidance_pavement_unverified",
    "road_guidance_near_pavement_fraction"]


def _num(v, nd=4):
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), nd)


def _wiper_row(r):
    return [int(getattr(r, "wiper_active", False)), _num(getattr(r, "wiper_coverage", 0.), 6),
            _num(getattr(r, "wiper_confidence", 0.), 6),
            _num(r.timing_ms.get("wiper_inferred_road_fraction", 0.), 6), getattr(r, "wiper_note", "")]


def _prediction_row(r):
    p = r.prediction
    encode = lambda points: (json.dumps(np.round(points, 6).tolist(), separators=(',', ':'))
                             if points is not None else "")
    return [int(p.valid), p.source, p.reason, _num(p.horizon_s, 6), _num(p.speed_mps, 6), p.speed_source,
        _num(p.yaw_rate_deg_s, 6), _num(p.displacement_forward_m, 6), _num(p.displacement_left_m, 6),
        _num(p.heading_change_deg, 6), p.scale_source, _num(p.width_m, 6),
        encode(p.center_ground), encode(r.corridor_px), _num(getattr(p, "motion_observation_age_s", 0.), 6),
        int(p.wiper_guard_active), p.motion_observation_status, _num(p.raw_speed_mps, 6), int(p.speed_conditioned),
        _num(p.yaw_rate_std_deg_s, 6), r.displayed_corridor_source, int(r.displayed_corridor_px is not None),
        p.corridor_preview_source, p.corridor_preview_reason, _num(p.corridor_preview_distance_m, 6),
        _num(p.corridor_preview_horizon_s, 6), encode(p.corridor_preview_ground), encode(p.corridor_preview_px)]


SIGNAL_COLUMNS = ["signal_state", "signal_raw_state", "signal_note", "signal_turning", "signal_observation_age_s",
                  "signal_light_distance_m", "signal_lamps_json", "stop_kind", "stop_distance_m", "stop_note",
                  "signal_right_turn", "bypass_track", "bypass_side", "bypass_width_m", "bypass_confirmed", "bypass_note"]


def _bypass_row(r):
    space = getattr(r, "bypass", None)
    if space is None:
        return [""]*5
    return ["" if space.track_id is None else space.track_id, space.side, _num(space.width_m, 2),
            int(space.confirmed), space.note]


def _signal_row(r):
    signal = getattr(r, "signal", None)
    if signal is None or not signal.enabled:
        return ["disabled"] + [""] * (len(SIGNAL_COLUMNS)-6) + _bypass_row(r)
    lamps = [{"box": [round(float(v), 1) for v in l.box], "score": round(float(l.score), 3), "color": l.color,
              "shape": l.shape, "relevant": bool(l.relevant), "size_px": round(float(l.size_px), 1)}
             for l in signal.lamps]
    stop = signal.stop
    return [signal.state, signal.raw_state, signal.note, int(signal.turning), _num(signal.observation_age_s, 3),
            _num(signal.light_distance_m, 1), json.dumps(lamps, separators=(',', ':'), ensure_ascii=False) if lamps else "",
            stop.kind if stop is not None else "", _num(stop.distance_m, 2) if stop is not None else "",
            (stop.note+("；标线已到车头" if getattr(stop, "reached", False) else "")) if stop is not None else "",
            getattr(signal, "right_turn", "")] + _bypass_row(r)


def _road_guidance_row(r):
    guidance = getattr(r, "road_guidance", None)
    if guidance is None:
        return [0, 0, "unavailable"] + [""] * (len(ROAD_GUIDANCE_COLUMNS)-3)
    encode = lambda points: (json.dumps(np.round(points, 6).tolist(), separators=(',', ':'))
                             if points is not None else "")
    return [int(guidance.enabled), int(guidance.valid), guidance.source, guidance.reason,
            _num(guidance.confidence, 6), _num(guidance.speed_mps, 6),
            _num(guidance.target_x_m, 6), _num(guidance.target_y_m, 6),
            _num(guidance.lookahead_m, 6), _num(guidance.distance_m, 6),
            _num(guidance.width_m, 6), encode(guidance.center_ground),
            encode(guidance.polygon_ground), encode(guidance.polygon_px),
            _num(guidance.observation_age_s, 6), int(guidance.temporally_smoothed),
            int(guidance.partially_visible), int(guidance.near_connected),
            int(getattr(guidance, "vehicle_anchored", False)), _num(getattr(guidance, "anchor_offset_m", math.nan), 6),
            int(getattr(guidance, "pavement_unverified", False)),
            _num(getattr(guidance, "near_pavement_fraction", math.nan), 4)]


def _turn_reference_row(r):
    turn, measured = r.vehicle_turn, r.measured_vehicle_turn
    point = turn.preview_point_px or (math.nan, math.nan)
    return [_num(measured.angle_deg, 6) if measured.valid else "", turn.source, turn.status,
            _num(turn.raw_angle_deg, 6), _num(turn.preview_distance_h, 6),
            _num(turn.preview_bearing_deg, 6), _num(point[0], 4), _num(point[1], 4)]


def _wheel_row(r):
    turn = r.vehicle_turn
    wheel = turn.source in ("steering_wheel_sensor", "steering_wheel_kinematic", "steering_wheel_corridor")
    road = getattr(r, "road_turn", None)
    return [_num(turn.angle_deg, 6) if wheel and turn.valid else "", int(wheel and turn.valid),
            turn.measurement_kind if wheel else "unavailable", _num(turn.uncertainty_deg, 6) if wheel else "",
            _num(turn.yaw_rate_deg_s, 6) if wheel else "", _num(turn.speed_mps, 6) if wheel else "",
            _num(turn.wheelbase_m, 6) if wheel else "", _num(turn.steering_ratio, 6) if wheel else "",
            _num(road.angle_deg, 6) if road is not None and road.valid else "",
            int(road is not None and road.valid),
            _num(turn.filtered_speed_mps, 6) if wheel and turn.valid else "",
            _num(turn.filter_target_deg, 6) if wheel and turn.valid else "",
            _num(turn.angle_rate_deg_s, 6) if wheel and turn.valid else "",
            _num(turn.angle_acceleration_deg_s2, 6) if wheel and turn.valid else "",
            _num(turn.corridor_curvature_1pm, 8) if wheel and turn.valid else "",
            _num(turn.corridor_lookahead_m, 6) if wheel and turn.valid else "",
            _num(turn.corridor_target_x_m, 6) if wheel and turn.valid else "",
            _num(turn.corridor_target_y_m, 6) if wheel and turn.valid else "",
            getattr(turn, "corridor_source", "") if wheel else ""]


class FrameCSV:
    def __init__(self, path: Path, n_pts: int):
        self.n = n_pts
        self.f = open(path, "w", newline="", encoding="utf-8-sig")
        cols = ["frame", "t_s", "status", "reason", "confidence", "conf_coverage", "conf_bilateral", "conf_fit",
                "conf_inlier", "conf_seg", "conf_range", "conf_temporal", "fit_rel_rms", "inlier_frac", "unit",
                "c0", "c1", "c2", "c3", "c0_raw", "c1_raw", "c2_raw", "c3_raw", "x_near", "x_far", "road_width",
                "horizon_v_px", "direction", "sharp", "road_heading_deg",
                "preview_bearing_deg", "preview_x", "front_wheel_deg", "steering_wheel_deg", "curvature_1pm",
                "lookahead_m", "angle_mode", "advisory", "advisory_reason", "n_obstacles", "n_in_corridor"]
        cols += [f"center_u{i}" for i in range(n_pts)] + [f"center_v{i}" for i in range(n_pts)]
        cols += [f"t_{k}_ms" for k in TIMING_KEYS]
        cols += ["refinement_attempted", "refinement_adopted", "t_refinement_ms"]
        cols += ["direction_source","road_direction","motion_valid","motion_direction","motion_yaw_rate_deg_s",
                 "motion_turn_angle_deg","motion_confidence","motion_tracks","motion_inliers","motion_sd_rate_deg_s","t_motion_ms"]
        cols += ["vehicle_turn_angle_deg", "vehicle_turn_valid", "vehicle_turn_confidence", "vehicle_turn_direction"]
        cols += ["road_geometry_source", "inferred_row_fraction", "road_motion_compensated",
                 "surface_recovered_fraction", "corridor_available"]
        cols += ["path_reference_deg", "path_reference_valid", "reference_status", "reference_reason",
                 "front_wheel_reference_valid", "command_status", "command_reason", "front_wheel_raw_deg",
                 "front_wheel_rate_deg_s", "front_wheel_acceleration_deg_s2"]
        cols += ["motion_raw_yaw_rate_deg_s", "motion_state_reason", "t_motion_wait_ms"]
        cols += ["turn_specialist_attempted","turn_specialist_adopted","t_turn_specialist_ms","turn_geometry_constrained"]
        cols += ["near_pavement_recovered_fraction"]
        cols += ["path_model","reference_ground_points_json","center_ground_points_json","corridor_polygon_px_json","path_projection_json"]
        cols += ["approach_connector","approach_points","center_points_visible_json"]
        cols += ["turn_angle_definition", "local_turn_window_s", "local_turn_horizon_s", "cumulative_yaw_angle_deg"]
        cols += TURN_REFERENCE_COLUMNS
        cols += PREDICTION_COLUMNS
        cols += WHEEL_COLUMNS
        cols += WIPER_COLUMNS
        cols += ROAD_GUIDANCE_COLUMNS
        cols += SIGNAL_COLUMNS
        cols += ["loss_model", "loss_recovered_fraction", "shadow_model", "shadow_recovered_fraction"]
        self.w = csv.writer(self.f)
        self.w.writerow(cols)

    def write(self, r: FrameResult, tm: dict) -> None:
        g, s, cp = r.road, r.steer, r.road.conf_parts

        def four(v):
            v = list(v) if v is not None else []
            return (v + [0.0] * (4 - len(v)))[:4] if v else [None] * 4

        c, cr = four(g.coef), four(g.coef_raw)
        us, vs = [""] * self.n, [""] * self.n
        if g.center_px is not None and g.usable:
            p = g.center_px[np.isfinite(g.center_px).all(1)]
            if len(p):
                sel = p[np.linspace(0, len(p) - 1, self.n).round().astype(int)]
                us, vs = [round(float(a), 1) for a in sel[:, 0]], [round(float(b), 1) for b in sel[:, 1]]
        row = [r.frame_idx, round(r.t_s, 4), g.status, g.reason, _num(g.confidence, 3)]
        row += [_num(cp.get(k), 3) for k in ("coverage", "bilateral", "fit", "inlier", "seg", "range", "temporal")]
        row += [_num(cp.get("fit_rel_rms"), 4), _num(cp.get("inlier_frac"), 3), g.unit]
        row += [_num(v, 8) for v in c] + [_num(v, 8) for v in cr]
        row += [_num(g.x_near, 3), _num(g.x_far, 3), _num(g.width, 3), _num(r.horizon_v, 1), s.direction, int(s.sharp)]
        row += [_num(s.road_heading_deg, 2), _num(s.preview_bearing_deg, 2), _num(s.preview_x, 3),
                _num(s.front_wheel_deg, 2), _num(s.steering_wheel_deg, 1), _num(s.curvature_1pm, 5),
                _num(s.lookahead_m, 2), s.mode, r.advisory.state, r.advisory.reason, len(r.obstacles),
                sum(o.in_corridor for o in r.obstacles)]
        row += us + vs + [_num(tm.get(k), 2) for k in TIMING_KEYS]
        row += [r.timing_ms.get("refinement_attempted", 0), r.timing_ms.get("refinement_adopted", 0),
                _num(r.timing_ms.get("refinement", 0), 2)]
        m = r.motion
        row += [s.direction_source,s.road_direction,int(m.valid),m.direction,_num(m.yaw_rate_deg_s,3),
                _num(m.turn_angle_deg,3),_num(m.confidence,3),m.n_tracks,m.n_inliers,_num(m.sd_rate_deg_s,3),
                _num(r.timing_ms.get("motion",0),2)]
        turn = r.vehicle_turn
        row += [_num(turn.angle_deg, 6), int(turn.valid), _num(turn.confidence, 3), turn.direction]
        row += [g.geometry_source,
                _num(cp.get("inferred_fraction"),3),r.timing_ms.get("road_motion_compensated",0),
                _num(r.timing_ms.get("surface_recovered_fraction",0),4),int(r.corridor_px is not None)]
        row += [_num(s.path_reference_deg, 6), int(s.path_reference_valid), s.reference_status, s.reference_reason,
                int(s.front_wheel_reference_valid), s.command_status, s.command_reason, _num(s.front_wheel_raw_deg, 6),
                _num(s.front_wheel_rate_deg_s, 6), _num(s.front_wheel_acceleration_deg_s2, 6)]
        row += [_num(m.raw_yaw_rate_deg_s, 8), m.state_reason, _num(r.timing_ms.get("motion_wait"), 4)]
        row += [int(r.timing_ms.get('turn_specialist_attempted',0)),int(r.timing_ms.get('turn_specialist_adopted',0)),
                _num(r.timing_ms.get('turn_specialist_ms',0),3),int(r.timing_ms.get('turn_geometry_constrained',0))]
        row += [_num(r.timing_ms.get('near_pavement_recovered_fraction',0),6)]
        row += [g.path_model]
        row += [(json.dumps(np.round(v,4).tolist(),separators=(',',':')) if v is not None and g.path_model=='polyline' else '')
                for v in [g.ref_ground,g.center_ground,r.corridor_px]]
        row += [json.dumps({**{k:getattr(g.path_camera,k) for k in ['width','height','fx','fy','cx','cy','pitch','yaw','height_m']},
                           'calibrated':g.path_camera.calibrated,
                           'H':None if g.path_camera.H is None else np.asarray(g.path_camera.H).tolist(),
                           'dist':None if g.path_camera.dist is None else np.asarray(g.path_camera.dist).tolist()},
                           separators=(',',':')) if g.path_camera is not None else '']
        row += [int(cp.get('approach_connector',0)),int(cp.get('approach_points',0)),
                json.dumps(np.isfinite(g.center_px).all(1).tolist(),separators=(',',':'))
                if g.path_model=='polyline' and g.center_px is not None else '']
        row += [turn.definition, _num(m.local_turn_window_s, 6), _num(m.local_turn_horizon_s, 6),
                _num(m.turn_angle_deg, 6) if m.valid else ""]
        row += _turn_reference_row(r)
        row += _prediction_row(r)
        row += _wheel_row(r)
        row += _wiper_row(r)
        row += _road_guidance_row(r)
        row += _signal_row(r)
        row += [int(r.timing_ms.get("loss_model", 0)), _num(r.timing_ms.get("loss_recovered_fraction", 0), 4),
                int(r.timing_ms.get("shadow_model", 0)), _num(r.timing_ms.get("shadow_recovered_fraction", 0), 4)]
        self.w.writerow(row)

    def close(self) -> None:
        self.f.close()


class SteeringCSV:
    """Export current wheel angle, road preview and historical yaw separately."""
    def __init__(self, path: Path):
        self.f = open(path, "w", newline="", encoding="utf-8-sig")
        self.w = csv.writer(self.f)
        self.w.writerow(["frame", "t_s", "vehicle_turn_angle_deg", "front_wheel_reference_deg",
                         "steering_wheel_reference_deg", "direction", "valid", "confidence", "note",
                         "front_wheel_reference_valid", "front_wheel_reference_reason",
                         "yaw_rate_deg_s", "raw_yaw_rate_deg_s", "yaw_rate_sd_deg_s", "state_reason",
                         "turn_angle_definition", "local_turn_window_s", "local_turn_horizon_s", "cumulative_yaw_angle_deg",
                         *TURN_REFERENCE_COLUMNS, *WHEEL_COLUMNS, *WIPER_COLUMNS, *ROAD_GUIDANCE_COLUMNS])

    def write(self, r: FrameResult) -> None:
        turn = r.vehicle_turn
        self.w.writerow([r.frame_idx, round(r.t_s, 4), _num(turn.angle_deg, 6),
                         _num(r.steer.front_wheel_deg, 3), _num(r.steer.steering_wheel_deg, 3),
                         turn.direction, int(turn.valid), _num(turn.confidence, 3), turn.note,
                         int(r.steer.front_wheel_reference_valid), r.steer.command_reason,
                         _num(r.motion.yaw_rate_deg_s, 8), _num(r.motion.raw_yaw_rate_deg_s, 8),
                         _num(r.motion.sd_rate_deg_s, 8), r.motion.state_reason,
                         turn.definition, _num(r.motion.local_turn_window_s, 6),
                         _num(r.motion.local_turn_horizon_s, 6),
                         _num(r.motion.turn_angle_deg, 6) if r.motion.valid else "",
                         *_turn_reference_row(r), *_wheel_row(r), *_wiper_row(r), *_road_guidance_row(r)])

    def close(self) -> None:
        self.f.close()


class PredictionCSV:
    def __init__(self, path):
        self.f = open(path, "w", newline="", encoding="utf-8-sig")
        self.w = csv.writer(self.f)
        self.w.writerow(["frame", "t_s", *PREDICTION_COLUMNS, *WIPER_COLUMNS, *ROAD_GUIDANCE_COLUMNS])

    def write(self, r):
        self.w.writerow([r.frame_idx, _num(r.t_s, 6), *_prediction_row(r), *_wiper_row(r), *_road_guidance_row(r)])

    def close(self):
        self.f.close()


class ReferenceCSV:
    """References and quality flags, independent of the historical yaw CSV."""
    def __init__(self, path):
        self.f = open(path, "w", newline="", encoding="utf-8-sig")
        self.w = csv.writer(self.f)
        self.w.writerow(["frame", "t_s", "preview_bearing_raw_deg", "path_reference_deg", "path_reference_valid",
            "reference_status", "reference_reason", "reference_segment", "front_wheel_raw_deg",
            "front_wheel_reference_deg", "front_wheel_reference_valid", "command_status", "command_reason",
            "command_segment", "front_wheel_rate_deg_s", "front_wheel_acceleration_deg_s2",
            "steering_wheel_reference_deg", "requested_lookahead_m", "actual_lookahead_m", "target_x_m",
            "target_y_m", "camera_calibrated", "road_status", "road_confidence"])

    def write(self, r):
        s = r.steer
        self.w.writerow([r.frame_idx, _num(r.t_s, 8), _num(s.preview_bearing_deg, 8),
            _num(s.path_reference_deg, 8), int(s.path_reference_valid), s.reference_status, s.reference_reason,
            s.reference_segment, _num(s.front_wheel_raw_deg, 8), _num(s.front_wheel_deg, 8),
            int(s.front_wheel_reference_valid), s.command_status, s.command_reason, s.command_segment,
            _num(s.front_wheel_rate_deg_s, 8), _num(s.front_wheel_acceleration_deg_s2, 8),
            _num(s.steering_wheel_deg, 8), _num(s.requested_lookahead_m, 8), _num(s.lookahead_m, 8),
            _num(s.target_x_m, 8), _num(s.target_y_m, 8), int(r.calibrated), r.road.status, _num(r.road.confidence, 6)])

    def close(self):
        self.f.close()


class ObstacleCSV:
    def __init__(self, path: Path):
        self.f = open(path, "w", newline="", encoding="utf-8-sig")
        self.w = csv.writer(self.f)
        self.w.writerow(["frame", "t_s", "track_id", "cls", "score", "x1", "y1", "x2", "y2", "in_corridor", "zone",
                         "ttc_s", "x_m", "y_m", "distance_m", "distance_forward_m", "distance_lateral_m",
                         "distance_valid", "distance_estimated", "distance_source", "distance_origin", "distance_note",
                         "distance_status", "distance_confidence", "distance_std_m", "distance_lower_m", "distance_upper_m",
                         "distance_ground_m", "distance_depth_m", "distance_height_m", "distance_target",
                         "distance_unadjusted_m", "distance_scale", "detection_source", "observation_age_s",
                         "original_cls", "classification_source", "classification_note", "wiper_overlap", "wiper_contact_occluded",
                         "clear_kind", "size_width_m", "size_height_m", "pass_side", "pass_width_m", "clear_note",
                         "distance_observation_m", "distance_conflict", "distance_limited", "distance_borrowed", "distance_caveat", "detector_width_used"])

    def write(self, r: FrameResult) -> None:
        for o in r.obstacles:
            self.w.writerow([r.frame_idx, round(r.t_s, 4), "" if o.track_id is None else o.track_id, o.cls,
                             round(o.score, 3), *[round(v, 1) for v in o.box], int(o.in_corridor), o.zone,
                             _num(o.ttc_s, 2), _num(o.x_m, 2), _num(o.y_m, 2), _num(o.distance_m, 2),
                             _num(o.distance_forward_m, 2), _num(o.distance_lateral_m, 2), int(o.distance_valid),
                             int(o.distance_estimated), o.distance_source, o.distance_origin, o.distance_note,
                             o.distance_status, _num(o.distance_confidence, 3), _num(o.distance_std_m, 2),
                             _num(o.distance_lower_m, 2), _num(o.distance_upper_m, 2), _num(o.distance_ground_m, 2),
                             _num(o.distance_depth_m, 2), _num(o.distance_height_m, 2), o.distance_target,
                             _num(o.distance_unadjusted_m, 4), _num(o.distance_scale, 6),
                             o.detection_source, _num(o.observation_age_s, 4), o.original_cls,
                             o.classification_source, o.classification_note, _num(o.wiper_overlap, 6), int(o.wiper_contact_occluded),
                             o.clear_kind, _num(o.size_width_m, 2), _num(o.size_height_m, 2), o.pass_side,
                             _num(o.pass_width_m, 2), o.clear_note, _num(o.distance_observation_m, 4),
                             int(o.distance_conflict), int(o.distance_limited), int(o.distance_borrowed), o.distance_caveat,
                             int(o.detector_width_used)])

    def close(self) -> None:
        self.f.close()


class VideoOut:
    """后台线程写视频（编码不阻塞主循环）。OpenCV 在 Windows 上不能写入含中文的路径：
    先写到临时 ASCII 路径，结束后移动。"""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], fourcc: str):
        import queue
        import threading

        self.final = path
        ascii_ok = all(ord(ch) < 128 for ch in str(path))
        self.tmp = path if ascii_ok else Path(tempfile.gettempdir()) / f"ruralav_{os.getpid()}_{int(time.time())}.mp4"
        self.vw = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if not self.vw.isOpened():
            raise IOError(f"无法创建视频文件：{self.tmp}")
        self.q: "queue.Queue" = queue.Queue(maxsize=32)
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self) -> None:
        while True:
            img = self.q.get()
            if img is None:
                break
            self.vw.write(img)

    def write(self, img: np.ndarray) -> None:
        self.q.put(img)

    def close(self) -> None:
        self.q.put(None)
        self.th.join()
        self.vw.release()
        if self.tmp != self.final:
            shutil.move(str(self.tmp), str(self.final))


class Summary:
    """导出结束后的真实统计（全部来自本次处理结果）。"""

    def __init__(self):
        self.n = 0
        self.status, self.direction, self.advisory = {}, {}, {}
        self.conf, self.heading, self.rejects = [], [], 0
        self.motion_valid,self.direction_sources = 0,{}
        self.turn_valid, self.turn_conf, self.turn_direction = 0, [], {}
        self.tm = {k: [] for k in TIMING_KEYS}

    def add(self, r: FrameResult, tm: dict) -> None:
        self.n += 1
        for d, k in ((self.status, r.road.status), (self.direction, r.steer.direction), (self.advisory, r.advisory.state)):
            d[k] = d.get(k, 0) + 1
        self.conf.append(r.road.confidence)
        self.motion_valid += int(r.motion.valid)
        turn = r.vehicle_turn
        self.turn_valid += int(turn.valid)
        self.turn_conf.append(turn.confidence)
        self.turn_direction[turn.direction] = self.turn_direction.get(turn.direction, 0) + 1
        source = r.steer.direction_source
        self.direction_sources[source] = self.direction_sources.get(source,0)+1
        self.heading.append(r.steer.road_heading_deg if r.road.status == "ok" else np.nan)
        self.rejects += "不一致" in r.road.reason
        for k in TIMING_KEYS:
            if k in tm:
                self.tm[k].append(tm[k])

    def to_dict(self) -> dict:
        n = max(self.n, 1)
        h = np.asarray(self.heading, float)
        dh = np.abs(np.diff(h))
        dh = dh[np.isfinite(dh)]
        return {
            "frames": self.n,
            "vehicle_turn_valid_ratio": round(self.turn_valid/n, 4),
            "vehicle_turn_confidence_mean": round(float(np.mean(self.turn_conf)), 4) if self.turn_conf else None,
            "vehicle_turn_direction_ratio": {k: round(v/n, 4) for k, v in self.turn_direction.items()},
            "motion_valid_ratio":round(self.motion_valid/n,4),
            "direction_source_ratio":{k:round(v/n,4) for k,v in self.direction_sources.items()},
            "status_ratio": {k: round(v / n, 4) for k, v in self.status.items()},
            "direction_ratio": {k: round(v / n, 4) for k, v in self.direction.items()},
            "advisory_ratio": {k: round(v / n, 4) for k, v in self.advisory.items()},
            "confidence_mean": round(float(np.mean(self.conf)), 4) if self.conf else None,
            "confidence_median": round(float(np.median(self.conf)), 4) if self.conf else None,
            "kf_reject_ratio": round(self.rejects / n, 4),
            "road_heading_frame_to_frame_abs_change_deg": {
                "median": round(float(np.median(dh)), 3) if len(dh) else None,
                "p95": round(float(np.percentile(dh, 95)), 3) if len(dh) else None},
            "timing_ms": {k: {"mean": round(float(np.mean(v)), 2), "p50": round(float(np.median(v)), 2),
                              "p95": round(float(np.percentile(v, 95)), 2)} for k, v in self.tm.items() if v},
        }


def export_session(cfg: dict, video_path: str | Path, out_dir: str | Path | None = None, start_s: float = 0.0,
                   end_s: float | None = None, write_video: bool | None = None, layers: dict | None = None,
                   progress=None, should_stop=None) -> tuple[Path, dict]:
    # Everything opened so far is closed when a later step fails (output folder exists, video file cannot be
    # created, ...): the pipeline's front-end process keeps its models on the GPU until it is closed.
    opened = contextlib.ExitStack()

    def keep(resource):
        opened.callback(resource.close)
        return resource

    try:
        src = keep(VideoSource(video_path))
        pipe = keep(Pipeline(cfg, video_path, src.width, src.height, front_process=True))
        rend = Renderer(pipe.cfg, pipe.cam)
        e = pipe.cfg["export"]
        write_video = bool(e["video"]) if write_video is None else write_video
        i0, i1 = frame_range(src, start_s, end_s)
        base = resolve_path(out_dir or e["out_dir"])
        folder = base / f"{Path(video_path).stem}_{time.strftime('%Y%m%d_%H%M%S')}_{i0}-{i1}"
        folder.mkdir(parents=True, exist_ok=False)
        fcsv = keep(FrameCSV(folder / "frames.csv", int(e["centerline_points"])))
        ocsv = keep(ObstacleCSV(folder / "obstacles.csv"))
        steering_csv = keep(SteeringCSV(folder / "steering.csv"))
        reference_csv = keep(ReferenceCSV(folder / "steering_reference.csv"))
        prediction_csv = keep(PredictionCSV(folder / "prediction.csv"))
        vout = (keep(VideoOut(folder / "annotated.mp4", src.fps, (src.width, src.height), e["fourcc"]))
                if write_video else None)
        summ = Summary()
        src.seek(i0)
        t_start = time.perf_counter()
        ahead = None
        while True:
            if should_stop and should_stop():
                log.info("导出被中止")
                break
            ta = time.perf_counter()
            idx, img = ahead if ahead is not None else src.read()
            ahead = None
            # seek() clamps to the last frame even when a recorded range starts past it.
            if img is None or idx >= i1 or (idx < i0 and getattr(src, "recorded_times", None) is not None):
                break
            # Decode the next frame first: its detector and segmentation then
            # run in the front-end process while this frame is finished.
            lookahead = None
            if idx + 1 < i1:
                ahead = src.read()
                if ahead[1] is not None:
                    lookahead = (ahead[0], src.time_of(ahead[0]), ahead[1])
                else:
                    ahead = None
            tb = time.perf_counter()
            r = pipe.process(idx, src.time_of(idx), img, lookahead)
            tm = {"decode": (tb - ta) * 1e3, **r.timing_ms}
            if vout:
                tc = time.perf_counter()
                vout.write(rend.draw(img, r, layers, total_ms=(tc - ta) * 1e3))
                tm["render"] = (time.perf_counter() - tc) * 1e3
            tm["total"] = (time.perf_counter() - ta) * 1e3
            fcsv.write(r, tm)
            steering_csv.write(r)
            reference_csv.write(r)
            prediction_csv.write(r)
            ocsv.write(r)
            summ.add(r, tm)
            if progress and (summ.n % 16 == 0 or idx + 1 >= i1):
                progress(idx + 1 - i0, i1 - i0, summ.n / max(time.perf_counter() - t_start, 1e-6))
    finally:
        opened.close()
    wall = time.perf_counter() - t_start
    meta = _meta(pipe, src, video_path, i0, i0 + summ.n, wall, write_video)
    with open(folder / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    summary = {**summ.to_dict(), "wall_time_s": round(wall, 2), "throughput_fps": round(summ.n / max(wall, 1e-6), 2)}
    with open(folder / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return folder, summary


def _meta(pipe: Pipeline, src: VideoSource, video_path, i0, i1, wall, write_video) -> dict:
    import torch
    import yaml

    cfg = {k: v for k, v in pipe.cfg.items() if not k.startswith("_")}
    return {
        "app": f"ruralav {__version__}", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": str(video_path), "video_fps": src.fps, "video_size": [src.width, src.height],
        "video_frames": src.frame_count, "seek_offset": src.seek_offset, "frame_range": [i0, i1],
        "annotated_video": write_video, "wall_time_s": round(wall, 2), "pipeline": pipe.describe(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "cuda": torch.cuda.is_available(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "opencv": cv2.__version__, "os": platform.platform()},
        "primary_angle_csv": "steering.csv",
        "angle_convention": "主读数vehicle_turn_angle_deg及steering_wheel_angle_deg：单位度，左正右负；优先传感器CSV，否则默认按当前可见道路引导的预瞄点计算方向盘建议转角i*atan(L*2y/(x²+y²))。suggested为建议、measured为传感器观测、estimated为兼容旧运动估计。参考车辆参数与相机地面原点近似未经本车标定；建议不是实测或执行指令。逐帧来源/定义见turn_angle_source、turn_angle_definition、steering_corridor_source及steering_wheel_measurement_kind。",
        "turn_angle_definition": TURN_ANGLE_DEFINITION,
        "local_turn_horizon_s": float(cfg.get("motion_tracking", {}).get("local_turn_horizon_s", 1.0)),
        "local_turn_window_s": "每帧实际连续观测时长，最大为local_turn_horizon_s；不按目标窗口外推，不填补未测运动",
        "recent_yaw_angle_deg": "最近local_turn_horizon_s秒内连续画面测得的车头偏转；是独立历史观测，不是道路所需航向参考；不可用留空",
        "turn_reference_columns": "turn_angle_source标识主角度来源；turn_reference_status标识建议或估计状态；turn_reference_raw_deg保留平滑前主角度；turn_preview_bearing_deg为道路或走廊预瞄点方位角，不是方向盘角；走廊米制预瞄点与曲率见steering_corridor_*；road_preview_angle_deg/road_preview_valid独立记录道路角。",
        "steering_wheel_model": cfg.get("steering_wheel", {}),
        "steering_wheel_noise_std_deg": "传播的观测噪声及模型噪声假设；不是经真值校准的误差界限，不包含未知车辆参数和侧滑的全部误差",
        "cumulative_yaw_angle_deg": "本次转弯内车头累计偏转，保留v0.9.5主读数定义；确认直行归零，跳转或长失效后重建；不是前轮或方向盘转角",
        "reference_csv": "steering_reference.csv",
        "prediction_csv": "prediction.csv",
        "road_guidance_definition": "road_guidance_*独立保存当前路面支持的空间引导，中心点和地面多边形单位米。保留完整参考车宽及余量；可见截面和内部像素必须有当前路面支持。partially_visible=1时侧缘超出相机横向视野，只绘可见部分，至少半幅截面及中心必须可见，不代表画外路面已确认。near_connected=1为当前远路缘至近段的几何连接，仍逐段复核当前路面，不填路面空洞。缺失不绘制过期走廊。distance_m为段弧长，lookahead_m为车头到目标的距离，不是未来3秒位移；不参与时间预测障碍物in_corridor判断。",
        "low_speed_corridor_definition": "低速转角需当前可靠运动、有效观测车速、噪声门控及多帧确认。真实时间预测在prediction_*列不延长；真实近处走廊不可见时，可另绘制明确标记的有限空间曲率预览。corridor_preview_*列独立保存预览距离、等效时间及几何，不参与障碍物in_corridor判断；prediction_polygon_px_json始终仅保存时间预测。",
        "prediction_definition": "从当前相机地面投影点开始，以当前原始偏航短窗响应和历史OSD车速恒定外推；连续近零偏航确认后快速回正。x前y左，单位米；带宽是显式车宽假设加余量，不是完整车身扫掠或可通行保证；道路参考线不参与预测，默认道路建议角另由road_guidance_*计算。",
        "wiper_prediction_bridge": "雨刷及离开后0.25秒恢复期，光流不足或双向创新待确认时，可按最近可靠运动模型最多0.18秒预测；source=wiper_short_motion_prediction。prediction_motion_observation_age_s从真实接受的观测计时且不自续，prediction_motion_observation_status区分missing与occlusion_rejected；原motion_valid和raw yaw保持原样。prediction_raw_speed_mps保留观测，prediction_speed_mps为模型实际使用的稳定车速，独立OSD样本键用于跳变确认。不是当帧运动测量。",
        "wiper_occlusion": pipe.wiper.describe(),
        "steering_reference": "预瞄角参考与 Pure Pursuit 前轮角各用独立有效标志；三点中值、1 Euro自适应低通、变化率与角加速度限制；前轮角仅标定且路径证据充分时输出；不是实测角或实车控制指令",
        "reference_validity": "valid列对应主方向盘角；道路建议在当前道路曲线或完整带宽无效、车速过低或置信度不足时留空，不回退旧运动估计；传感器只取不晚于当前帧的未过期样本，缺失不切到建议。历史偏航、运动预测与道路引导各自独立，不能混算角度误差；缺失/跳转/来源变更禁止连接曲线。",
        "units": "未标定时地面坐标单位 h=相机离地高度的倍数（尺度未知），仅角度可参考；标定后为米",
        "config_snapshot": yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
    }
