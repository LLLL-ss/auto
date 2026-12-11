"""配置加载：默认配置与用户配置深度合并；路径相对项目根目录解析。"""
from __future__ import annotations

import copy
import fnmatch
import logging
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(os.environ.get("RURALAV_RESOURCE_DIR", Path(__file__).resolve().parent.parent))
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
log = logging.getLogger(__name__)

_REQUIRED = [
    "device", "segmentation.backend", "segmentation.work_width", "segmentation.prob_threshold",
    "camera.hfov_deg", "camera.horizon_ratio", "road.scan_rows", "road.fit.x_min_h",
    "road.smoothing.q_sigma", "road.smoothing.r_floor_sigma", "road.smoothing.anchors_h", "road.confidence.low",
    "reference_path.mode",
    "steering.preview_distance_h", "steering.direction_signal", "obstacles.enabled",
    "advisory.stop_ttc_s", "export.out_dir", "gui.seek_warmup_frames",
]
_CHOICES = {
    "segmentation.backend": ("segformer", "twinlitenet"),
    "reference_path.mode": ("center", "keep_right"),
    "steering.direction_signal": ("road_heading", "preview_bearing"),
    "speed.source": ("constant", "osd_csv"),
}


class ConfigError(ValueError):
    """配置缺失或取值非法。"""


def validate_reference_scale(value) -> float:
    try:
        scale = float(value)
    except (ValueError, TypeError) as exc:
        raise ConfigError("参考距离比例必须是20%–200%的有限数值") from exc
    if not math.isfinite(scale) or not .2 <= scale <= 2.:
        raise ConfigError("参考距离比例必须在20%–200%之间")
    return scale


def save_reference_scale(value) -> None:
    """Persist the explicit display preference; never rewrite calibration data."""
    scale = validate_reference_scale(value)
    path = PROJECT_ROOT / "configs" / "distance_adjustment.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"reference_scale": scale}, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_steering_wheel_settings(options: dict) -> None:
    """Persist explicit vehicle/sensor settings independently of calibration."""
    if not isinstance(options, dict):
        raise ConfigError("方向盘配置必须为字典")
    validate_steering_wheel({"steering_wheel": options})
    path = PROJECT_ROOT / "configs" / "steering_wheel_adjustment.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def deep_merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"配置文件不存在：{path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是字典：{path}")
    return data


def get(cfg: dict, dotted: str, default: Any = ...) -> Any:
    """按 a.b.c 形式读取配置；缺失且未给默认值时报出清楚的错误。"""
    cur: Any = cfg
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            if default is ...:
                raise ConfigError(f"配置缺少字段：{dotted}")
            return default
        cur = cur[key]
    return cur


def resolve_path(p: str | Path) -> Path:
    """配置中的相对路径一律相对项目根目录。"""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = _load_yaml(DEFAULT_CONFIG)
    src = DEFAULT_CONFIG
    explicit_scale = False
    if path:
        p = Path(path)
        src = p.resolve() if p.exists() else PROJECT_ROOT / p
        overlay = _load_yaml(src)
        explicit_scale = src.resolve() != DEFAULT_CONFIG.resolve() and "reference_scale" in overlay.get("obstacles", {}).get("distance", {})
        cfg = deep_merge(cfg, overlay)
    adjustment = PROJECT_ROOT / "configs" / "distance_adjustment.json"
    if adjustment.exists() and not explicit_scale:
        try:
            saved = json.loads(adjustment.read_text(encoding="utf-8"))
            scale = validate_reference_scale(saved["reference_scale"])
        except (ValueError, TypeError, KeyError) as exc:
            raise ConfigError(f"参考距离设置无效：{adjustment}") from exc
        cfg["obstacles"]["distance"]["reference_scale"] = scale
    wheel_settings = PROJECT_ROOT / "configs" / "steering_wheel_adjustment.json"
    if wheel_settings.exists():
        try:
            saved = json.loads(wheel_settings.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                raise ValueError("方向盘配置必须为字典")
            cfg = deep_merge(cfg, {"steering_wheel": saved})
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"方向盘设置无效：{wheel_settings}") from exc
    cfg = deep_merge(cfg, overrides)
    validate_reference_scale(cfg.get("obstacles", {}).get("distance", {}).get("reference_scale", 1.))
    if os.environ.get("RURALAV_OUTPUT_DIR"):
        cfg["export"]["out_dir"] = os.environ["RURALAV_OUTPUT_DIR"]
    cfg["_config_path"] = str(src)
    for key in _REQUIRED:
        get(cfg, key)
    for key, choices in _CHOICES.items():
        val = get(cfg, key, None)
        if val is not None and val not in choices:
            raise ConfigError(f"配置 {key}={val!r} 非法，可选：{', '.join(choices)}")
    validate_steering(cfg)
    validate_motion(cfg)
    validate_prediction(cfg)
    validate_road_guidance(cfg)
    validate_steering_wheel(cfg)
    validate_wiper(cfg)
    validate_range_consistency(cfg)
    return cfg


def validate_steering_wheel(cfg):
    options = cfg.get("steering_wheel", {})
    if not isinstance(options, dict):
        raise ConfigError("steering_wheel 必须为字典")
    ranges = {"wheelbase_m": (1.5, 5.), "steering_ratio": (5., 30.),
              "min_speed_mps": (.2, 10.), "min_motion_confidence": (0., 1.),
              "straight_deg": (0., 15.), "max_gap_s": (.05, 1.),
              "sensor_max_age_s": (0., 2.), "sensor_std_deg": (.01, 30.),
              "sensor_time_offset_s": (-86400., 86400.),
              "filter_min_cutoff_hz": (.1, 20.), "filter_max_cutoff_hz": (.1, 30.),
              "filter_beta": (0., 1.), "outlier_sigma": (2., 20.),
              "aggregation_window_s": (.05, .3), "filter_derivative_tau_s": (.02, .5),
              "model_speed_tau_s": (.01, 2.), "model_max_speed_accel_mps2": (.1, 20.),
              "model_speed_jump_mps": (.1, 20.), "model_speed_confirm_s": (.05, 2.),
              "filter_quality_floor": (.05, 1.), "model_rate_limit_deg_s": (10., 2000.),
              "model_acceleration_limit_deg_s2": (50., 20000.),
              "model_startup_window_s": (0., .5),
              "max_abs_angle_deg": (30., 2160.)}
    for key, (low, high) in ranges.items():
        if key not in options or (key in ("wheelbase_m", "steering_ratio") and options[key] is None):
            continue
        try:
            value = float(options[key])
            valid = not isinstance(options[key], bool) and math.isfinite(value) and low <= value <= high
        except (ValueError, TypeError):
            valid = False
        if not valid:
            raise ConfigError(f"steering_wheel.{key} 必须在{low}–{high}之间")
    if float(options.get("filter_max_cutoff_hz", 2.)) < float(options.get("filter_min_cutoff_hz", .8)):
        raise ConfigError("方向盘滤波最大截止频率不得小于最小值")
    for key in ("enabled", "parameters_estimated"):
        if key in options and not isinstance(options[key], bool):
            raise ConfigError(f"steering_wheel.{key} 必须为布尔值")
    if options.get("sensor_sign", 1) not in (-1, 1) or isinstance(options.get("sensor_sign"), bool):
        raise ConfigError("steering_wheel.sensor_sign 必须为1或-1（转换为左正右负）")
    if options.get("sensor_csv") is not None and not isinstance(options["sensor_csv"], str):
        raise ConfigError("steering_wheel.sensor_csv 必须为文件路径或null")
    if options.get("sensor_video_stem") is not None and not isinstance(options["sensor_video_stem"], str):
        raise ConfigError("steering_wheel.sensor_video_stem 必须为录像名或null")
    if options.get("mode", "corridor") not in ("corridor", "kinematic"):
        raise ConfigError("steering_wheel.mode 必须为corridor或kinematic")
    corridor = options.get("corridor_control", {})
    if not isinstance(corridor, dict):
        raise ConfigError("steering_wheel.corridor_control 必须为字典")
    if not isinstance(corridor.get("enabled", True), bool):
        raise ConfigError("steering_wheel.corridor_control.enabled 必须为布尔值")
    if not isinstance(corridor.get("single_verge_evidence_score", True), bool):
        raise ConfigError("steering_wheel.corridor_control.single_verge_evidence_score 必须为布尔值")
    if not isinstance(corridor.get("corroborated_bend", False), bool):
        raise ConfigError("steering_wheel.corridor_control.corroborated_bend 必须为布尔值")
    if not isinstance(corridor.get("straight_zero_enabled", True), bool):
        raise ConfigError("steering_wheel.corridor_control.straight_zero_enabled 必须为布尔值")
    _validate_numeric_ranges(corridor, "steering_wheel.corridor_control", {
        "lookahead_time_s": (.1, 5.), "min_lookahead_m": (.5, 30.), "max_lookahead_m": (.5, 60.),
        "tracking_tau_s": (.01, 1.), "return_tau_s": (.01, 1.),
        "target_median_window_s": (0., 2.), "return_median_window_s": (0., 2.),
        "turn_rate_limit_deg_s": (5., 500.), "return_rate_limit_deg_s": (5., 1000.),
        "turn_acceleration_limit_deg_s2": (20., 5000.), "return_acceleration_limit_deg_s2": (20., 10000.),
        "straight_enter_deg": (0., 45.), "straight_exit_deg": (0., 45.),
        "straight_zero_confirm_s": (.05, .5),
        "min_confidence": (0., 1.), "min_speed_mps": (.2, 10.),
        "max_gap_s": (.05, 1.), "max_abs_angle_deg": (30., 1080.), "wiper_release_s": (0., .5)})
    if float(corridor.get("min_lookahead_m", 3.)) > float(corridor.get("max_lookahead_m", 12.)):
        raise ConfigError("走廊预瞄距离最大值不得小于最小值")
    entry = corridor.get("entry", {})
    if not isinstance(entry, dict) or not isinstance(entry.get("enabled", False), bool):
        raise ConfigError("steering_wheel.corridor_control.entry 必须为含布尔enabled的字典")
    _validate_numeric_ranges(entry, "steering_wheel.corridor_control.entry", {
        "window_s": (0., 1.), "guard_s": (0., 1.), "floor": (0., 1.), "median_window_s": (0., 2.),
        "tau_s": (0., 2.), "rate_limit_deg_s": (0., 2000.), "acceleration_limit_deg_s2": (0., 20000.)})
    fusion = corridor.get("bend_fusion", {})
    if not isinstance(fusion, dict) or not isinstance(fusion.get("enabled", True), bool):
        raise ConfigError("steering_wheel.corridor_control.bend_fusion 必须为含布尔enabled的字典")
    _validate_numeric_ranges(fusion, "steering_wheel.corridor_control.bend_fusion", {
        "band_deg": (.5, 20.), "motion_hold_s": (0., 2.), "motion_median_window_s": (0., 3.), "turn_floor": (0., 1.), "release_window_s": (0., 2.), "release_ratio": (.1, 1.), "release_persist_s": (0., 4.), "release_guard_s": (0., 5.), "min_speed_mps": (.5, 10.),
        "band_half_width_m": (0., 3.)})
    if float(corridor.get("straight_exit_deg", 8.)) > float(corridor.get("straight_enter_deg", 10.)):
        raise ConfigError("走廊转向退出门槛不得高于进入门槛")
    low_speed = corridor.get("low_speed", {})
    if not isinstance(low_speed, dict) or not isinstance(low_speed.get("enabled", True), bool):
        raise ConfigError("steering_wheel.corridor_control.low_speed 必须为含布尔enabled的字典")
    _validate_numeric_ranges(low_speed, "steering_wheel.corridor_control.low_speed", {
        "min_speed_mps": (.3, 2.), "min_confidence": (.45, 1.), "max_uncertainty_deg": (1., 45.),
        "confirm_s": (.05, .5), "window_s": (.1, 1.), "tracking_tau_s": (.05, 1.),
        "speed_std_mps": (.05, .5)})
    if float(low_speed.get("confirm_s", .12)) > float(low_speed.get("window_s", .30)):
        raise ConfigError("低速转角确认时间不得超过观测窗口")
    if float(low_speed.get("min_speed_mps", .8)) >= float(corridor.get("min_speed_mps", 2.)):
        raise ConfigError("低速转角最低车速必须低于正常分支最低车速")


def _validate_numeric_ranges(options, prefix, ranges):
    for key, (low, high) in ranges.items():
        if key not in options:
            continue
        try:
            value = float(options[key])
            valid = not isinstance(options[key], bool) and math.isfinite(value) and low <= value <= high
        except (ValueError, TypeError):
            valid = False
        if not valid:
            raise ConfigError(f"{prefix}.{key} 必须在{low}–{high}之间")


def validate_road_guidance(cfg):
    options = cfg.get("road_guidance", {})
    if not isinstance(options, dict):
        raise ConfigError("road_guidance 必须为字典")
    if not isinstance(options.get("enabled", True), bool):
        raise ConfigError("road_guidance.enabled 必须为布尔值")
    if not isinstance(options.get("allow_side_clipping", True), bool):
        raise ConfigError("road_guidance.allow_side_clipping 必须为布尔值")
    if not isinstance(options.get("topology_reasoning", False), bool):
        raise ConfigError("road_guidance.topology_reasoning 必须为布尔值")
    _validate_numeric_ranges(options, "road_guidance", {
        "min_speed_mps": (.2, 5.), "min_confidence": (.2, 1.), "confirm_s": (.1, .3),
        "min_length_m": (1., 15.), "preview_distance_m": (2., 20.),
        "lookahead_time_s": (.5, 5.), "max_distance_m": (5., 60.),
        "width_m": (.5, 4.), "margin_m": (0., 1.),
        "max_lateral_adjustment_m": (0., 3.), "min_visible_height_ratio": (.01, .5),
        "geometry_tau_s": (0., .5), "lateral_continuity_weight": (0., 5.),
        "ego_anchor_weight": (0., 5.), "near_connection_max_gap_m": (0., 60.),
        "geometry_turn_curvature_1pm": (.001, .1), "source_max_start_gap_m": (2., 20.),
        "endpoint_tau_s": (0., 1.), "confirmation_recovery_s": (0., .3),
        "wiper_bridge_max_age_s": (0., .2), "wiper_bridge_min_visible_fraction": (.3, 1.),
    })
    maximum = float(options.get("max_distance_m", 25.))
    if maximum < float(options.get("min_length_m", 3.)):
        raise ConfigError("road_guidance.max_distance_m 不得小于 min_length_m")
    if float(options.get("preview_distance_m", 8.)) > maximum:
        raise ConfigError("road_guidance.preview_distance_m 不得超过 max_distance_m")
    anchor = options.get("vehicle_anchor", {})
    if anchor is None:
        anchor = {}
    if not isinstance(anchor, dict):
        raise ConfigError("road_guidance.vehicle_anchor 必须为字典")
    for key in ("enabled", "motion_fallback", "turn_hold", "lock_base", "extend_with_previous"):
        if not isinstance(anchor.get(key, True), bool):
            raise ConfigError(f"road_guidance.vehicle_anchor.{key} 必须为布尔值")
    _validate_numeric_ranges(anchor, "road_guidance.vehicle_anchor", {
        "blend_m": (.5, 30.), "tau_s": (0., 1.), "bottom_row_ratio": (.8, 1.),
        "station_m": (.05, 1.), "fallback_min_speed_mps": (.5, 10.),
        "fallback_max_confidence": (.1, 1.), "off_road_run": (1, 20),
        "motion_weight": (0., 1.), "motion_full_until_m": (0., 100.), "motion_zero_at_m": (1., 200.),
        "motion_median_window_s": (0., 2.),
        "heading_tau_s": (0., 2.), "hold_min_yaw_deg_s": (1., 60.), "hold_entry_s": (0., 2.),
        "hold_max_s": (0., 20.), "hold_distance_m": (3., 30.), "hold_max_confidence": (.05, 1.),
        "coast_s": (0., 2.), "hold_min_near_pavement": (0., 1.), "length_median_frames": (1, 9), "length_grow_mps": (1., 200.),
        "length_shrink_mps": (1., 400.), "near_min_support": (.5, 1.), "object_gap_m": (0., 5.),
        "object_min_length_m": (.5, 10.), "low_speed_trim_mps": (0., 5.)})


def validate_range_consistency(cfg):
    obstacles = cfg.get("obstacles", {})
    options = obstacles.get("distance", {}).get("track_consistency", {})
    if options is None:
        options = {}
    if not isinstance(options, dict) or not isinstance(options.get("enabled", True), bool):
        raise ConfigError("obstacles.distance.track_consistency 必须为含布尔enabled的字典")
    if not isinstance(options.get("taper_borrowed_depth", False), bool):
        raise ConfigError("obstacles.distance.track_consistency.taper_borrowed_depth 必须为布尔值")
    _validate_numeric_ranges(options, "obstacles.distance.track_consistency", {
        "depth_ratio_prior": (.3, 3.), "ratio_min_samples": (1, 50), "level_tau_s": (.05, 10.),
        "free_tau_s": (.05, 10.), "level_clip": (.01, 1.), "persist_frames": (1, 60),
        "max_scale_step": (.01, 1.), "scale_tau_s": (0., 2.), "coast_s": (0., 2.),
        "range_hysteresis": (0., .5), "ratio_max_ground_m": (5., 500.)})
    if not isinstance(obstacles.get("background_shift", False), bool):
        raise ConfigError("obstacles.background_shift 必须为布尔值")
    instant = obstacles.get("instant_near", {})
    if instant is None:
        instant = {}
    if not isinstance(instant, dict) or not isinstance(instant.get("enabled", True), bool):
        raise ConfigError("obstacles.instant_near 必须为含布尔enabled的字典")
    _validate_numeric_ranges(instant, "obstacles.instant_near", {
        "min_conf": (.2, 1.), "bottom_ratio": (.2, 1.), "height_ratio": (.02, 1.)})
    jump = cfg.get("gui", {}).get("jump_seconds", 2.)
    if isinstance(jump, bool) or not isinstance(jump, (int, float)) or not .05 <= float(jump) <= 600.:
        raise ConfigError("gui.jump_seconds 必须为 0.05–600 之间的数值")


def validate_wiper(cfg):
    options = cfg.get("wiper", {})
    if not isinstance(options, dict):
        raise ConfigError("wiper 必须为字典")
    if not isinstance(options.get("enabled", True), bool):
        raise ConfigError("wiper.enabled 必须为布尔值")
    _validate_numeric_ranges(options, "wiper", {
        "work_width": (160., 1920.), "dark_threshold": (5., 150.), "min_dark_drop": (5., 100.),
        "min_span_ratio": (.3, .95), "min_temporal_fraction": (.05, .9),
        "max_band_height_ratio": (.05, .6), "dilation_px": (0., 20.), "max_gap_s": (.05, 1.),
        "max_coverage": (.05, .65), "max_slope": (0., 1.), "min_changed_area_ratio": (.001, .2),
        "road_prior_max_age_s": (.01, .35), "reference_max_age_s": (.01, .5)})


def validate_prediction(cfg):
    options = cfg.get("prediction", {})
    if not isinstance(options.get("enabled", True), bool):
        raise ConfigError("prediction.enabled 必须为布尔值")
    if options.get("speed_source", "osd_csv") not in ("osd_csv", "constant"):
        raise ConfigError("prediction.speed_source 必须为osd_csv或constant")
    ranges = {"horizon_s": (.1, 5.), "max_heading_change_deg": (1., 85.),
              "max_distance_m": (1., 100.), "width_m": (.5, 4.), "margin_m": (0., 2.),
              "min_motion_confidence": (0., 1.), "speed_max_age_s": (.1, 5.), "recover_max_jump_kmh": (1., 100.),
              "wiper_bridge_max_age_s": (0., .2), "wiper_recovery_s": (0., .5)}
    for key, (low, high) in ranges.items():
        if key not in options:
            continue
        try:
            value = float(options[key])
            valid = math.isfinite(value) and low <= value <= high
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ConfigError(f"prediction.{key} 必须在{low}–{high}之间")
    response = options.get("response", {})
    if not isinstance(response, dict):
        raise ConfigError("prediction.response 必须为字典")
    if not isinstance(response.get("enabled", True), bool):
        raise ConfigError("prediction.response.enabled 必须为布尔值")
    _validate_numeric_ranges(response, "prediction.response", {
        "aggregation_window_s": (.02, .5), "turn_tau_s": (.01, 1.), "return_tau_s": (.01, 1.),
        "straight_rate_deg_s": (.01, 2.), "straight_confirm_s": (.02, .5),
        "innovation_gate_deg_s": (.5, 90.), "innovation_confirm_s": (.01, .5), "max_gap_s": (.05, 1.),
        "wiper_innovation_gate_deg_s": (.1, 20.), "wiper_innovation_confirm_s": (.01, .2),
        "wiper_aggregation_window_s": (.02, .5), "wiper_tau_s": (.01, 1.),
        "wiper_consensus_span_s": (.05, .3), "wiper_consensus_window_s": (.1, .5),
        "wiper_consensus_relative_spread": (.1, 1.)})
    if float(response.get("wiper_consensus_span_s", .10)) > float(response.get("wiper_consensus_window_s", .30)):
        raise ConfigError("prediction.response 的运动共识确认时长不能超过共识窗口")
    preview = options.get("low_speed_preview", {})
    if not isinstance(preview, dict) or not isinstance(preview.get("enabled", True), bool):
        raise ConfigError("prediction.low_speed_preview 必须为含布尔enabled的字典")
    _validate_numeric_ranges(preview, "prediction.low_speed_preview", {
        "min_speed_mps": (.3, 2.), "max_speed_mps": (.5, 3.), "min_confidence": (.45, 1.),
        "max_yaw_std_deg_s": (.01, .5),
        "max_distance_m": (3., 15.), "max_equivalent_horizon_s": (3., 10.),
        "max_heading_change_deg": (5., 60.), "min_visible_height_ratio": (.01, .25)})
    if float(preview.get("min_speed_mps", .8)) >= float(preview.get("max_speed_mps", 2.)):
        raise ConfigError("低速预览最高车速必须高于最低车速")


def validate_motion(cfg):
    if not isinstance(cfg.get("parallel_motion", True), bool):
        raise ConfigError("parallel_motion 必须为布尔值")
    if not isinstance(cfg.get("frontend_motion", True), bool):
        raise ConfigError("frontend_motion 必须为布尔值")
    motion = cfg.get("motion_tracking", {})
    if "local_turn_horizon_s" in motion:
        try:
            horizon = float(motion["local_turn_horizon_s"])
            valid_horizon = math.isfinite(horizon) and .1 <= horizon <= 5.
        except (TypeError, ValueError):
            valid_horizon = False
        if not valid_horizon:
            raise ConfigError("motion_tracking.local_turn_horizon_s 必须在0.1–5秒之间")
    for key in ("turn_release_fast_s", "turn_release_fast_min_peak_deg_s", "turn_release_fast_peak_fraction"):
        if key not in motion:
            continue
        try:
            value = float(motion[key])
            valid = math.isfinite(value) and (value >= 0 if key == "turn_release_fast_s" else value > 0)
            if key == "turn_release_fast_peak_fraction":
                valid = valid and value <= 1.
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ConfigError(f"motion_tracking.{key} 无效")


def validate_steering(cfg):
    s = cfg["steering"]
    preview = s.get("road_preview", {})
    ranges = {"horizon_s": (.1, 5.), "min_distance_h": (1., 60.), "max_distance_h": (1., 60.),
              "fallback_distance_h": (1., 60.), "tangent_window_h": (.25, 10.), "min_confidence": (0., 1.),
              "straight_deg": (0., 15.), "min_pavement_support": (.5, 1.), "max_gap_s": (.05, 1.)}
    for key, (low, high) in ranges.items():
        if key not in preview:
            continue
        try:
            number = float(preview[key])
            valid = math.isfinite(number) and low <= number <= high
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ConfigError(f"steering.road_preview.{key} 必须在{low}–{high}之间")
    if not (float(preview.get("min_distance_h", 6.)) <= float(preview.get("fallback_distance_h", 16.))
            <= float(preview.get("max_distance_h", 25.))):
        raise ConfigError("道路预瞄距离须满足 min <= fallback <= max")
    if not isinstance(preview.get("enabled", True), bool):
        raise ConfigError("steering.road_preview.enabled 必须为布尔值")
    f = s.get("reference_filter", {})
    for key, value in [(k, s[k]) for k in ("command_rate_limit_deg_s", "command_acceleration_limit_deg_s2") if k in s] + [
        ("reference_filter."+k, v) for k, v in f.items()]:
        allow_zero = key in ("reference_filter.beta", "reference_filter.deadband_deg")
        try:
            number = float(value)
            valid = math.isfinite(number) and (number >= 0 if allow_zero else number > 0)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ConfigError(f"转向配置 {key} 必须为有限{'非负' if allow_zero else '正'}数")
    if float(f.get("max_cutoff_hz", 8.)) < float(f.get("min_cutoff_hz", 1.)):
        raise ConfigError("reference_filter.max_cutoff_hz 不得小于 min_cutoff_hz")
    for key in ("command_min_confidence", "reference_min_bilateral", "reference_max_inferred_fraction"):
        try:
            valid = math.isfinite(float(s.get(key, .5))) and 0 <= float(s.get(key, .5)) <= 1
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ConfigError(f"{key} 必须在 [0,1] 内")
    pp = s["pure_pursuit"]
    try:
        values = [float(pp[k]) for k in ("k_lookahead_s", "ld_min_m", "ld_max_m")]
        valid = all(math.isfinite(v) and v > 0 for v in values) and values[2] >= values[1]
    except (TypeError, ValueError, KeyError):
        valid = False
    if not valid:
        raise ConfigError("Pure Pursuit 预瞄参数必须为有限正数，且 ld_max_m >= ld_min_m")


def with_detector_size(cfg: dict, size: int | None) -> dict:
    """One-run override; a matching camera profile must not silently undo the CLI choice."""
    if size is None:
        return cfg
    if type(size) is not int or size < 32 or size % 32:
        raise ConfigError("检测输入尺寸须为 32 的正整数倍")
    out = copy.deepcopy(cfg)
    out['obstacles']['imgsz'] = size
    for profile in out.get('camera_profiles') or []:
        if 'imgsz' in profile.get('obstacles', {}):
            profile['obstacles']['imgsz'] = size
    return out


def apply_camera_profile(cfg: dict, video_path: str | Path) -> tuple[dict, str]:
    """按视频文件名匹配 camera_profiles，返回合并后的配置和档案名。"""
    name = Path(video_path).name
    for prof in cfg.get("camera_profiles") or []:
        if any(fnmatch.fnmatch(name, pat) for pat in prof.get("match", [])):
            over = {k: v for k, v in prof.items() if k not in ("name", "match")}
            return deep_merge(cfg, over), str(prof.get("name", "?"))
    return cfg, "默认"


def resolve_device(cfg: dict) -> str:
    import torch
    import cv2

    want = str(cfg.get("device", "auto")).lower()
    threads = int(cfg.get("torch_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    cv_threads = int(cfg.get("opencv_threads", 4))
    if cv_threads >= 0:
        cv2.setNumThreads(cv_threads)
    if want == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if want == "cuda":
        log.warning("配置要求使用 CUDA，但当前不可用，改用 CPU")
    return "cpu"
