"""配置加载：默认配置与用户配置深度合并；路径相对项目根目录解析。"""
from __future__ import annotations

import copy
import fnmatch
import logging
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .vehicle import protocol

PROJECT_ROOT = Path(os.environ.get("RURALAV_RESOURCE_DIR", Path(__file__).resolve().parent.parent))
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
LIVE_VEHICLE_CONFIG = DEFAULT_CONFIG.with_name("live_vehicle.yaml")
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


def vehicle_settings_path() -> Path:
    """Vehicle link settings saved from the GUI or `main.py vehicle setup`."""
    return PROJECT_ROOT / "configs" / "vehicle_adjustment.json"


def carla_vehicle_settings_path() -> Path:
    """Vehicle settings for the explicit local CARLA profile, isolated from real vehicle settings."""
    return vehicle_settings_path().with_name("vehicle_carla_adjustment.json")


def _config_source(path: str | Path | None) -> Path:
    if not path:
        return DEFAULT_CONFIG
    source = Path(path)
    if source.exists():
        return source.resolve()
    # Older launcher shortcuts used absolute paths at the project root. Only
    # redirect those three missing files, before choosing the settings store.
    project = PROJECT_ROOT.parent.parent
    if (source.is_absolute() and source.parent == project / "CARLA"
            and source.name in ("client_lane.yaml", "client_vision.yaml", "client_carla.yaml")):
        moved = project / "09_模拟软件" / "CARLA" / source.name
        if moved.is_file():
            return moved
    return PROJECT_ROOT / source


def _uses_carla_navigation(overlay: dict) -> bool:
    vehicle = overlay.get("vehicle", {})
    return isinstance(vehicle, dict) and vehicle.get("carla_navigation") is True


def _uses_local_lane(overlay: dict) -> bool:
    vehicle = overlay.get("vehicle", {})
    return isinstance(vehicle, dict) and vehicle.get("carla_local_lane") is True


def _uses_live_camera(overlay: dict) -> bool:
    vehicle = overlay.get('vehicle', {})
    return isinstance(vehicle, dict) and vehicle.get('live_camera') is True


def carla_live_vehicle(vehicle: dict) -> bool:
    return vehicle.get('carla_navigation') is True or vehicle.get('carla_local_lane') is True


def camera_vision_active(cfg: dict) -> bool:
    """Live capture timing only. Visual decisions must also run on recordings."""
    return cfg.get("live", {}).get("active") is True


def carla_special_perception(vehicle: dict) -> bool:
    # The vision client shares the non-navigation adapter, not the lane-only estimator.
    return carla_live_vehicle(vehicle) and not vehicle.get('carla_live_vision')


def carla_lane_detector(cfg: dict) -> bool:
    # Keep the legacy API for older clients. No mode selects the old lane-only estimator.
    return False


def _profile_overlay(source: Path) -> dict:
    # Passing the default path explicitly must not apply all defaults a second time over saved settings.
    overlay = {} if source.resolve() == DEFAULT_CONFIG.resolve() else _load_yaml(source)
    vehicle = overlay.get("vehicle", {})
    if not isinstance(vehicle, dict):
        raise ConfigError("vehicle 必须为字典")
    # A quoted flag must never fall through to the physical vehicle's settings.
    for key in ("live_camera", "carla_navigation", "carla_local_lane", "carla_live_vision"):
        if type(vehicle.get(key, False)) is not bool:
            raise ConfigError(f"vehicle.{key} 须为布尔值")
    return overlay


def _profile_settings_path(overlay: dict, *, for_read: bool = False) -> Path:
    if _uses_live_camera(overlay):
        path = vehicle_settings_path().with_name('vehicle_live_adjustment.json')
        # Until the first save, inherit the previous camera connection and operator settings.
        return vehicle_settings_path() if for_read and not path.exists() else path
    if _uses_local_lane(overlay):
        if overlay['vehicle'].get('carla_live_vision') is True:
            return vehicle_settings_path().with_name('vehicle_carla_vision_adjustment.json')
        return vehicle_settings_path().with_name('vehicle_carla_lane_adjustment.json')
    if _uses_carla_navigation(overlay):
        return carla_vehicle_settings_path()
    return vehicle_settings_path()


def vehicle_settings_path_for_config(path: str | Path | None = None) -> Path:
    """Return the independent settings file selected by an explicit profile."""
    return _profile_settings_path(_profile_overlay(_config_source(path)))


def vehicle_history_path() -> Path:
    """Local list of vehicle endpoints used by the connection settings dialog."""
    return PROJECT_ROOT / "configs" / "vehicle_history.json"


def load_vehicle_history() -> list[dict]:
    """Return valid endpoints with the most recently used address first."""
    path = vehicle_history_path()
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(entries, list):
        return []
    valid = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        kind, host, port = entry.get("kind"), entry.get("host"), entry.get("port")
        if (kind not in ("tcp", "udp", "http_relay") or not isinstance(host, str) or not host.strip()
                or any(char.isspace() for char in host) or type(port) is not int or not 1 <= port <= 65535):
            continue
        auto_id = entry.get("auto_id", 255)
        if isinstance(auto_id, bool) or not isinstance(auto_id, (str, int)) or not str(auto_id).isalnum():
            auto_id = 255
        endpoint = {"kind": kind, "host": host.strip(), "port": port, "auto_id": auto_id}
        if endpoint not in valid:
            valid.append(endpoint)
    return valid[:20]


def save_vehicle_history(entries: list[dict]) -> None:
    """Validate and atomically persist the recent connection endpoints."""
    if not isinstance(entries, list):
        raise ConfigError("车辆地址历史必须是列表")
    normalized = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ConfigError("车辆地址历史项必须为字典")
        kind, host, port = entry.get("kind"), entry.get("host"), entry.get("port")
        auto_id = entry.get("auto_id", 255)
        if (kind not in ("tcp", "udp", "http_relay") or not isinstance(host, str) or not host.strip()
                or any(char.isspace() for char in host) or type(port) is not int or not 1 <= port <= 65535
                or isinstance(auto_id, bool) or not isinstance(auto_id, (str, int))
                or not str(auto_id).isalnum() or len(str(auto_id)) > 16):
            raise ConfigError("车辆地址历史项的方式、主机、端口或车辆编号无效")
        endpoint = {"kind": kind, "host": host.strip(), "port": port, "auto_id": auto_id}
        if endpoint not in normalized:
            normalized.append(endpoint)
    path = vehicle_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(normalized[:20], ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def record_vehicle_endpoint(options: dict) -> list[dict]:
    """Remember an address when the operator attempts to connect to it."""
    link = options.get("transport", {})
    endpoint = {"kind": link.get("kind"), "host": link.get("host"), "port": link.get("port"),
                "auto_id": link.get("auto_id", 255)}
    entries = [endpoint] + [item for item in load_vehicle_history() if item != endpoint]
    save_vehicle_history(entries)
    return entries[:20]


def save_vehicle_settings(options: dict, config_path: str | Path | None = None) -> None:
    """Persist vehicle link settings chosen in the GUI or on the command line.

    Only the given keys change; they are applied over the default `vehicle` section on load.
    """
    if not isinstance(options, dict):
        raise ConfigError("车辆接入配置必须为字典")
    if "carla_live_vision" in options:
        raise ConfigError("vehicle.carla_live_vision 只能由 CARLA 配置文件启用")
    if "carla_local_lane" in options:
        raise ConfigError("vehicle.carla_local_lane 只能由 CARLA 配置文件启用")
    if "carla_navigation" in options:
        raise ConfigError("vehicle.carla_navigation 只能由 CARLA 配置文件启用")
    if "live_camera" in options:
        raise ConfigError("vehicle.live_camera 只能由实时画面配置文件启用")
    source = _config_source(config_path)
    overlay = _profile_overlay(source)
    path = _profile_settings_path(overlay)
    previous = _profile_settings_path(overlay, for_read=True)
    saved = {}
    if previous.exists():
        try:
            saved = json.loads(previous.read_text(encoding="utf-8"))
        except ValueError:
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
    merged = deep_merge(saved, options)
    defaults = _load_yaml(DEFAULT_CONFIG).get("vehicle", {})
    vehicle = deep_merge(defaults, overlay.get('vehicle', {}))
    # Ordinary explicit YAML wins over saved values on the next load.
    # Refuse a conflicting edit before touching the shared settings.
    if (overlay and not carla_live_vehicle(vehicle) and not _uses_live_camera(overlay)
            and isinstance(options.get('throttle'), dict)):
        fixed = overlay.get('vehicle', {}).get('throttle', {})
        if any(k in fixed and fixed[k] != v for k, v in options['throttle'].items()):
            raise ConfigError(f'当前 YAML 已指定油门参数，请在该文件中调整或切换默认配置。文件为 {source}')
        validate_vehicle({'vehicle': deep_merge(defaults, merged)})
    validate_vehicle({"vehicle": deep_merge(vehicle, merged)})
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def live_road_model_path() -> Path:
    return PROJECT_ROOT / "configs" / "live_road_model.json"


def load_live_road_model() -> str:
    """实时相机、录像和仿真共用的分割模型，独立于车辆参数。"""
    path = live_road_model_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _load_yaml(DEFAULT_CONFIG)["segmentation"]["backend"]
    except (OSError, ValueError) as exc:
        raise ConfigError(f"无法读取道路识别模型设置：{path}") from exc
    if not isinstance(data, dict) or data.get("backend") not in _CHOICES["segmentation.backend"]:
        raise ConfigError(f"道路识别模型设置无效：{path}")
    return data["backend"]


def save_live_road_model(backend: str) -> None:
    if backend not in _CHOICES["segmentation.backend"]:
        raise ConfigError(f"不支持的道路识别模型：{backend}")
    path = live_road_model_path()
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps({"backend": backend}) + "\n", encoding="utf-8")
    temporary.replace(path)


def live_settings_path() -> Path:
    return PROJECT_ROOT / "configs" / "live_adjustment.json"


def save_live_settings(options: dict) -> None:
    """保存“打开实时画面”对话框的选择（来源、车速、录制等），下次打开时作为默认值。"""
    path = live_settings_path()
    keep = {k: v for k, v in (options or {}).items() if k != "active"}
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def deep_merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@lru_cache(maxsize=1)
def _parse_defaults(text: str):
    """Cache only the bundled YAML parse, keyed by exact content."""
    return yaml.safe_load(text)


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"配置文件不存在：{path}")
    # 手工改过的配置文件写错了（括号没配对、缩进用了制表符、另存成了别的编码）：说清楚是哪个文件、哪一行，
    # 不把解析库的错误原样抛给调用方（它们只处理 ConfigError）。
    try:
        with open(path, encoding="utf-8") as f:
            # Every profile starts from a mutable tree. Always reread the file
            # and isolate even nested values before applying any adjustments.
            data = (copy.deepcopy(_parse_defaults(f.read())) if path == DEFAULT_CONFIG
                    else yaml.safe_load(f)) or {}
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"第 {mark.line + 1} 行第 {mark.column + 1} 列：" if mark is not None else ""
        raise ConfigError(f"配置文件格式错误（YAML）：{path}，{where}{getattr(exc, 'problem', None) or exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"配置文件不是 UTF-8 编码，无法读取：{path}（请用 UTF-8 编码保存）") from exc
    except OSError as exc:
        raise ConfigError(f"配置文件无法读取：{path}：{exc}") from exc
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


def _apply_recording_inference(cfg: dict, preset: dict, overrides: dict | None) -> None:
    """Apply offline model choices, retaining only the leaves to restore for live capture."""
    allowed = {
        "segmentation": {"refinement": {"enabled": None},
                         "segformer": {"model_dir": None, "input_size": None}},
        "obstacles": {"imgsz": None, "distance": {"metric_depth": {"enabled": None}}},
    }

    def apply(target, values, schema, explicit):
        if not isinstance(values, dict) or values.keys() - schema.keys():
            raise ConfigError("recording_inference 仅支持录像模型、输入尺寸、复核和深度开关")
        previous = {}
        for key, value in values.items():
            if schema[key] is not None:
                previous[key] = apply(target[key], value, schema[key], explicit.get(key, {}))
            elif key not in explicit:
                previous[key], target[key] = target[key], value
        return previous

    cfg["_capture_inference"] = apply(cfg, preset, allowed, overrides or {})


def capture_config(cfg: dict) -> dict:
    """Copy a playback configuration for a camera session, preserving device constraints."""
    out = copy.deepcopy(cfg)
    restore = out.pop("_capture_inference", None)
    if restore:
        out = deep_merge(out, restore)
        _apply_device_options(out)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = _load_yaml(DEFAULT_CONFIG)
    src = _config_source(path)
    overlay = _profile_overlay(src)
    carla_navigation = _uses_carla_navigation(overlay)
    local_lane = _uses_local_lane(overlay)
    live_camera = _uses_live_camera(overlay)
    separate_profile = carla_navigation or local_lane or live_camera
    explicit_scale = False
    vehicle_settings = _profile_settings_path(overlay, for_read=True)
    saved_vehicle = {}
    if vehicle_settings.exists():
        # Dedicated launch profiles restore the operator's settings over their YAML defaults.
        try:
            saved_vehicle = json.loads(vehicle_settings.read_text(encoding="utf-8"))
            if not isinstance(saved_vehicle, dict):
                raise ValueError("车辆接入配置必须为字典")
            if not separate_profile:
                cfg = deep_merge(cfg, {"vehicle": saved_vehicle})
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"车辆接入设置无效：{vehicle_settings}") from exc
    live_settings = live_settings_path()
    # A saved USB camera name also selects calibration and road overrides.
    # Never apply those capture settings to a different, simulated camera.
    if not (carla_navigation or local_lane) and live_settings.exists():
        # “打开实时画面”对话框上次的选择；命令行给的配置文件仍然优先。
        try:
            saved = json.loads(live_settings.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg = deep_merge(cfg, {"live": saved})
        except ValueError:
            pass                    # 只是上次的界面选择：坏了就用默认值，不阻止启动
    # Select the same model even when a camera is opened in the file viewer.
    # Explicit experiment profiles and call-site overrides keep precedence.
    if (not (overrides or {}).get('segmentation', {}).get('backend')
            and not overlay.get('segmentation', {}).get('backend')
            and (separate_profile or live_road_model_path().is_file())):
        cfg["segmentation"]["backend"] = load_live_road_model()
    if overlay:
        explicit_scale = "reference_scale" in overlay.get("obstacles", {}).get("distance", {})
        cfg = deep_merge(cfg, overlay)
    if separate_profile:
        cfg = deep_merge(cfg, {"vehicle": saved_vehicle})
    # Only the active capture session can supply live observations. Stored
    # preferences still provide defaults when the next camera is opened.
    cfg["live"].pop("active", None)
    cfg['vehicle']['carla_navigation'] = carla_navigation
    cfg['vehicle']['carla_local_lane'] = local_lane
    cfg['vehicle']['live_camera'] = live_camera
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
    cfg.pop("_capture_inference", None)
    if "recording_inference" in cfg:
        preset = cfg.pop("recording_inference")
        if not camera_vision_active(cfg):
            _apply_recording_inference(cfg, preset, overrides)
    if cfg['vehicle'].get('carla_navigation') is not carla_navigation:
        raise ConfigError('vehicle.carla_navigation 只能由 CARLA 配置文件启用')
    if cfg['vehicle'].get('carla_live_vision', False) is not overlay.get('vehicle', {}).get('carla_live_vision', False):
        raise ConfigError('vehicle.carla_live_vision 只能由 CARLA 配置文件启用')
    if cfg['vehicle'].get('carla_local_lane') is not local_lane:
        raise ConfigError('vehicle.carla_local_lane 只能由 CARLA 配置文件启用')
    if cfg['vehicle'].get('live_camera') is not live_camera:
        raise ConfigError('vehicle.live_camera 只能由实时画面配置文件启用')
    validate_reference_scale(cfg.get("obstacles", {}).get("distance", {}).get("reference_scale", 1.))
    if os.environ.get("RURALAV_OUTPUT_DIR"):
        cfg["export"]["out_dir"] = os.environ["RURALAV_OUTPUT_DIR"]
    cfg["_config_path"] = str(src)
    cfg["device"] = _device_name(cfg.get("device", "auto"))
    # A deployment selects its accelerator once, independently of the camera
    # or vehicle profile. Explicit YAML/CLI devices keep precedence.
    if cfg["device"] == "auto" and os.environ.get("RURALAV_DEVICE"):
        cfg["device"] = _device_name(os.environ["RURALAV_DEVICE"])
    _apply_device_options(cfg)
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
    validate_vehicle(cfg)
    return cfg


def validate_vehicle(cfg):
    """Limits from the vehicle AT protocol are enforced here, before any command can be built."""
    options = cfg.get("vehicle")
    if options is None:
        return
    sections = ("transport", "timing", "throttle", "brake", "steering", "advisory_map", "log")
    if not isinstance(options, dict) or not all(isinstance(options.get(key), dict) for key in sections):
        raise ConfigError(f"vehicle 必须为字典，并包含 {', '.join(sections)}")
    link, gas, steering = options["transport"], options["throttle"], options["steering"]
    for prefix, section, key in (("vehicle", options, "enabled"), ("vehicle", options, "hold_at_zero_speed"),
                                 ("vehicle", options, "carla_navigation"),
                                 ("vehicle.transport", link, "dry_run"),
                                 ("vehicle.timing", options["timing"], "park_on_link_restore"),
                                 ("vehicle.throttle", gas, "tap_brake_on_slow"),
                                 ("vehicle.steering", steering, "invert"),
                                 ("vehicle.steering", steering, "hysteresis_reversal_only"),
                                 ("vehicle.steering", steering, "set_before_start"),
                                 ("vehicle.log", options["log"], "enabled"),
                                 ("vehicle.log", options["log"], "precision_columns"),
                                 ("vehicle.log", options["log"], "frame_rows")):
        if not isinstance(section.get(key), bool):
            raise ConfigError(f"{prefix}.{key} 必须为布尔值")
    if link.get("kind") not in ("udp", "tcp", "http_relay"):
        raise ConfigError("vehicle.transport.kind 必须为 udp、tcp 或 http_relay")
    if not isinstance(link.get("host"), str) or not link["host"].strip() or any(c.isspace() for c in link["host"]):
        raise ConfigError("vehicle.transport.host 必须为主机名或 IP 地址")
    if type(link.get("port")) is not int or not 1 <= link["port"] <= 65535:
        raise ConfigError("vehicle.transport.port 必须为 1–65535 的整数")
    api_host = link.get("control_api_host", "")
    if not isinstance(api_host, str) or any(c.isspace() for c in api_host):
        raise ConfigError("vehicle.transport.control_api_host 必须为空或主机名 / IP 地址")
    api_port = link.get("control_api_port", 8090)
    if type(api_port) is not int or not 1 <= api_port <= 65535:
        raise ConfigError("vehicle.transport.control_api_port 必须为 1–65535 的整数")
    carla_navigation = options["carla_navigation"]
    live_camera = options.get('live_camera', False)
    if type(live_camera) is not bool or (live_camera and carla_live_vehicle(options)):
        raise ConfigError('vehicle.live_camera 须为布尔值且不能和 CARLA 模式同时启用')
    if type(options.get('carla_local_lane', False)) is not bool:
        raise ConfigError('vehicle.carla_local_lane 须为布尔值')
    vision = options.get('carla_live_vision', False)
    if type(vision) is not bool or (vision and not options.get('carla_local_lane')):
        raise ConfigError('实时视觉仿真只能使用无导航的本机 CARLA 车端')
    if carla_live_vehicle(options) and (api_host not in ('', '127.0.0.1') or api_port != 28090):
        raise ConfigError('CARLA 仿真控制接口仅允许 127.0.0.1:28090')
    if options.get('carla_local_lane'):
        if carla_navigation or (link['kind'], link['host'], link['port']) != ('tcp', '127.0.0.1', 28002):
            raise ConfigError('相机跟线仅用于关闭路线规划的本机 CARLA 适配器 TCP 127.0.0.1:28002')
    if carla_navigation and (link["kind"] != "tcp" or link["host"] != "127.0.0.1" or link["port"] != 28002):
        raise ConfigError("vehicle.carla_navigation 仅允许 TCP 127.0.0.1:28002 的本机 CARLA 适配器")
    auto_id = link.get("auto_id")
    if isinstance(auto_id, bool) or not isinstance(auto_id, (int, str)) or not str(auto_id).isalnum() \
            or len(str(auto_id)) > 16:
        raise ConfigError("vehicle.transport.auto_id 必须为不超过 16 位的数字或字母编号")
    if link.get("line_ending") not in ("cr", "crlf"):
        raise ConfigError("vehicle.transport.line_ending 必须为 cr 或 crlf")
    def required(section, keys):
        # A missing number fails the range check instead of being skipped.
        return {key: section.get(key, math.nan) for key in keys}

    _validate_numeric_ranges(required(link, ("timeout_s", "return_delay_s")), "vehicle.transport",
                             {"timeout_s": (.1, 10.), "return_delay_s": (0., 5.)})
    timing_ranges = {"gear_interval_s": (.5, 5.), "start_delay_s": (.5, 5.), "command_interval_s": (.02, 2.),
                     "watchdog_s": (.2, 10.), "video_gap_s": (.2, 10.), "retry_s": (.1, 10.),
                     "status_interval_s": (0., 60.), "resume_delay_s": (0., 60.), "steer_timeout_s": (0., 60.)}
    _validate_numeric_ranges(required(options["timing"], timing_ranges), "vehicle.timing", timing_ranges)
    _validate_numeric_ranges(required(gas, ("interval_s",)), "vehicle.throttle", {"interval_s": (.05, 5.)})
    steering_ranges = {"units_per_front_wheel_deg": (.01, 30.), "interval_s": (.05, 5.), "hysteresis_units": (0., .49)}
    _validate_numeric_ranges(required(steering, steering_ranges), "vehicle.steering", steering_ranges)
    throttle_min = (protocol.LIVE_THROTTLE_MIN if live_camera else
                    protocol.THROTTLE_START_FLOOR + 1 if carla_navigation else protocol.THROTTLE_ACTIVE_MIN)
    integers = (("vehicle.throttle.active_min", gas.get("active_min"), throttle_min, 170),
                ("vehicle.throttle.cruise", gas.get("cruise"), throttle_min, 253),
                ("vehicle.throttle.slow", gas.get("slow"), throttle_min, 253),
                # 松开油门在协议里只有 254 一个值：小于 254 时停车、刹车等待、滑行都会留着油门。
                ("vehicle.throttle.released", gas.get("released"), 254, 254),
                # 起步固定 AT+C200。行驶中的 AT+Y 有独立下限，254 专用于松油门。
                ("vehicle.throttle.floor", gas.get("floor"), gas.get("active_min", math.nan), 200),
                ("vehicle.throttle.step", gas.get("step"), 1, 50),
                ("vehicle.brake.hold", options["brake"].get("hold"), 1, 254),
                ("vehicle.timing.estop_repeat", options["timing"].get("estop_repeat"), 1, 5),
                ("vehicle.steering.max_units", steering.get("max_units"), 1, 30),
                ("vehicle.steering.step_units", steering.get("step_units"), 1, 30))
    for name, value, low, high in integers:
        if type(value) is not int or not low <= value <= high:
            raise ConfigError(f"{name} 必须为 {low}–{high} 的整数")
    if not gas["floor"] <= gas["cruise"] <= gas["slow"] <= 253:
        raise ConfigError("vehicle.throttle 须满足 floor ≤ cruise ≤ slow ≤ 253（活动油门数值越小驱动力越大；254 为松油门）")
    accept = steering.get("accept")
    if not isinstance(accept, list) or not accept or not set(accept) <= {"suggested", "measured", "estimated"}:
        raise ConfigError("vehicle.steering.accept 必须为 suggested、measured、estimated 的非空列表")
    if steering.get("angle") not in ("filtered", "shown"):
        raise ConfigError("vehicle.steering.angle 必须为 filtered（滤波目标）或 shown（界面显示的建议角）")
    band = steering.get("center_band_units", math.nan)
    if band is not None:
        numbers = (isinstance(band, list) and len(band) == 2
                   and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in band))
        if not numbers or not 0. < band[1] < band[0] <= 1.:
            raise ConfigError("vehicle.steering.center_band_units 必须为 null 或 [离开回正的门限, 回到回正的门限]，"
                              "满足 0 < 回到 < 离开 ≤ 1")
    modes = ("cruise", "slow", "coast", "hold", "estop")
    for state, mode in options["advisory_map"].items():
        if state not in ("CRUISE", "SLOW", "LOST", "PASS", "WAIT", "STOP") or mode not in modes:
            raise ConfigError(f"vehicle.advisory_map 的 {state}: {mode} 非法；行驶方式可选：{', '.join(modes)}")
    # The file viewer can open a live camera without switching vehicle profiles.
    mapping = options["advisory_map"]
    if (any(mapping.get(state) not in ("hold", "estop") for state in ("LOST", "PASS", "WAIT"))
            or mapping.get("STOP") != "estop"):
        raise ConfigError("vehicle.advisory_map 中 LOST、PASS、WAIT 只能用 hold 或 estop，STOP 必须用 estop")
    if not isinstance(options["log"].get("dir"), str) or not options["log"]["dir"].strip():
        raise ConfigError("vehicle.log.dir 必须为目录路径")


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
    support = corridor.get("motion_support", {})
    if not isinstance(support, dict) or not isinstance(support.get("enabled", False), bool):
        raise ConfigError("steering_wheel.corridor_control.motion_support 必须为含布尔enabled的字典")
    _validate_numeric_ranges(support, "steering_wheel.corridor_control.motion_support", {
        "window_s": (.05, 2.), "agree_deg": (0., 45.), "agree_share": (0., 1.), "disagree_deg": (.1, 90.),
        "disagree_share": (0., 2.), "noise_sigmas": (0., 6.), "guarded_max": (0., 1.)})
    if (float(support.get("agree_deg", 3.)) >= float(support.get("disagree_deg", 12.))
            or float(support.get("agree_share", .10)) > float(support.get("disagree_share", .40))):
        raise ConfigError("实测转向印证的一致门槛须小于不一致门槛")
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
    wording = options.get("wording", {})
    if not isinstance(wording, dict):
        raise ConfigError("steering_wheel.wording 必须为字典")
    from .planning.turn_wording import validate as validate_wording
    try:
        validate_wording(wording)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    tip = (cfg.get("advisory") or {}).get("tip", {})
    if tip is None:
        tip = {}
    if not isinstance(tip, dict):
        raise ConfigError("advisory.tip 必须为字典")
    from .planning.driving_tip import validate as validate_tip
    try:
        validate_tip(tip)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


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
        "max_gap_s": (.05, 1.), "window_s": (.1, 2.),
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
    display = options.get("display_filter", {})
    if display is None:
        display = {}
    if not isinstance(display, dict):
        raise ConfigError("road_guidance.display_filter 必须为字典")
    from .planning.corridor_display import validate as validate_display
    try:
        validate_display(display)
    except ValueError as error:
        raise ConfigError(str(error)) from None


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
    klass = obstacles.get("classification", {}) or {}
    hold = klass.get("hold_frames", 0)
    if isinstance(hold, bool) or type(hold) is not int or not 0 <= hold <= 30:
        raise ConfigError("obstacles.classification.hold_frames 必须为 0–30 的整数（0 = 不保持）")
    _validate_numeric_ranges(klass, "obstacles.classification", {"hold_gap_s": (.05, 5.)})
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
    out.get('_capture_inference', {}).get('obstacles', {}).pop('imgsz', None)
    for profile in out.get('camera_profiles') or []:
        if 'imgsz' in profile.get('obstacles', {}):
            profile['obstacles']['imgsz'] = size
    return out


def apply_camera_profile(cfg: dict, video_path: str | Path) -> tuple[dict, str]:
    """按视频文件名匹配 camera_profiles，返回合并后的配置和档案名。"""
    name = Path(video_path).name
    for prof in cfg.get("camera_profiles") or []:
        if any(fnmatch.fnmatch(name, pat) for pat in prof.get("match", [])):
            # The capture and vehicle have already been selected. A matching
            # filename must not change their identity or replace live input
            # with a recording's steering/speed log after live_config().
            over = {k: v for k, v in prof.items() if k not in ("name", "match", "live", "vehicle")}
            if camera_vision_active(cfg):
                over.pop("speed", None)
                if not cfg["live"].get("pipelined", False):
                    over.pop("frontend_process", None)
                for section, key in (("camera", "auto_horizon"), ("steering_wheel", "sensor_csv"),
                                     ("prediction", "osd_csv")):
                    if section in over:
                        over[section] = {k: v for k, v in over[section].items() if k != key}
            # A camera can select a device only while the deployment is still on auto.
            if cfg.get("device", "auto") != "auto":
                over.pop("device", None)
            elif "device" in over:
                over["device"] = _device_name(over["device"])
            merged = deep_merge(cfg, over)
            _apply_device_options(merged)
            return merged, str(prof.get("name", "?"))
    return cfg, "默认"


def _device_name(value) -> str:
    name = str(value).strip().lower()
    if not re.fullmatch(r"auto|cpu|cuda|npu(?::[0-9]+)?", name):
        raise ConfigError(f"device={value!r} 无效，可选 auto、cpu、cuda、npu 或 npu:编号")
    return "npu:0" if name == "npu" else name


def _apply_device_options(cfg: dict) -> None:
    """Keep NPU execution compatible after each overlay, preserving model enable flags."""
    if not isinstance(cfg.get("parallel_npu_depth", False), bool):
        raise ConfigError("parallel_npu_depth 必须为布尔值")
    if not cfg.get("device", "auto").startswith("npu:"):
        return
    cfg["frontend_process"] = False
    cfg["segmentation"]["segformer"].update(fp16=False, cuda_graph=False)
    obstacles = cfg["obstacles"]
    obstacles.update(fp16=False, cuda_graph=False)
    obstacles["hazards"].update(cuda_only=False, fp16=False)
    obstacles["distance"]["metric_depth"].update(
        cuda_only=False, half=False, attention="eager", depth_only=True, cuda_graph=False)


def npu_runtime():
    """Load the extension only for NPU inference, including the depth worker."""
    import torch
    import torch_npu

    runtime = getattr(torch_npu, "npu", None)
    return torch.npu if runtime is None else runtime


def configure_opencv(cfg: dict) -> None:
    """Apply the camera worker's thread budget after detector imports, before workers start."""
    import cv2

    threads = int(cfg.get("opencv_threads", 4))
    if threads >= 0 and cv2.getNumThreads() != max(1, threads):
        cv2.setNumThreads(threads)


def resolve_device(cfg: dict) -> str:
    import torch

    want = _device_name(cfg.get("device", "auto"))
    threads = int(cfg.get("torch_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    configure_opencv(cfg)
    if want == "cpu":
        return "cpu"
    if want.startswith("npu:"):
        try:
            npu = npu_runtime()
            index = int(want.split(":")[1])
            if not npu.is_available() or index >= npu.device_count():
                raise ConfigError(f"未找到可见的昇腾设备 {want}")
            npu.set_device(index)
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            raise ConfigError(f"{want} 初始化失败，请核对驱动、CANN、PyTorch 和 torch_npu：{exc}") from exc
        return f"npu:{index}"
    if torch.cuda.is_available():
        return "cuda"
    if want == "cuda":
        raise ConfigError("当前 CUDA 不可用，如允许 CPU 推理请显式选择 auto 或 cpu")
    return "cpu"
