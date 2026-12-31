"""CARLA-backed serial device for the existing AT-protocol vehicle server."""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import rules
from .net import split_lines
from .carla_route import MAX_ROUTE_GAP_M, LaneRoute
from .carla_obstacles import LaneSignals, ParkedCars
from .carla_path import annotate_path
from .carla_curves import BendLimit, creep_throttle
from .carla_traffic import annotate_traffic, ShapeCatalog, approach_limit
from types import SimpleNamespace
from itertools import islice

log = logging.getLogger(__name__)

DEFAULT_CARLA_ROOT = Path(__file__).resolve().parents[2] / "09_模拟软件" / "CARLA_0.9.16"
THROTTLE_CAP = 0.25
STEER_CAP = 0.70
TAP_BRAKE_S = 0.18
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOV_DEG = 100
INITIAL_FRAME_TIMEOUT_S = 15.0
ROUTE_TARGET_SPEED_MIN_KMH = 6.0
ROUTE_TARGET_SPEED_MAX_KMH = 35.0
ROUTE_SAMPLE_RESOLUTION_M = 2.0


def _camera_sensor_tick_s() -> float:
    """Zero requests every world frame. Standalone servers keep their 30 Hz default."""
    try:
        fps = int(os.environ.get('RURALAV_CAMERA_FPS', '30'))
    except ValueError:
        log.warning('RURALAV_CAMERA_FPS 无效，CARLA 相机回退到 30 Hz')
        fps = 30
    return 0. if fps == 0 else 1. / max(5, min(30, fps))


@dataclass
class ProtocolState:
    gear: str = "N"
    throttle: int = rules.VALUE_MAX
    brake: int = 200
    steer: int = 0
    estopped: bool = False
    tap_until: float = 0.0
    collision_latched: bool = False
    bend_until: float = 0.0
    vision_tl14: bool = False

    @property
    def steering_scale(self):
        # Match the vision client protocol scale without increasing MKZ steering lock.
        return 5.25 if self.vision_tl14 else 1.

    def in_bend(self, units):
        return abs(units) >= (8 if self.vision_tl14 else 2)


def throttle_fraction(value: int, active_min: int = rules.THROTTLE_ACTIVE_MIN) -> float:
    """Conservative simulation-only mapping; the real actuator scale is uncalibrated."""
    if value >= rules.VALUE_MAX:
        return 0.0
    active = max(active_min, min(value, rules.THROTTLE_ACTIVE_MAX))
    return max(0.0, min(THROTTLE_CAP,
                        (rules.VALUE_MAX - active) / (rules.VALUE_MAX - active_min)
                        * THROTTLE_CAP))


def steer_fraction(units: int) -> float:
    """CARLA positive steer is right; this project's AT protocol uses left-positive."""
    return max(-STEER_CAP, min(STEER_CAP, -int(units) / rules.STEER_MAX * STEER_CAP))


def apply_protocol_command(state: ProtocolState, command: rules.Cmd, now: float) -> None:
    if command.kind == "status":
        return
    if command.kind == "gear":
        state.gear = command.gear or "N"
        if state.gear == "N":
            state.throttle = rules.VALUE_MAX
        state.estopped = False
    elif command.kind == "start":
        state.throttle, state.brake, state.estopped = command.value or 200, 0, False
    elif command.kind == "throttle":
        state.throttle = command.value if command.value is not None else rules.VALUE_MAX
        if state.throttle != rules.VALUE_MAX:
            state.estopped = False
    elif command.kind == "brake":
        state.brake = command.value or 0
    elif command.kind == "tap":
        state.tap_until = now + TAP_BRAKE_S
    elif command.kind == "estop":
        state.gear, state.throttle, state.brake, state.steer = "N", rules.VALUE_MAX, rules.VALUE_MAX, 0
        state.estopped = True
    elif command.kind == "steer":
        if state.gear == 'D':
            if state.in_bend(state.steer) and not state.in_bend(command.value or 0):
                state.bend_until = max(state.bend_until, now + .4)
        state.steer = command.value or 0


def local_lane_throttle(value: int) -> float:
    """Simulation only. Keep measured MKZ anchors at Y200 (.40) and Y216 (.35)."""
    if value <= 200:
        # The old plateau made all stronger user-selected forward targets
        # indistinguishable. Limit the extension to .05 above the start value.
        return .4 + .05 * (200 - max(rules.THROTTLE_ACTIVE_MIN, value)) / (200 - rules.THROTTLE_ACTIVE_MIN)
    if value <= 216:
        return .4 - (value - 200) * .05 / 16.
    return .35 * max(0., (rules.VALUE_MAX - value) / (rules.VALUE_MAX - 216))


def control_values(state: ProtocolState, now: float, *, local_lane: bool = False, speed_kmh=0.) -> dict:
    brake = state.brake / rules.VALUE_MAX
    if now < state.tap_until:
        brake = max(brake, 0.35)
    allowed = state.gear in ("D", "R") and not state.estopped and brake == 0
    throttle = local_lane_throttle if local_lane and state.gear == 'D' else throttle_fraction
    requested_throttle = throttle(state.throttle) if allowed else 0.0
    if local_lane and state.gear == 'D':
        try:
            measured_speed = float(speed_kmh)
        except (TypeError, ValueError):
            measured_speed = math.nan
        if not math.isfinite(measured_speed):
            allowed, brake = False, 1.0
        elif local_lane:
            # Every camera-controlled CARLA profile shares the same speed cap,
            # regardless of the steering scale used on the wire.
            turn = abs(state.steer) / state.steering_scale * 5.25
            limit = max(4.5, 10. - .20 * max(0, turn - 5) - .10 * max(0, turn - 16))
            cap = max(0., .36 + .08 * (limit - measured_speed))
            requested_throttle = min(requested_throttle, cap)
            if turn >= 2. and measured_speed > limit + 1.:
                brake = max(brake, min(.35, .06 * (measured_speed - limit - 1.)))
                requested_throttle = 0.
        elif state.in_bend(state.steer) or now < state.bend_until:
            requested_throttle = min(requested_throttle, creep_throttle(measured_speed))
            if state.in_bend(state.steer) and measured_speed > 8.:
                brake = max(brake, min(.35, .06 * (measured_speed - 8.)))
    return {
        "throttle": requested_throttle if allowed else 0.0,
        "brake": max(brake, 1.0 if state.estopped else 0.0),
        "steer": steer_fraction(state.steer) / state.steering_scale,
        "reverse": state.gear == "R",
        "gear": {"N": 0, "D": 1, "R": -1}.get(state.gear, 0),
    }


def _load_carla():
    configured_root = os.environ.get("RURALAV_CARLA_ROOT")
    carla_root = Path(configured_root).expanduser().resolve() if configured_root else DEFAULT_CARLA_ROOT
    carla_site = carla_root / "PythonAPI" / "site-packages"
    if carla_site.is_dir():
        sys.path.insert(0, str(carla_site))
    navigation_source = carla_root / "runtime" / "PythonAPI" / "carla"
    if navigation_source.is_dir():
        sys.path.insert(0, str(navigation_source))
    try:
        import carla
    except ImportError as exc:
        raise RuntimeError(
            f"找不到 CARLA Python API。请确认 {carla_site} 中安装了与当前 Python "
            "版本匹配的 CARLA wheel。"
        ) from exc
    return carla


class _FrameHub:
    def __init__(self):
        self.condition = threading.Condition()
        self.jpeg = b""
        self.sequence = 0
        self.last_frame_at = 0.0
        self.max_gap_s = 0.0

    def publish(self, jpeg: bytes) -> None:
        with self.condition:
            now = time.monotonic()
            if self.sequence:
                self.max_gap_s = max(self.max_gap_s, now - self.last_frame_at)
            self.jpeg = jpeg
            self.sequence += 1
            self.last_frame_at = now
            self.condition.notify_all()

    def info(self):
        with self.condition:
            age = None if not self.sequence else max(0.0, time.monotonic() - self.last_frame_at)
            return self.sequence, age

    def after(self, sequence: int, timeout: float = 1.0):
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.sequence <= sequence:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return sequence, b""
                self.condition.wait(remaining)
            return self.sequence, self.jpeg


@dataclass(frozen=True)
class _AgentVehicle:
    """Reuse a single actor's immutable cuboid. Forward live state to CARLA."""

    _actor: object
    bounding_box: object

    def __getattr__(self, name):
        return getattr(self._actor, name)


class _FrameRecorder:
    """Write the already published JPEG off the simulator's sensor thread."""

    def __init__(self, directory):
        self.directory = directory
        self.pending = deque(maxlen=256)
        self.condition = threading.Condition()
        self.closed = False
        self.dropped = 0
        self.worker = threading.Thread(target=self._write, name='carla-capture', daemon=True)
        self.worker.start()

    def submit(self, frame, jpeg):
        with self.condition:
            if not self.closed and len(self.pending) < self.pending.maxlen:
                self.pending.append((frame, jpeg))
                self.condition.notify()
                return
            self.dropped += 1
            first = self.dropped == 1
        if first:
            log.warning('CARLA 录像队列已满或关闭，第 %s 帧未保存', frame)

    def info(self):
        with self.condition:
            return len(self.pending), self.dropped

    def _write(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                # Count the in-flight image until its file has closed.
                frame, jpeg = self.pending[0]
            failed = False
            path = self.directory / f'{frame:010d}.jpg'
            temporary = path.with_suffix('.jpg.part')
            try:
                if temporary.write_bytes(jpeg) != len(jpeg):
                    raise OSError('JPEG write incomplete')
                temporary.replace(path)
            except OSError:
                failed = True
                log.exception('CARLA 录像第 %s 帧写盘失败', frame)
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    log.warning('CARLA 录像临时文件未能清理 %s', temporary)
            with self.condition:
                self.pending.popleft()
                self.dropped += int(failed)

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.worker.join(timeout=8.)
        pending, dropped = self.info()
        if pending or dropped:
            log.warning('CARLA 录像共 %d 帧未保存，另有 %d 帧写盘未完成', dropped, pending)


class _StreamServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class CarlaSerialDevice:
    """Implements the SerialLink device shape while driving a CARLA ego vehicle."""

    def __init__(self, host: str = "127.0.0.1", rpc_port: int = 2000, map_name: str = "Town10HD_Opt",
                 stream_host: str = "127.0.0.1", stream_port: int = 18080,
                 watchdog_s: float = 2.0, spawn_index: int | None = None,
                 route_enabled: bool = False, capture_dir: str | Path | None = None, *, local_lane: bool = False):
        if not isinstance(map_name, str) or not re.fullmatch(r'Town[0-9]{2}(?:HD)?(?:_Opt)?', map_name):
            raise ValueError('请使用 CARLA 城镇地图短名，例如 Town07 或 Town10HD_Opt')
        if local_lane and (route_enabled or host != '127.0.0.1' or stream_host != '127.0.0.1'
                           or rpc_port != 2000 or stream_port != 18080):
            raise ValueError('相机跟线仅支持本机默认仿真端口，须关闭地图规划')
        self.local_lane = local_lane
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("CARLA 摄像头适配需要已安装 Pillow") from exc
        self.image_module = Image
        self.carla = _load_carla()
        self.host, self.rpc_port = host, int(rpc_port)
        self.spawn_index = None if spawn_index is None else int(spawn_index)
        self.route_enabled = bool(route_enabled)
        self.capture_dir = Path(capture_dir) if capture_dir else None
        if self.capture_dir is not None:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
        self._telemetry_path = (self.capture_dir / "telemetry.csv") if self.capture_dir else None
        self._telemetry_file = None
        self._telemetry_writer = None
        self._last_telemetry_at = 0.0
        self.stream_host, self.stream_port = stream_host, int(stream_port)
        self.watchdog_s = max(0.5, float(watchdog_s))
        # Both camera sessions advertise the same wire scale and use the
        # same full-chroma JPEG stream, including after a map/mode switch.
        self.state = ProtocolState(vision_tl14=bool(route_enabled or local_lane))
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._out = bytearray()
        self._stop = threading.Event()
        self._created_at = 0.0
        self._backend_error = ""
        self._last_activity = time.monotonic()
        self._watchdog_fired = False
        self._watchdog_count = 0
        self._frames = _FrameHub()
        self._recorder = None
        self.client = self.carla.Client(self.host, self.rpc_port)
        self.client.set_timeout(60.0)
        self.vehicle = None
        self.camera = None
        self.collision_sensor = None
        self._agent = None
        self._route = None
        self._target_speed = 0.0
        self._route_total = 0
        self._route_target_index = None
        self._route_visited_segments: set[tuple[int, int, int]] = set()
        self._route_id = 0
        self._route_error = ""
        self._route_block = "none"
        self._signal_debug = {}
        self._stopped_light_id = None
        self._braking_light_id = None
        self._last_control = {"throttle": 0.0, "brake": 1.0, "steer": 0.0}
        self._collision_count = 0
        self._last_collision = ""
        self.stream = None
        self._scene_history = deque(maxlen=96)
        self._tick_id = None
        self._shapes = ()
        self._shape_thread = None
        try:
            self.world = self.client.get_world()
            self.world.wait_for_tick(60.0)
            self.map = self.world.get_map()
            if self.map.name.rsplit("/", 1)[-1] != map_name:
                self.world = self.client.load_world(map_name)
                self.world.wait_for_tick(60.0)
                self.map = self.world.get_map()
            self.map_name = self.map.name.rsplit("/", 1)[-1]
            if self.map_name != map_name:
                raise RuntimeError(f'CARLA 期望地图 {map_name}，实际加载了 {self.map_name}')
            self.vehicle = self._spawn_vehicle()
            self._lane_signals = LaneSignals(self.world, self.vehicle) if self.route_enabled else None
            self._parked_cars = (ParkedCars(self.carla, self.world, self.map, self.vehicle, CAMERA_FOV_DEG)
                                 if self.route_enabled else None)
            if self.capture_dir is not None:
                self._recorder = _FrameRecorder(self.capture_dir)
            if self.route_enabled:
                self._configure_navigation()
            self.camera = self._spawn_camera()
            self.collision_sensor = self._spawn_collision_sensor()
            self._created_at = time.monotonic()
            self.stream = self._start_stream()
        except Exception:
            self._stop.set()
            if self.stream is not None:
                try:
                    self.stream.shutdown()
                    self.stream.server_close()
                except Exception:  # noqa: BLE001
                    pass
            self._destroy_actors()
            raise
        self._wheel_reading = None
        self._wheel_thread = None
        if self.state.vision_tl14:
            self._wheel_thread = threading.Thread(target=self._sample_wheels, name="wheel-feedback", daemon=True)
            self._wheel_thread.start()
        self._control_thread = threading.Thread(target=self._control_loop, name="carla-control", daemon=True)
        self._control_thread.start()

    def _straight_ahead_m(self, transform):
        """Prefer a clear first 100 m. Only use local waypoint geometry at spawn."""
        lane = self.map.get_waypoint(transform.location, project_to_road=False)
        # Town06 has a 184 m straight that ends without a successor.
        if lane is None or lane.is_junction or not lane.next(200.):
            return -1
        yaw = lane.transform.rotation.yaw
        for distance in range(10, 101, 10):
            ahead = lane.next(distance)
            if len(ahead) != 1 or ahead[0].is_junction:
                return distance - 10
            if abs((ahead[0].transform.rotation.yaw - yaw + 180) % 360 - 180) > 5:
                return distance - 10
        return 100

    def _spawn_vehicle(self):
        library = self.world.get_blueprint_library()
        try:
            blueprint = library.find("vehicle.lincoln.mkz_2020")
        except Exception:  # noqa: BLE001 - use an available vehicle on custom maps
            vehicles = sorted(library.filter("vehicle.*"), key=lambda item: item.id)
            if not vehicles:
                raise RuntimeError("CARLA 当前地图没有可用车辆蓝图")
            blueprint = vehicles[0]
        blueprint.set_attribute("role_name", "ruralav_ego")
        points = self.map.get_spawn_points()
        if self.spawn_index is None:
            indices = sorted(range(len(points)), key=lambda i: self._straight_ahead_m(points[i]), reverse=True)
        else:
            if not 0 <= self.spawn_index < len(points):
                raise RuntimeError(
                    f"CARLA 地图 {self.map.name} 只有 {len(points)} 个车辆生成点，"
                    f"编号 {self.spawn_index} 超出范围"
                )
            indices = [self.spawn_index]
            if not self.local_lane:
                indices.extend(i for i in range(len(points)) if i != self.spawn_index)
        for index in indices:
            vehicle = self.world.try_spawn_actor(blueprint, points[index])
            if vehicle is not None:
                self.spawn_index = index
                vehicle.set_autopilot(False)
                return vehicle
        raise RuntimeError("CARLA 地图没有空闲生成点；请重启 CARLA 或更换地图")

    def _spawn_camera(self):
        blueprint = self.world.get_blueprint_library().find("sensor.camera.rgb")
        self.camera_supersample = 2 if os.environ.get("RURALAV_CARLA_SUPERSAMPLE") == "2" else 1
        width, height = CAMERA_WIDTH * self.camera_supersample, CAMERA_HEIGHT * self.camera_supersample
        blueprint.set_attribute("image_size_x", str(width))
        blueprint.set_attribute("image_size_y", str(height))
        blueprint.set_attribute("fov", str(CAMERA_FOV_DEG))
        self.camera_sensor_tick_s = _camera_sensor_tick_s()
        blueprint.set_attribute("sensor_tick", str(self.camera_sensor_tick_s))
        log.info('CARLA RGB 相机 %d×%d → %d×%d，sensor_tick=%g s（0 表示逐仿真帧采样）',
                 width, height, CAMERA_WIDTH, CAMERA_HEIGHT, self.camera_sensor_tick_s)
        transform = self.carla.Transform(self.carla.Location(x=1.6, z=1.35))
        camera = self.world.spawn_actor(blueprint, transform, attach_to=self.vehicle)
        camera.listen(self._on_image)
        return camera

    def _spawn_collision_sensor(self):
        blueprint = self.world.get_blueprint_library().find("sensor.other.collision")
        sensor = self.world.spawn_actor(blueprint, self.carla.Transform(), attach_to=self.vehicle)
        sensor.listen(self._on_collision)
        return sensor

    def _on_collision(self, event) -> None:
        actor = getattr(event, "other_actor", None)
        actor_id = "?" if actor is None else f"{actor.type_id}#{actor.id}"
        impulse = getattr(event, "normal_impulse", None)
        intensity = 0.0 if impulse is None else math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2)
        frame = getattr(event, "frame", "?")
        with self._lock:
            self._collision_count += 1
            self._last_collision = f"frame={frame} other={actor_id} impulse={intensity:.1f}"
            self.state.collision_latched = True
        log.error("CARLA 碰撞锁止：%s", self._last_collision)

    def _configure_navigation(self) -> None:
        try:
            from agents.navigation.basic_agent import BasicAgent

            class SignalAgent(BasicAgent):
                approach_light_id = None

                def _affected_by_traffic_light(self, *args, **kwargs):
                    detected, light = super()._affected_by_traffic_light(*args, **kwargs)
                    # Only this exact actor is already handled by our bumper-distance stop.
                    # BasicAgent's concurrent vehicle check and all other lights stay in force.
                    if detected and self.approach_light_id is not None and light.id == self.approach_light_id:
                        return False, None
                    return detected, light

            self._agent = SignalAgent(
                self.vehicle,
                target_speed=20.0,
                opt_dict={"sampling_resolution": ROUTE_SAMPLE_RESOLUTION_M,
                          "max_steering": STEER_CAP, "distance_ratio": 0.27,
                          "longitudinal_control_dict": {"K_P": 0.15, "K_I": 0.05, "K_D": 0., "dt": 0.05},
                          "lateral_control_dict": {"K_P": 1.65, "K_I": 0.05, "K_D": 0.06, "dt": 0.05},
                          "ignore_traffic_lights": False, "ignore_vehicles": False},
                map_inst=self.map,
            )
            # BasicAgent 0.9.16 reads the same ego dimensions three times per
            # obstacle check. Keep the native actor in LocalPlanner and PID.
            shape = getattr(self, '_ego_shape', None)
            if (shape is not None and shape.id == self.vehicle.id
                    and getattr(self._agent, '_vehicle', None) is self.vehicle):
                self._agent._vehicle = _AgentVehicle(self.vehicle, shape.bounding_box)
            self._route = LaneRoute(self.map, self.map.get_waypoint(self.vehicle.get_location()), self.carla)
            self._select_next_route()
            if self._route_error:
                raise RuntimeError(self._route_error)
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "请在 CARLA 运行包的 venv 中安装 CARLA agents 依赖 numpy、networkx 和 Shapely"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"CARLA 路线规划器初始化失败：{exc}") from exc

    def _select_next_route(self) -> None:
        if self._agent is None:
            self._route_error = "CARLA 路线规划器不可用"
            return
        plan = self._route.extend(self._route_visited_segments)
        planner = self._agent.get_local_planner()
        queue = planner.get_plan()
        if queue and queue[-1][0].transform.location.distance(plan[0][0].transform.location) > MAX_ROUTE_GAP_M:
            raise ValueError("CARLA 路线衔接点不连续")
        self._agent.set_global_plan(plan, stop_waypoint_creation=True, clean_queue=False)
        self._route_total = len(planner.get_plan())
        self._route_target_index = self._route.cursor[0]
        self._route_id += 1
        self._route_error = ""
        self._route_block = "none"

    @staticmethod
    def _route_target_speed(throttle_value: int) -> float:
        if throttle_value >= rules.VALUE_MAX:
            return 0.0
        low = rules.CARLA_THROTTLE_ACTIVE_MIN
        active = max(low, min(throttle_value, rules.THROTTLE_ACTIVE_MAX))
        fraction = (rules.THROTTLE_ACTIVE_MAX - active) / (rules.THROTTLE_ACTIVE_MAX - low)
        return ROUTE_TARGET_SPEED_MIN_KMH + fraction * (ROUTE_TARGET_SPEED_MAX_KMH - ROUTE_TARGET_SPEED_MIN_KMH)

    def _signal_speed(self, desired_speed, signal):
        """Limit the simulated bumper approach without overriding obstacle braking."""
        self._agent.approach_light_id = None
        held = getattr(self, '_stopped_light_id', None)
        braking = getattr(self, '_braking_light_id', None)
        # A missing reading cannot release a completed stop. Keep the ID
        # through ambiguous trigger-only reports and brief map lookup gaps.
        if not signal or signal[0] == 'none':
            return (0., True) if braking is not None or held is not None else (desired_speed, False)
        if signal[0] == 'green':
            if held is not None and (len(signal) != 3 or signal[2] != held):
                return 0., True
            self._stopped_light_id = self._braking_light_id = None
            last = getattr(self._agent, '_last_traffic_light', None)
            if len(signal) == 3 and signal[2] and getattr(last, 'id', None) == signal[2]:
                self._agent._last_traffic_light = None
            return desired_speed, False
        if signal[0] not in ('red', 'yellow') or len(signal) != 3 or not signal[2]:
            return 0., True
        _, gap, actor_id = signal
        self._stopped_light_id = self._braking_light_id = None
        speed = self._speed_kmh() / 3.6
        # Reserve 0.75 m ahead of the bumper plus control latency and stopping distance.
        remaining = gap - .75
        # A single braking interval may cross the one-metre boundary. Latch
        # only inside it. Earlier speed corrections can still resume approach.
        final = 0. <= gap <= 1.
        if (not math.isfinite(speed) or not 0. < gap <= 64.
                or (final and actor_id in (held, braking))
                or remaining <= .25 * speed + speed**2 / 7.):
            self._braking_light_id = actor_id
            if final:
                self._stopped_light_id = actor_id
            return 0., True
        self._agent.approach_light_id = actor_id
        # A low crawl keeps the simulated torque converter moving near the line.
        limit = max(.75, math.sqrt(3. * remaining + .45**2) - .45)
        return min(desired_speed, 3.6 * limit), False

    def _traffic_limit(self, speed):
        history = tuple(self._scene_history)
        world = getattr(self, 'world', None)
        if world is not None:
            live = world.get_snapshot()
            if not history or live.timestamp.elapsed_seconds > history[-1].timestamp.elapsed_seconds:
                history += (live,)
        return approach_limit(history, self._ego_shape, self._shapes, speed)

    def _navigation_control(self):
        if self._agent is None or self._route_error:
            self._route_block = "nav"
            return self.carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0,
                                             reverse=False, manual_gear_shift=True, gear=1)
        try:
            if len(self._agent.get_local_planner().get_plan()) < 30:
                self._select_next_route()
                if self._route_error:
                    self._route_block = "nav"
                    return self.carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0,
                                                     reverse=False, manual_gear_shift=True, gear=1)
            desired_speed = self._route_target_speed(self.state.throttle)
            planner = self._agent.get_local_planner()
            # Start braking before the junction. A long look-ahead at cruising speed cuts tight corners.
            for steps in (0, 5, 10, 15):
                upcoming, option = planner.get_incoming_waypoint_and_direction(steps=steps)
                if upcoming and (upcoming.is_junction or option.name in ("LEFT", "RIGHT")):
                    desired_speed = min(desired_speed, 18.0)
                    break
            waypoint = self.map.get_waypoint(self.vehicle.get_location(), project_to_road=False)
            queue = planner.get_plan()
            signal = self._lane_signals.read(waypoint, queue)
            if not hasattr(self, '_bend'):
                self._bend = BendLimit()
            speed = self._speed_kmh() if hasattr(self.vehicle, 'get_velocity') else 0.
            desired_speed = self._bend.target(desired_speed, queue, speed)
            traffic_brake = 0.
            if getattr(self, '_shapes', ()):
                ceiling, traffic_brake = self._traffic_limit(speed)
                desired_speed = min(desired_speed, ceiling)
            desired_speed, stop_now = self._signal_speed(desired_speed, signal)
            self._signal_debug = {
                "state": signal[0] if signal else "none",
                "gap_m": signal[1] if signal else None,
                "actor_id": signal[2] if signal and len(signal) == 3 else None,
                "speed_kmh": speed,
                "target_speed_kmh": desired_speed,
                "stop_now": bool(stop_now),
            }
            if desired_speed != self._target_speed:
                self._agent.set_target_speed(desired_speed)
                self._target_speed = desired_speed
            before = len(queue)
            near = list(islice(queue, 16))
            control = self._agent.run_step()
            # The world continues stepping during agent RPCs. A more recent
            # scene can tighten, but never relax, this cycle's brake request.
            if getattr(self, '_shapes', ()):
                speed = max(speed, self._speed_kmh())
                _, updated_brake = self._traffic_limit(speed)
                traffic_brake = max(traffic_brake, updated_brake)
            self._signal_debug.update(agent_light_id=getattr(self._agent._last_traffic_light, 'id', None),
                                      agent_throttle=control.throttle, agent_brake=control.brake)
            self._bend.apply(control, speed)
            if traffic_brake > 0.:
                control.throttle = 0.
                control.brake = max(control.brake, traffic_brake)
            self._route.history.extend(wp for wp, _ in near[:before - len(queue)])
            if time.monotonic() < self.state.tap_until:
                control.throttle = 0.
                control.brake = max(control.brake, .35)
            control.manual_gear_shift = True
            control.gear = 1
            control.reverse = False
            control.hand_brake = False
            if waypoint is not None and not waypoint.is_junction:
                self._route_visited_segments.add((waypoint.road_id, waypoint.section_id, waypoint.lane_id))
            self._route_block = "none"
            if stop_now:
                control.throttle = 0.
                control.brake = max(.6, control.brake)
                self._route_block = signal[0] if signal and signal[0] in ('red', 'yellow') else 'unknown'
            elif control.throttle <= 0.01 and control.brake >= 0.49:
                lamp = self._agent._last_traffic_light
                self._route_block = ("red" if lamp is not None and lamp.id != self._agent.approach_light_id
                                     else "obstacle")
            self._signal_debug.update(throttle=control.throttle, brake=control.brake)
            return control
        except Exception as exc:  # noqa: BLE001 - fail closed if route state becomes invalid
            self._route_error = f"CARLA 路线控制失败：{exc}"
            self._route_block = "nav"
            log.exception(self._route_error)
            return self.carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0,
                                             reverse=False, manual_gear_shift=True, gear=1)

    def _sample_wheels(self):
        # The optional front-wheel RPC can take seconds while the renderer
        # is busy. Never hold the actuator lock during the request. Date the
        # result from the start of the first read, not from its completion.
        while not self._stop.wait(.15):
            started = time.monotonic()
            value = self._read_wheels()
            self._wheel_reading = (started, value)

    def _wheel_angle(self) -> float | None:
        if not self.state.vision_tl14:
            return self._read_wheels()
        sample = getattr(self, '_wheel_reading', None)
        if sample is not None and 0. <= time.monotonic() - sample[0] < .25:
            return sample[1]
        return None

    def _read_wheels(self) -> float | None:
        try:
            wheels = self.carla.VehicleWheelLocation
            left = self.vehicle.get_wheel_steer_angle(wheels.FL_Wheel)
            right = self.vehicle.get_wheel_steer_angle(wheels.FR_Wheel)
            if math.isfinite(left) and math.isfinite(right):
                return (left + right) / 2.0
        except (AttributeError, RuntimeError, TypeError):
            return None
        return None

    def _telemetry(self) -> dict:
        if self.state.vision_tl14:
            return dict(yaw_deg=None, heading_deg=None, lateral_m=None, wheel_deg=self._wheel_angle(),
                        route_target=None, route_id=0, route_progress_pct=None, visited_road_segments=0,
                        route_error="", block=self._route_block)
        try:
            transform = self.vehicle.get_transform()
            yaw = float(transform.rotation.yaw)
        except (AttributeError, RuntimeError):
            transform = None
            yaw = None
        waypoint = self.map.get_waypoint(transform.location) if transform is not None else None
        if self._route is not None and waypoint is not None and waypoint.is_junction:
            waypoint = self._route.reference(transform.location, self._agent.get_local_planner().get_plan())
        heading = lateral = None
        if waypoint is not None and transform is not None:
            lane = waypoint.transform
            heading = (yaw - float(lane.rotation.yaw) + 180.0) % 360.0 - 180.0
            right = lane.get_right_vector()
            lateral = ((transform.location.x - lane.location.x) * right.x
                       + (transform.location.y - lane.location.y) * right.y)
        wheel_angle = self._wheel_angle()
        route_remaining = None if self._agent is None else len(self._agent.get_local_planner().get_plan())
        route_progress = None if not self._route_total else round(
            100.0 * (1.0 - min(1.0, (route_remaining or 0) / self._route_total)), 1)
        return {"yaw_deg": yaw, "heading_deg": heading, "lateral_m": lateral,
                "wheel_deg": wheel_angle, "route_target": self._route_target_index,
                "route_id": self._route_id, "route_progress_pct": route_progress,
                "visited_road_segments": len(self._route_visited_segments),
                "route_error": self._route_error, "block": self._route_block}

    def _refresh_shapes(self):
        catalog = ShapeCatalog()
        while not self._stop.is_set():
            try:
                self._shapes = catalog.refresh(self.world, self.vehicle)
            except RuntimeError:
                # Already-known actors are still looked up on each live snapshot.
                log.warning('CARLA 物体尺寸更新失败，稍后重试', exc_info=True)
            self._stop.wait(.25)

    def _on_image(self, image) -> None:
        try:
            scale = getattr(self, "camera_supersample", 1)
            if scale > 1 and (image.width, image.height) != (CAMERA_WIDTH * scale, CAMERA_HEIGHT * scale):
                raise ValueError("CARLA 相机采样尺寸不匹配")
            frame = self.image_module.frombytes(
                "RGB", (image.width, image.height), image.raw_data, "raw", "BGRX"
            )
            if scale > 1:
                # Average the whole 2x2 footprint before JPEG compression. The
                # wire image, recorder and calibration share the original grid.
                frame = frame.reduce(scale)
            with io.BytesIO() as encoded:
                if getattr(self.state, "vision_tl14", False):
                    # Keep lens colours in the RGB camera stream. At 640x480
                    # one lens can be two pixels wide: 4:2:0 mixes it with
                    # the yellow casing before the client ever sees it.
                    frame.save(encoded, format="JPEG", quality=94, subsampling=0)
                else:
                    frame.save(encoded, format="JPEG", quality=82)
                jpeg = encoded.getvalue()
                self._frames.publish(jpeg)
                if self.capture_dir is not None:
                    self._recorder.submit(image.frame, jpeg)
        except Exception:  # noqa: BLE001 - a dropped camera frame must not stop vehicle control
            log.exception("CARLA 相机帧编码失败")

    def _start_stream(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/healthz":
                    frames, age = owner._frames.info()
                    error = owner.health_error()
                    ready = frames > 0 and not error
                    payload = json.dumps({"ok": ready, "mode": "CARLA", "video": "/video",
                                          "frames": frames, "camera_age_s": age, "error": error}).encode()
                    self.send_response(200 if ready else 503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/state":
                    payload = json.dumps(owner.snapshot(), ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path != "/video":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                sequence = 0
                try:
                    while not owner._stop.is_set():
                        sequence, jpeg = owner._frames.after(sequence, timeout=2.0)
                        if not jpeg:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        server = _StreamServer((self.stream_host, self.stream_port), Handler)
        threading.Thread(target=server.serve_forever, name="carla-mjpeg", daemon=True).start()
        return server

    def _speed_kmh(self) -> float:
        velocity = self.vehicle.get_velocity()
        return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) * 3.6

    def health_error(self) -> str:
        with self._lock:
            if self._backend_error:
                return self._backend_error
        sequence, age = self._frames.info()
        if not sequence:
            if time.monotonic() - self._created_at > INITIAL_FRAME_TIMEOUT_S:
                return f"CARLA 相机 {INITIAL_FRAME_TIMEOUT_S:g} 秒内未产生首帧"
        elif age is None or age > 3.0:
            return "CARLA 相机超过 3 秒没有新帧"
        return ""

    @property
    def healthy(self) -> bool:
        sequence, _ = self._frames.info()
        return sequence > 0 and not self.health_error()

    def snapshot(self) -> dict:
        with self._lock:
            state = self.state
            controls = (dict(self._last_control) if state.vision_tl14 else
                        control_values(state, time.monotonic(), local_lane=self.local_lane))
            if state.vision_tl14:
                controls.update(reverse=state.gear == "R", gear={"N": 0, "D": 1, "R": -1}[state.gear])
            telemetry = self._telemetry()
            frames, frame_age = self._frames.info()
            pending, dropped = self._recorder.info() if self._recorder else (0, 0)
            error = self.health_error()
            return {"mode": "CARLA", "gear": state.gear, "throttle_at": state.throttle,
                    "map_name": self.map_name, "spawn_index": self.spawn_index, "ego_id": self.vehicle.id,
                    "brake_at": state.brake, "steer_at": state.steer,
                    "speed_kmh": round(self._speed_kmh(), 2), "control": controls,
                    "route_enabled": self.route_enabled, "local_lane": self.local_lane,
                    "route_available": self._agent is not None and not self._route_error,
                    "route_target_speed_kmh": (self._target_speed if state.gear == "D" and not state.brake
                                               and state.throttle < rules.VALUE_MAX and self._route_block == "none"
                                               else 0.) if self.route_enabled else None,
                    "route_id": telemetry["route_id"], "route_target": telemetry["route_target"],
                    "route_progress_pct": telemetry["route_progress_pct"],
                    "visited_road_segments": telemetry["visited_road_segments"],
                    "yaw_deg": telemetry["yaw_deg"], "heading_deg": telemetry["heading_deg"],
                    "lateral_m": telemetry["lateral_m"], "wheel_deg": telemetry["wheel_deg"],
                    "wheel_command_deg": telemetry["wheel_deg"],
                    "route_error": telemetry["route_error"], "block": telemetry["block"],
                    "signal_debug": dict(self._signal_debug),
                    "collision_count": self._collision_count, "collision_latched": state.collision_latched,
                    "last_collision": self._last_collision,
                    "watchdog_fired": self._watchdog_fired,
                    "watchdog_count": self._watchdog_count,
                    "camera_sensor_tick_s": self.camera_sensor_tick_s,
                    "camera_supersample": self.camera_supersample,
                    "max_camera_gap_s": round(self._frames.max_gap_s, 4),
                    "capture_pending": pending, "capture_dropped": dropped,
                    "frame_sequence": frames, "camera_age_s": None if frame_age is None else round(frame_age, 2),
                    "backend_ok": frames > 0 and not bool(error), "backend_error": error}

    def _status_line(self) -> str:
        state = self.state
        steer = "M" if state.steer == 0 else f"{'L' if state.steer > 0 else 'R'}{abs(state.steer)}"
        values = [f"STA G={state.gear} Y={state.throttle} X={state.brake} T={steer}",
                  f"V={self._speed_kmh():.1f}", "SER=SIM", "UPPER=1", "CTRL=NET", "CARLA=1",
                  # NAV describes who drives, not whether a map was loaded.
                  # Never advertise two control sources on the TL14 camera link.
                  f"NAV={int(not state.vision_tl14 and self.route_enabled and self._agent is not None and not self._route_error)}",
                  f"HIT={self._collision_count}",
                  f"BLOCK={self._route_block}"]
        get_snapshot = getattr(self.world, "get_snapshot", None)
        if get_snapshot is not None:
            values.append(f"FRAME={get_snapshot().frame}")
        if state.vision_tl14:
            values.extend(('LANE=1', 'VTL=14'))
            wheel = self._wheel_angle()
            if wheel is not None:
                values.append(f'WH={wheel:.2f}')
            return ' '.join(values)
        telemetry = self._telemetry()
        guide = -round(self._last_control["steer"] / STEER_CAP * rules.STEER_MAX)
        values.append(f"GUIDE={max(-rules.STEER_MAX, min(rules.STEER_MAX, guide))}")
        if state.vision_tl14:
            values.append('VTL=14')
        for key, value in (("WH", telemetry["wheel_deg"]), ("HD", telemetry["heading_deg"]),
                           ("LAT", telemetry["lateral_m"]), ("YAW", telemetry["yaw_deg"])):
            if value is not None and math.isfinite(value):
                values.append(f"{key}={value:.2f}")
        return " ".join(values)

    def status_line(self) -> str:
        """Return the CARLA vehicle's current status for an AT+STA query."""
        error = self.health_error()
        if error:
            raise OSError(error)
        with self._lock:
            # The server obtains simulated-vehicle status directly instead of writing AT+STA to this device.
            # Treat that query as peer activity just like write() does, so the adapter watchdog agrees with
            # the server watchdog and keeps accepting the client's one-second status heartbeat.
            self._last_activity = time.monotonic()
            self._watchdog_fired = False
            return self._status_line()

    def _enqueue(self, line: str) -> None:
        with self._condition:
            self._out.extend(line.encode("ascii", "replace") + b"\r\n")
            self._condition.notify_all()

    def write(self, data: bytes) -> int:
        if self._stop.is_set():
            raise OSError("CARLA adapter is shutting down")
        error = self.health_error()
        if error or not self.healthy:
            raise OSError(error or "CARLA 相机尚未产生首帧")
        lines, rest = split_lines(data)
        if rest.strip():
            lines.append(rest.decode("ascii", "replace"))
        for line in lines:
            try:
                command = rules.parse(line)
            except ValueError as exc:
                self._enqueue(f"ERR {str(exc)}")
                continue
            with self._lock:
                self._last_activity = time.monotonic()
                self._watchdog_fired = False
                apply_protocol_command(self.state, command, self._last_activity)
                if command.kind == "status":
                    self._enqueue(self._status_line())
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, size: int) -> bytes:
        with self._condition:
            if not self._out and not self._stop.is_set():
                self._condition.wait(timeout=0.1)
            if self._stop.is_set():
                return b""
            error = self.health_error()
            if error or not self.healthy:
                raise OSError(error or "CARLA 相机尚未产生首帧")
            data = bytes(self._out[:size])
            del self._out[:size]
            return data

    def close(self) -> None:
        # SerialLink may close and reopen after a transient write error; the world is owned by shutdown().
        pass

    def _control_loop(self) -> None:
        while not self._stop.wait(0.05):
            with self._lock:
                now = time.monotonic()
                error = self.health_error()
                if error:
                    self._backend_error = error
                    self.state.gear, self.state.throttle, self.state.brake = "N", rules.VALUE_MAX, rules.VALUE_MAX
                    self.state.steer, self.state.estopped = 0, True
                    try:
                        self.vehicle.apply_control(self.carla.VehicleControl(
                            throttle=0.0, brake=1.0, steer=0.0, reverse=False,
                            manual_gear_shift=True, gear=0))
                    except Exception:  # noqa: BLE001
                        log.exception("CARLA 失联后未能执行仿真急停")
                    with self._condition:
                        self._condition.notify_all()
                    log.error("CARLA 仿真失联：%s", error)
                    return
                if now - self._last_activity > self.watchdog_s and not self._watchdog_fired:
                    if self.state.gear in ("D", "R") or self.state.throttle != rules.VALUE_MAX:
                        self.state.gear, self.state.throttle, self.state.brake = "N", rules.VALUE_MAX, rules.VALUE_MAX
                        self.state.steer, self.state.estopped = 0, True
                        self._watchdog_fired = True
                        self._watchdog_count += 1
                        log.warning("CARLA 协议看门狗：%.1f 秒未收到 AT 指令，已停车", self.watchdog_s)
                if self.state.collision_latched:
                    self.state.gear, self.state.throttle, self.state.brake = "N", rules.VALUE_MAX, rules.VALUE_MAX
                    self.state.steer, self.state.estopped = 0, True
                    self._route_block = "collision"
                    control = self.carla.VehicleControl(
                        throttle=0.0, brake=1.0, steer=self._last_control["steer"], reverse=False,
                        hand_brake=False, manual_gear_shift=True, gear=0)
                    values = {"throttle": 0.0, "brake": 1.0, "steer": self._last_control["steer"]}
                else:
                    # Only the chassis speed limiter, watchdog and collision
                    # latch can constrain camera commands on this adapter.
                    camera = self.state.vision_tl14
                    values = control_values(self.state, now, local_lane=camera,
                                            speed_kmh=self._speed_kmh() if camera else 0.)
                    control = self.carla.VehicleControl(
                        throttle=values["throttle"], brake=values["brake"], steer=values["steer"],
                        reverse=values["reverse"], manual_gear_shift=True, gear=values["gear"])
                    if camera:
                        values = {k: values[k] for k in ("throttle", "brake", "steer")}
                try:
                    self.vehicle.apply_control(control)
                    self._last_control = values
                    self._write_telemetry()
                except Exception as exc:  # noqa: BLE001 - fail closed on a lost CARLA RPC connection
                    self._backend_error = f"CARLA 控制 RPC 失败：{exc}"
                    self.state.gear, self.state.throttle, self.state.brake = "N", rules.VALUE_MAX, rules.VALUE_MAX
                    self.state.steer, self.state.estopped = 0, True
                    with self._condition:
                        self._condition.notify_all()
                    log.exception("CARLA 拒绝车辆控制；仿真链路已标记失联")
                    return

    def _write_telemetry(self) -> None:
        if self._telemetry_path is None or not (self.route_enabled or self.local_lane):
            return
        now = time.monotonic()
        if now - self._last_telemetry_at < 0.1:
            return
        self._last_telemetry_at = now
        try:
            if self._telemetry_file is None:
                self._telemetry_path.parent.mkdir(parents=True, exist_ok=True)
                self._telemetry_file = self._telemetry_path.open("w", encoding="utf-8", newline="")
                self._telemetry_writer = csv.writer(self._telemetry_file)
                self._telemetry_writer.writerow(("wall_time", "frame", "x_m", "y_m", "z_m", "yaw_deg",
                                                  "speed_kmh", "throttle", "brake", "steer",
                                                  "route_id", "route_target", "route_progress_pct",
                                                  "road_segments", "block", "collision_count", "wheel_deg",
                                                  "heading_deg", "lateral_m", "throttle_at", "road_id", "section_id",
                                                  "lane_id", "is_junction", "on_road"))
            snapshot = self.world.get_snapshot()
            transform = self.vehicle.get_transform()
            wp = self.map.get_waypoint(transform.location, project_to_road=False)
            telemetry = self._telemetry()
            self._telemetry_writer.writerow((time.time(), snapshot.frame,
                                              transform.location.x, transform.location.y, transform.location.z,
                                              telemetry["yaw_deg"], self._speed_kmh(), self._last_control["throttle"],
                                              self._last_control["brake"], self._last_control["steer"],
                                              telemetry["route_id"], telemetry["route_target"],
                                              telemetry["route_progress_pct"], telemetry["visited_road_segments"],
                                              telemetry["block"], self._collision_count, telemetry["wheel_deg"],
                                              telemetry["heading_deg"], telemetry["lateral_m"], self.state.throttle,
                                              wp.road_id if wp else None, wp.section_id if wp else None,
                                              wp.lane_id if wp else None, wp.is_junction if wp else None, wp is not None))
            self._telemetry_file.flush()
        except (OSError, RuntimeError, AttributeError):
            log.exception("CARLA 行驶遥测写入失败")

    def shutdown(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self._control_thread.join(timeout=2.0)
        if self._wheel_thread is not None:
            self._wheel_thread.join(timeout=2.0)
        try:
            if self.stream is not None:
                self.stream.shutdown()
                self.stream.server_close()
        except Exception:  # noqa: BLE001
            pass
        if self._telemetry_file is not None:
            self._telemetry_file.close()
            self._telemetry_file = self._telemetry_writer = None
        self._destroy_actors()

    def _destroy_actors(self) -> None:
        if self._shape_thread is not None:
            self._shape_thread.join(timeout=2.)
        if self._tick_id is not None:
            try:
                self.world.remove_on_tick(self._tick_id)
            except RuntimeError:
                log.exception('CARLA 世界快照监听清理失败')
            self._tick_id = None
        for actor in (self.collision_sensor, self.camera, self.vehicle):
            try:
                if actor is not None and actor.is_alive:
                    if actor is self.camera or actor is self.collision_sensor:
                        actor.stop()
                    actor.destroy()
            except Exception:  # noqa: BLE001
                log.exception("销毁 CARLA actor 失败")
        if self._recorder is not None:
            self._recorder.close()

