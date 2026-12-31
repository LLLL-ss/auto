"""AT mappings and adapter transport; no running Unreal process is required."""
import json
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from vserver import rules
from vserver import carla_adapter
from vserver.carla_adapter import (CarlaSerialDevice, ProtocolState, apply_protocol_command,
                                   control_values, steer_fraction, throttle_fraction)


def test_protocol_throttle_mapping_preserves_released_and_smaller_is_faster():
    assert throttle_fraction(254) == 0.0
    assert 0.0 < throttle_fraction(253) < throttle_fraction(200) < throttle_fraction(170)
    assert throttle_fraction(170) == pytest.approx(.25)
    assert throttle_fraction(0) == pytest.approx(.25)


def test_carla_profile_can_map_a_lower_activity_floor_without_changing_the_default():
    assert throttle_fraction(254, active_min=141) == 0.0
    assert throttle_fraction(141, active_min=141) == pytest.approx(.25)
    assert throttle_fraction(150, active_min=141) > throttle_fraction(170, active_min=141)
    assert throttle_fraction(141, active_min=141) == throttle_fraction(0, active_min=141)
    assert throttle_fraction(170) == pytest.approx(.25)


def test_protocol_steering_sign_is_converted_to_carla_sign():
    assert steer_fraction(0) == 0.0
    assert steer_fraction(15) == pytest.approx(-.35)
    assert steer_fraction(-15) == pytest.approx(.35)
    assert steer_fraction(30) == pytest.approx(-.70)


def test_lane_profile_uses_measured_mkz_response_only_for_forward_motion():
    state = ProtocolState(gear='D', brake=0)
    fractions = []
    for value in range(170, 255):
        state.throttle = value
        fractions.append(control_values(state, 1., local_lane=True)['throttle'])
    assert all(a > b for a, b in zip(fractions, fractions[1:]))
    assert fractions[0] == pytest.approx(.45) and fractions[-1] == 0.
    assert carla_adapter.local_lane_throttle(0) == fractions[0]
    assert carla_adapter.local_lane_throttle(254) == 0.
    targets = [CarlaSerialDevice._route_target_speed(i) for i in range(141, 255)]
    assert all(a > b for a, b in zip(targets, targets[1:])) and targets[-1] == 0.
    assert fractions[200 - 170] == pytest.approx(.4)
    assert fractions[216 - 170] == pytest.approx(.35)
    state.throttle = 200
    assert control_values(state, 1.)['throttle'] == pytest.approx(throttle_fraction(200))
    state.gear = 'R'
    assert control_values(state, 1., local_lane=True)['throttle'] == pytest.approx(throttle_fraction(200))
    state.gear = 'D'
    state.tap_until = 1.1
    assert control_values(state, 1., local_lane=True)['throttle'] == 0.
    state.brake = 1
    assert control_values(state, 2., local_lane=True)['throttle'] == 0.
    state.brake = 0
    state.estopped = True
    assert control_values(state, 2., local_lane=True)['brake'] == 1.
    assert control_values(state, 2., local_lane=True)['throttle'] == 0.


def test_start_brake_and_emergency_stop_map_to_vehicle_control():
    state = ProtocolState()
    apply_protocol_command(state, rules.parse("AT+D249"), 1.0)
    apply_protocol_command(state, rules.parse("AT+C200"), 1.1)
    moving = control_values(state, 1.2)
    assert moving["gear"] == 1 and moving["throttle"] == pytest.approx(throttle_fraction(200))
    assert moving["brake"] == 0.0 and not moving["reverse"]

    apply_protocol_command(state, rules.parse("AT+B127"), 1.3)
    braking = control_values(state, 1.3)
    assert braking["throttle"] == 0.0 and braking["brake"] == pytest.approx(127 / 254)

    apply_protocol_command(state, rules.parse("AT+B1"), 1.4)
    stopped = control_values(state, 1.4)
    assert stopped["gear"] == 0 and stopped["throttle"] == 0.0 and stopped["brake"] == 1.0
    assert state.estopped


def test_reverse_and_tap_brake_translation():
    state = ProtocolState()
    apply_protocol_command(state, rules.parse("AT+R249"), 2.0)
    apply_protocol_command(state, rules.parse("AT+C200"), 2.1)
    reverse = control_values(state, 2.2)
    assert reverse["reverse"] and reverse["gear"] == -1 and reverse["throttle"] > 0

    apply_protocol_command(state, rules.parse("AT+B250"), 2.3)
    assert control_values(state, 2.4)["brake"] >= .35
    assert control_values(state, 2.6)["brake"] == 0.0


class FakeBlueprint:
    def __init__(self, actor_id="vehicle.lincoln.mkz_2020"):
        self.id = actor_id

    def set_attribute(self, _name, _value):
        pass


class FakeActor:
    def __init__(self, type_id="sensor.camera.rgb"):
        self.is_alive = True
        self.controls = []
        self.callback = None
        self.stopped = False
        self.listen_at = None
        self.type_id = type_id

    def set_autopilot(self, _enabled):
        pass

    def apply_control(self, control):
        self.controls.append(control)

    def get_velocity(self):
        return type("Velocity", (), {"x": 0.0, "y": 0.0, "z": 0.0})()

    def listen(self, callback):
        self.callback = callback
        self.listen_at = time.monotonic()

    def stop(self):
        self.stopped = True

    def destroy(self):
        self.is_alive = False


class FakeWorld:
    def __init__(self):
        self.map_name = 'Town10HD_Opt'
        self.vehicle = FakeActor()
        self.vehicle.id = 45
        self.camera = FakeActor()
        self.collision_sensor = FakeActor("sensor.other.collision")
        self.spawned_transform = None

    def wait_for_tick(self, seconds=0.0):
        assert seconds == 60.0
        return object()

    def get_blueprint_library(self):
        return type("Library", (), {"find": lambda _self, name: FakeBlueprint(name)})()

    def get_map(self):
        return type("Map", (), {
            "name": "Carla/Maps/" + self.map_name,
            "get_spawn_points": lambda _self: [SimpleNamespace(location=object())],
            "get_waypoint": lambda _self, location, **kwargs: None,
        })()

    def try_spawn_actor(self, _blueprint, _transform):
        self.spawned_transform = _transform
        return self.vehicle

    def spawn_actor(self, _blueprint, _transform, attach_to=None):
        assert attach_to is self.vehicle
        if _blueprint.id == "sensor.other.collision":
            return self.collision_sensor
        return self.camera

    def get_snapshot(self):
        return type("Snapshot", (), {"frame": 12})()


class FakeCarla:
    loaded_maps = []

    class Client:
        def __init__(self, _host, _port):
            self.world = FakeWorld()
            self.loaded = None

        def set_timeout(self, _timeout):
            pass

        def get_world(self):
            return self.world

        def load_world(self, map_name):
            FakeCarla.loaded_maps.append(map_name)
            self.world.map_name = map_name
            return self.world

    class Location:
        def __init__(self, **_kwargs):
            pass

    class Transform:
        def __init__(self, *_args, **_kwargs):
            pass

    class VehicleControl:
        def __init__(self, **values):
            self.__dict__.update(values)


def test_adapter_waits_for_camera_frame_serves_mjpeg_and_applies_protocol(monkeypatch):
    monkeypatch.setattr(carla_adapter, "_load_carla", lambda: FakeCarla)
    FakeCarla.loaded_maps.clear()
    device = CarlaSerialDevice(map_name="Town03", stream_port=0, watchdog_s=5.0, spawn_index=0)
    assert device._created_at >= device.camera.listen_at
    assert device.world.spawned_transform is not None
    frame_stop = threading.Event()
    frame_thread = None
    try:
        assert FakeCarla.loaded_maps == ["Town03"]
        port = device.stream.server_address[1]
        with pytest.raises(HTTPError) as not_ready:
            urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2)
        assert not_ready.value.code == 503

        image = type("Image", (), {"width": 2, "height": 2,
                                    "raw_data": np.zeros((2, 2, 4), dtype=np.uint8).tobytes()})()
        device.camera.callback(image)
        def publish_frames():
            while not frame_stop.wait(.1):
                device.camera.callback(image)
        frame_thread = threading.Thread(target=publish_frames, daemon=True)
        frame_thread.start()
        with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
            status = json.loads(response.read())
        assert status["ok"] and status["frames"] == 1
        with urlopen(f"http://127.0.0.1:{port}/state", timeout=2) as response:
            state = json.loads(response.read())
        assert (state.get('map_name'), state.get('spawn_index'), state.get('ego_id')) == ('Town03', 0, 45)
        with urlopen(f"http://127.0.0.1:{port}/video", timeout=2) as response:
            assert response.headers.get_content_type() == "multipart/x-mixed-replace"
            assert b"Content-Type: image/jpeg" in response.read(256)
        capture = cv2.VideoCapture(f"http://127.0.0.1:{port}/video", cv2.CAP_FFMPEG)
        try:
            assert capture.isOpened()
            ok, frame = capture.read()
            assert ok and frame.shape == (2, 2, 3)
        finally:
            capture.release()

        device.write(b"AT+D249\r")
        device.write(b"AT+C200\r")
        deadline = time.monotonic() + 1
        while not any(control.gear == 1 for control in device.vehicle.controls) and time.monotonic() < deadline:
            time.sleep(.02)
        moving = next(control for control in reversed(device.vehicle.controls) if control.gear == 1)
        assert moving.gear == 1 and moving.throttle == pytest.approx(throttle_fraction(200))
        assert moving.brake == 0.0 and not moving.reverse

        device.write(b"AT+B1\r")
        deadline = time.monotonic() + 1
        while device.vehicle.controls[-1].brake < 1.0 and time.monotonic() < deadline:
            time.sleep(.02)
        stopped = device.vehicle.controls[-1]
        assert stopped.gear == 0 and stopped.throttle == 0.0 and stopped.brake == 1.0

        frame_stop.set()
        frame_thread.join(timeout=1)
        with device._frames.condition:
            device._frames.last_frame_at -= 4.0
        deadline = time.monotonic() + 1
        while not device.health_error() and time.monotonic() < deadline:
            time.sleep(.02)
        assert not device.healthy
        assert device.vehicle.controls[-1].brake == 1.0
        with pytest.raises(OSError, match="没有新帧"):
            device.write(b"AT+STA\r")
        with pytest.raises(HTTPError) as stale:
            urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2)
        assert stale.value.code == 503
    finally:
        frame_stop.set()
        if frame_thread is not None:
            frame_thread.join(timeout=1)
        device.shutdown()
    assert not device.vehicle.is_alive and not device.camera.is_alive and device.camera.stopped


def test_status_queries_keep_the_adapter_watchdog_alive_during_a_cruise(monkeypatch):
    monkeypatch.setattr(carla_adapter, "_load_carla", lambda: FakeCarla)
    device = CarlaSerialDevice(map_name="Town10HD_Opt", stream_port=0, watchdog_s=.5, spawn_index=0)
    try:
        image = type("Image", (), {"width": 2, "height": 2,
                                    "raw_data": np.zeros((2, 2, 4), dtype=np.uint8).tobytes()})()
        device.camera.callback(image)
        device.write(b"AT+D249\r")
        device.write(b"AT+C200\r")
        deadline = time.monotonic() + 1
        while not any(control.gear == 1 for control in device.vehicle.controls) and time.monotonic() < deadline:
            time.sleep(.02)

        for _ in range(3):
            time.sleep(.3)
            status = device.status_line()
            assert "STA G=D" in status
            assert not device.snapshot()["watchdog_fired"]
        assert device.state.gear == "D" and device.state.brake == 0
    finally:
        device.shutdown()


def test_adapter_rejects_a_spawn_index_outside_the_selected_map(monkeypatch):
    monkeypatch.setattr(carla_adapter, "_load_carla", lambda: FakeCarla)

    with pytest.raises(RuntimeError, match="编号 1 超出范围"):
        CarlaSerialDevice(map_name="Town10HD_Opt", stream_port=0, spawn_index=1)


def wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.01)
    return predicate()


def test_frame_timeout_never_replays_stale_jpeg():
    hub = carla_adapter._FrameHub()
    hub.publish(b'first')
    assert hub.after(0) == (1, b'first')
    assert hub.after(1, timeout=.01) == (1, b'')
    hub.last_frame_at -= 3.27
    hub.publish(b'second')
    assert hub.after(1) == (2, b'second')
    assert hub.max_gap_s >= 3.27


def test_reconnect_preserves_watchdog_history_and_neutral(monkeypatch):
    monkeypatch.setattr(carla_adapter, '_load_carla', lambda: FakeCarla)
    device = CarlaSerialDevice(stream_port=0, watchdog_s=.5)
    try:
        device._frames.publish(b'frame')
        device.write(b'AT+D249\rAT+C200\r')
        assert wait_until(lambda: any(c.throttle > 0 for c in device.vehicle.controls))
        assert wait_until(lambda: device.snapshot()['watchdog_fired'])
        assert 'G=N' in device.status_line()
        observed = device.snapshot()
        assert not observed['watchdog_fired']
        assert observed['watchdog_count'] == 1
        assert observed['control']['brake'] == 1 and observed['control']['throttle'] == 0
        assert device.vehicle.controls[-1].gear == 0
    finally:
        device.shutdown()


@pytest.mark.parametrize('block', ['none', 'red', 'yellow', 'obstacle'])
def test_camera_publishes_only_pixels_even_if_annotations_are_available(block):
    from PIL import Image

    # A route signal changed while the parked car was still in view in run 15.
    frame = SimpleNamespace(width=4, height=4, raw_data=bytes(64))
    signals = SimpleNamespace(stops=True, read=lambda lane, plan: ('red', 8.5),
                              annotate=carla_adapter.LaneSignals.annotate)
    agent = SimpleNamespace(get_local_planner=lambda: SimpleNamespace(get_plan=lambda: ()))
    device = SimpleNamespace(image_module=Image, _lane_signals=signals, _agent=agent,
                             state=SimpleNamespace(collision_latched=False), _route_error='',
                             _route_block=block, _frames=carla_adapter._FrameHub(), capture_dir=None,
                             vehicle=SimpleNamespace(get_location=lambda: None),
                             map=SimpleNamespace(get_waypoint=lambda *args, **kwargs: None),
                             _parked_cars=SimpleNamespace(annotate=lambda image, jpeg: jpeg+b'CARLA-PARK-1'))
    CarlaSerialDevice._on_image(device, frame)
    _, jpeg = device._frames.after(0)
    assert jpeg.startswith(b'\xff\xd8') and jpeg.endswith(b'\xff\xd9')
    assert b'CARLA-' not in jpeg


def test_local_lane_stops_on_camera_loss_and_omits_navigation_metadata(map_backend):
    device = CarlaSerialDevice(local_lane=True, spawn_index=0)
    try:
        image = SimpleNamespace(width=4, height=4, raw_data=bytes(64))
        device.camera.callback(image)
        _, jpeg = device._frames.after(0)
        assert jpeg.startswith(b'\xff\xd8')
        assert all(tag not in jpeg for tag in (b'CARLA-PARK', b'CARLA-MOTO', b'CARLA-LAMP'))
        assert device._agent is None and device._lane_signals is None and device._parked_cars is None
        assert not device.snapshot()['route_enabled']
        tokens = device.status_line().split()
        assert {'CARLA=1', 'LANE=1', 'NAV=0', 'HIT=0', 'FRAME=12'} <= set(tokens)
        assert not any(token.startswith(('GUIDE=', 'YAW=', 'HD=', 'LAT=')) for token in tokens)
        device.write(b'AT+D249\rAT+C200\r')
        assert wait_until(lambda: bool(device.vehicle.controls) and any(control.throttle > 0 for control in device.vehicle.controls))
        device.write(b'AT+TR3\r')
        assert wait_until(lambda: any(control.throttle > 0 and control.steer > 0 for control in device.vehicle.controls))
        assert device.vehicle.controls[-1].throttle == pytest.approx(.4)
        assert device.snapshot()['control']['throttle'] == pytest.approx(.4)
        with device._frames.condition:
            device._frames.last_frame_at -= 3.27
        assert wait_until(lambda: device.vehicle.controls[-1].gear == 0)
        parked = device.vehicle.controls[-1]
        assert parked.brake == 1. and parked.throttle == 0. and parked.steer == 0.
        device.camera.callback(image)
        with pytest.raises(OSError, match='没有新帧'):
            device.write(b'AT+C200\r')
        assert device.state.gear == 'N' and device.state.estopped
    finally:
        device.shutdown()


@pytest.mark.parametrize('invalid', [dict(route_enabled=True), dict(host='192.0.2.1'),
                                     dict(stream_host='0.0.0.0'), dict(rpc_port=2003), dict(stream_port=18081)])
def test_local_lane_rejects_mixed_modes_and_external_hosts(invalid, map_backend):
    with pytest.raises(ValueError, match='本机'):
        device = CarlaSerialDevice(local_lane=True, **invalid)
        device.shutdown()


@pytest.fixture
def map_backend(monkeypatch):
    monkeypatch.setattr(carla_adapter, '_load_carla', lambda: FakeCarla)
    monkeypatch.setattr(CarlaSerialDevice, '_start_stream', lambda self: None)


@pytest.mark.parametrize('name', ['Town01', 'Town03_Opt', 'Town07', 'Town10HD', 'Town10HD_Opt'])
def test_local_lane_accepts_town_variants_without_enabling_navigation(map_backend, name):
    device = CarlaSerialDevice(map_name=name, local_lane=True)
    try:
        snapshot = device.snapshot()
        assert snapshot.get('map_name') == name and snapshot.get('spawn_index') == 0
        assert snapshot['local_lane'] and not snapshot['route_enabled'] and not snapshot['route_available']
        assert snapshot['gear'] == 'N'
    finally:
        device.shutdown()


def test_route_preview_is_available_without_advertising_map_control(map_backend, monkeypatch):
    configured = []

    def configure(device):
        configured.append(device)
        device._agent = SimpleNamespace(get_local_planner=lambda: SimpleNamespace(get_plan=lambda: ()))

    monkeypatch.setattr(CarlaSerialDevice, '_configure_navigation', configure)
    route = CarlaSerialDevice(map_name='Town10HD_Opt', route_enabled=True)
    try:
        assert route.route_enabled
        assert route in configured
        snapshot = route.snapshot()
        assert snapshot['route_available'] and snapshot['route_enabled']
        assert not snapshot['local_lane']
        assert all(snapshot[key] is None for key in ('heading_deg', 'lateral_m', 'yaw_deg'))
        tokens = route.status_line().split()
        assert {'NAV=0', 'LANE=1', 'VTL=14'} <= set(tokens)
        assert not any(token.startswith(('GUIDE=', 'YAW=', 'HD=', 'LAT=')) for token in tokens)
    finally:
        route.shutdown()

    configured.clear()
    vision = CarlaSerialDevice(map_name='Town10HD_Opt', local_lane=True)
    try:
        assert not vision.route_enabled
        assert not configured
        assert not vision.snapshot()['route_available']
        assert vision.status_line().split() == tokens
    finally:
        vision.shutdown()


@pytest.mark.parametrize('name', ['../Town07', 'Town07/err', 'Town01_Opt?listen', 'Town07.umap', ''])
@pytest.mark.parametrize('local_lane', [False, True])
def test_map_paths_are_rejected_before_loading_world(map_backend, name, local_lane):
    with pytest.raises(ValueError, match='地图'):
        device = CarlaSerialDevice(map_name=name, local_lane=local_lane)
        device.shutdown()


def test_stale_world_after_load_never_spawns_the_vehicle(map_backend, monkeypatch):
    monkeypatch.setattr(FakeCarla.Client, 'load_world', lambda self, name: self.world)
    with pytest.raises(RuntimeError, match='Town07'):
        device = CarlaSerialDevice(map_name='Town07')
        device.shutdown()


def test_cli_allows_new_map_in_local_lane_but_rejects_nonlocal_or_nonstandard_ports(monkeypatch):
    from vserver import app

    monkeypatch.setattr(app, '_disable_quick_edit', lambda: None)
    received = []
    def boundary(**kwargs):
        received.append(kwargs)
        raise RuntimeError('stop before starting native CARLA or any network services')
    monkeypatch.setattr(carla_adapter, 'CarlaSerialDevice', boundary)
    args = ['--carla', '--carla-local-lane', '--carla-map', 'Town07_Opt']
    assert app.main(args) == 2
    assert received[0]['map_name'] == 'Town07_Opt' and received[0]['local_lane']
    assert not received[0]['route_enabled']
    for option, value in [('--carla-host', '192.0.2.1'), ('--carla-rpc-port', '2004'),
                          ('--carla-stream-port', '18081'), ('--port', '28001'), ('--web-port', '28091')]:
        with pytest.raises(SystemExit) as exc:
            app.main([*args, option, value])
        assert exc.value.code == 2
    assert len(received) == 1


def test_auto_spawn_prefers_clear_straight_lane_and_reports_actual_fallback(map_backend, monkeypatch):
    points = [SimpleNamespace(location=n) for n in range(5)]
    def lane(yaw, junction=False, dead_end=False):
        return SimpleNamespace(is_junction=junction, transform=SimpleNamespace(rotation=SimpleNamespace(yaw=yaw)),
                               next=lambda distance: [] if dead_end and distance > 180 else [lane(yaw if yaw != 90 else 130)])
    lanes = [None, lane(0, junction=True), lane(90), lane(0, dead_end=True), lane(0)]
    road = SimpleNamespace(name='Carla/Maps/Town10HD_Opt', get_spawn_points=lambda: points,
                           get_waypoint=lambda loc, project_to_road: lanes[loc])
    monkeypatch.setattr(FakeWorld, 'get_map', lambda self: road)
    device = CarlaSerialDevice()
    try:
        assert device.world.spawned_transform is points[4]
        assert device.snapshot().get('spawn_index') == 4
    finally:
        device.shutdown()
    requested = CarlaSerialDevice(spawn_index=2)
    try:
        assert requested.world.spawned_transform is points[2]
        assert requested.snapshot().get('spawn_index') == 2
    finally:
        requested.shutdown()
    original = FakeWorld.try_spawn_actor
    def except_occupied(world, blueprint, transform):
        if transform is not points[2]:
            return original(world, blueprint, transform)
    monkeypatch.setattr(FakeWorld, 'try_spawn_actor', except_occupied)
    fallback = CarlaSerialDevice(spawn_index=2)
    try:
        assert fallback.snapshot().get('spawn_index') == points.index(fallback.world.spawned_transform) != 2
    finally:
        fallback.shutdown()
    with pytest.raises(RuntimeError, match='空闲生成点'):
        CarlaSerialDevice(spawn_index=2, local_lane=True)


def test_actual_front_wheels_and_lane_deviation_with_centered_protocol(monkeypatch):
    monkeypatch.setattr(carla_adapter, "_load_carla", lambda: FakeCarla)
    monkeypatch.setattr(FakeCarla, "VehicleWheelLocation", SimpleNamespace(FL_Wheel=0, FR_Wheel=1), raising=False)
    device = CarlaSerialDevice(stream_port=0)
    try:
        device._frames.publish(b"frame")
        device.vehicle.get_wheel_steer_angle = lambda wheel: (17., 21.)[wheel]
        device.vehicle.get_transform = lambda: SimpleNamespace(rotation=SimpleNamespace(yaw=7.),
                                                              location=SimpleNamespace(x=1., y=2.35))
        lane = SimpleNamespace(rotation=SimpleNamespace(yaw=0.), location=SimpleNamespace(x=1., y=2.),
                               get_right_vector=lambda: SimpleNamespace(x=0., y=1.))
        device.map = SimpleNamespace(get_waypoint=lambda loc: SimpleNamespace(transform=lane))
        status = device.status_line()
        assert "T=M" in status and "WH=19.00" in status
        assert "HD=7.00" in status and "LAT=0.35" in status
        assert device.snapshot()["wheel_deg"] == 19.
    finally:
        device.shutdown()


def test_planning_does_not_count_unvisited_roads_or_exhaust_nearby_targets(monkeypatch, tmp_path):
    monkeypatch.setattr(carla_adapter, "_load_carla", lambda: FakeCarla)
    device = CarlaSerialDevice(stream_port=0, capture_dir=tmp_path / "run")
    try:
        location = SimpleNamespace(distance=lambda other: abs(other.x), x=0.)
        wp = SimpleNamespace(road_id=5, section_id=0, lane_id=1, is_junction=False,
                             transform=SimpleNamespace(location=location))
        plan = [(wp, "LANEFOLLOW")] * 22
        queue = []
        def append_plan(points, stop_waypoint_creation, clean_queue):
            assert stop_waypoint_creation and not clean_queue
            queue.extend(points)
        device._route = SimpleNamespace(cursor=(5, 0, 1), extend=lambda visited: plan)
        device._agent = SimpleNamespace(get_local_planner=lambda: SimpleNamespace(get_plan=lambda: queue),
                                        set_global_plan=append_plan)
        device._select_next_route()
        assert not device._route_visited_segments
        device._select_next_route()
        assert device._route_id == 2 and not device._route_error
        assert len(queue) == 44
        behind = SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(x=-29.)))
        plan[0] = (behind, "LANEFOLLOW")
        with pytest.raises(ValueError, match="衔接点不连续"):
            device._select_next_route()
        assert len(queue) == 44
        assert device._telemetry_path == tmp_path / "run" / "telemetry.csv"
    finally:
        device.shutdown()


def test_collision_sensor_still_latches_without_navigation_and_map_pose(monkeypatch):
    monkeypatch.setattr(carla_adapter, "_load_carla", lambda: FakeCarla)
    monkeypatch.setattr(carla_adapter.CarlaSerialDevice, "_configure_navigation",
                        lambda self: setattr(self, "_agent", SimpleNamespace(get_local_planner=lambda: SimpleNamespace(get_plan=lambda: ()))))
    monkeypatch.setattr(carla_adapter.CarlaSerialDevice, "_navigation_control",
                        lambda self: FakeCarla.VehicleControl(throttle=.1, brake=0.0, steer=.2,
                                                              reverse=False, manual_gear_shift=True, gear=1))
    monkeypatch.setattr(carla_adapter.CarlaSerialDevice, "_telemetry", lambda self: {
        "yaw_deg": -66.3, "heading_deg": 8.7, "lateral_m": 0.32, "wheel_deg": 6.4,
        "route_target": 126, "route_id": 1, "route_progress_pct": 2.5,
        "visited_road_segments": 4, "route_error": "", "block": self._route_block,
    })
    device = CarlaSerialDevice(map_name="Town10HD_Opt", stream_port=0, spawn_index=0, route_enabled=True)
    try:
        device._frames.publish(b"frame")
        device.write(b"AT+D249\rAT+C200\r")
        assert wait_until(lambda: any(control.gear == 1 for control in device.vehicle.controls))
        device.world.collision_sensor.callback(type(
            "Collision", (), {
                "other_actor": type("OtherActor", (), {"type_id": "static.prop.trafficcone", "id": 42})(),
                "normal_impulse": type("Impulse", (), {"x": 3.0, "y": 4.0, "z": 0.0})(),
                "frame": 99,
            })())

        assert wait_until(lambda: device.vehicle.controls[-1].brake == 1.0)
        status = device.status_line()
        snapshot = device.snapshot()
        assert "CARLA=1" in status and "NAV=0" in status and "LANE=1" in status and "VTL=14" in status and "HIT=1" in status
        assert "YAW=" not in status and "HD=" not in status and "LAT=" not in status
        assert snapshot["collision_latched"] and snapshot["collision_count"] == 1
        assert "static.prop.trafficcone#42" in snapshot["last_collision"]
        assert device.vehicle.controls[-1].throttle == 0.0
    finally:
        device.shutdown()


@pytest.mark.parametrize('route_enabled', [True, False])
def test_camera_profiles_apply_only_client_controls(map_backend, monkeypatch, route_enabled):
    monkeypatch.setattr(carla_adapter.CarlaSerialDevice, "_configure_navigation",
                        lambda self: setattr(self, "_agent", SimpleNamespace(get_local_planner=lambda: SimpleNamespace(get_plan=lambda: ()))))
    navigation_calls = []

    def navigation_control(self):
        navigation_calls.append(time.monotonic())
        return FakeCarla.VehicleControl(throttle=.12, brake=0.0, steer=.31,
                                        reverse=False, manual_gear_shift=True, gear=1)

    monkeypatch.setattr(carla_adapter.CarlaSerialDevice, "_navigation_control", navigation_control)
    device = CarlaSerialDevice(spawn_index=0, route_enabled=route_enabled, local_lane=not route_enabled)
    try:
        device._frames.publish(b"frame")
        # Set steering before releasing the brake so the first moving tick is deterministic.
        device.write(b"AT+D249\rAT+TR5\rAT+C200\r")
        assert wait_until(lambda: any(c.throttle > 0 and c.steer for c in device.vehicle.controls))
        assert not navigation_calls
        assert device.route_enabled is route_enabled
        assert (device._agent is not None) is route_enabled
        moving_controls = [control for control in device.vehicle.controls if control.throttle > 0]
        assert moving_controls
        expected_steer = .70 * 5 / 30 / 5.25
        assert all(control.steer == pytest.approx(expected_steer) for control in moving_controls)
        assert all(control.brake == 0. for control in moving_controls)
        assert all(control.throttle == pytest.approx(.40) for control in moving_controls)
        assert device._last_control == {"throttle": moving_controls[-1].throttle,
                                        "brake": 0.0, "steer": pytest.approx(expected_steer)}
        assert "VTL=14" in device.status_line()
        assert device.state.steer == -5
    finally:
        device.shutdown()


def test_navigation_stops_for_lane_lights_and_resumes_after_green():
    device = object.__new__(CarlaSerialDevice)
    device.state = ProtocolState(gear='D', throttle=150)
    device._route_error = ''
    device._target_speed = 0.
    device._route = SimpleNamespace(history=[])
    device._route_visited_segments = set()
    lane = SimpleNamespace(road_id=20, section_id=0, lane_id=4, s=13., is_junction=False)
    device.map = SimpleNamespace(get_waypoint=lambda location, project_to_road: lane)
    device.vehicle = SimpleNamespace(get_location=lambda: None, get_traffic_light=lambda: None)
    light = SimpleNamespace(get_stop_waypoints=lambda: [SimpleNamespace(road_id=20, lane_id=4, s=4.8)])
    world = SimpleNamespace(get_actors=lambda: SimpleNamespace(filter=lambda kind: [light]))
    device._lane_signals = carla_adapter.LaneSignals(world, device.vehicle)
    plan = [(lane, SimpleNamespace(name='LANEFOLLOW'))] * 32
    planner = SimpleNamespace(get_plan=lambda: plan, get_incoming_waypoint_and_direction=lambda steps: plan[steps])
    device._agent = SimpleNamespace(get_local_planner=lambda: planner, set_target_speed=lambda speed: None,
                                    run_step=lambda: SimpleNamespace(throttle=.3, brake=0.), _last_traffic_light=None)
    for state in ('Yellow', 'Red', 'Green'):
        light.get_state = lambda: state
        control = device._navigation_control()
        if state == 'Green':
            assert control.throttle > 0 and control.brake == 0 and device._route_block == 'none'
        else:
            assert control.throttle == 0 and control.brake > 0 and device._route_block == state.lower()


def test_local_camera_always_advertises_paired_tl14_scale(map_backend, monkeypatch):
    monkeypatch.delenv('RURALAV_VISION_TL14', raising=False)
    device = CarlaSerialDevice(local_lane=True, spawn_index=0)
    try:
        assert 'VTL=14' in device.status_line().split()
        device.state.steer = 14
        value = control_values(device.state, 0., local_lane=True)
        assert value['steer'] == pytest.approx(-.70 * 14 / 30 / 5.25)
        assert 'T=L14' in device.status_line().split()
        device.state.steer = -14
        assert control_values(device.state, 0., local_lane=True)['steer'] == -value['steer']
    finally:
        device.shutdown()
    assert steer_fraction(14) == pytest.approx(-.70 * 14 / 30)


def test_vision_mkz_approach_to_speed_limit_only_reduces_throttle():
    state = ProtocolState(gear="D", brake=0, throttle=170, vision_tl14=True)
    def command(speed):
        return control_values(state, 1., local_lane=True, speed_kmh=speed)
    assert command(7.)["throttle"] == carla_adapter.local_lane_throttle(170)
    assert command(9.)["throttle"] > command(10.)["throttle"] > command(11.)["throttle"]
    assert command(11.)["brake"] == 0.
    state.throttle = 254
    assert command(10.)["throttle"] == 0.
    state.throttle, state.brake = 170, 200
    assert command(10.)["throttle"] == 0. and command(10.)["brake"] > 0.
    state.brake = 0
    assert command(float("nan"))["brake"] == 1.
    state.vision_tl14 = False
    assert command(11.)["throttle"] < carla_adapter.local_lane_throttle(170)


@pytest.mark.parametrize("side", [-1, 1])
def test_vision_bend_tapers_with_steering_only_on_virtual_mkz(side):
    state = ProtocolState(gear="D", brake=0, throttle=170, vision_tl14=True)
    def command(angle, speed):
        state.steer = angle*side
        return control_values(state, 1., local_lane=True, speed_kmh=speed)
    assert command(14, 6.)["throttle"] > 0.
    assert command(8, 8.5)["throttle"] > command(14, 8.5)["throttle"] > 0.
    assert command(26, 8.5)["brake"] > 0.
    assert command(26, 8.5)["throttle"] == 0.
    state.throttle = 254
    assert command(14, 2.)["throttle"] == 0.
    state.throttle, state.brake = 170, 200
    assert command(14, 2.)["throttle"] == 0.
    state.brake, state.vision_tl14 = 0, False
    assert command(14, 6.)["throttle"] == 0.


def test_live_vision_preserves_small_lens_colour_without_map_data():
    import io
    from PIL import Image, JpegImagePlugin
    frame = SimpleNamespace(width=16, height=16, raw_data=bytes(16*16*4))
    device = SimpleNamespace(image_module=Image, _lane_signals=None, state=SimpleNamespace(vision_tl14=True),
                             _frames=carla_adapter._FrameHub(), capture_dir=None)
    CarlaSerialDevice._on_image(device, frame)
    _, jpeg = device._frames.after(0)
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(jpeg))) == 0
    assert b"CARLA-" not in jpeg


def test_camera_supersampling_averages_before_encoding_and_records_the_wire_frame():
    import io
    from PIL import Image, JpegImagePlugin

    # Every 2x2 block contains exactly one red sample and two green
    # samples. A point sampler or a crop would lose at least one colour.
    pixels = np.zeros((960, 1280, 4), dtype=np.uint8)
    pixels[::2, ::2, 2] = 252
    pixels[1::2, :, 1] = 252
    pixels[:, 640:, 0] = 192
    captured = []
    device = SimpleNamespace(image_module=Image, camera_supersample=2,
                             state=SimpleNamespace(vision_tl14=True), _frames=carla_adapter._FrameHub(),
                             capture_dir="in-memory", _recorder=SimpleNamespace(
                                 submit=lambda n, data: captured.append((n, data))))
    image = SimpleNamespace(frame=13, width=1280, height=960, raw_data=pixels.tobytes())
    CarlaSerialDevice._on_image(device, image)
    assert device._frames.info()[0] == 1
    _, jpeg = device._frames.after(0)
    assert captured == [(13, jpeg)]
    with Image.open(io.BytesIO(jpeg)) as decoded:
        assert decoded.size == (640, 480)
        assert JpegImagePlugin.get_sampling(decoded) == 0
        assert decoded.getpixel((319, 240)) == pytest.approx((63, 126, 0), abs=3)
        assert decoded.getpixel((320, 240)) == pytest.approx((63, 126, 192), abs=3)
    assert b"CARLA-" not in jpeg
    # An unexpected sensor size must not replace the last valid frame.
    image.width, image.height, image.raw_data = 640, 480, bytes(640*480*4)
    CarlaSerialDevice._on_image(device, image)
    assert device._frames.info()[0] == 1
    assert len(captured) == 1


def test_optional_wheel_rpc_cannot_hold_up_control_or_health(monkeypatch):
    monkeypatch.setattr(carla_adapter, '_load_carla', lambda: FakeCarla)
    waiting, release = threading.Event(), threading.Event()

    def blocked_rpc(self):
        waiting.set()
        release.wait(3.)
        return 4.5

    monkeypatch.setattr(CarlaSerialDevice, '_read_wheels', blocked_rpc)
    monkeypatch.setattr(CarlaSerialDevice, '_start_stream', lambda self: None)
    device = CarlaSerialDevice(local_lane=True)
    try:
        device._frames.publish(b'frame')
        device.write(b'AT+D249\rAT+C200\r')
        assert waiting.wait(1.)
        start = time.monotonic()
        assert 'WH=' not in device.status_line()
        assert device.snapshot()['wheel_deg'] is None
        device.write(b'AT+Y254\rAT+B200\r')
        assert wait_until(lambda: device.vehicle.controls[-1].brake > .5)
        assert time.monotonic() - start < .4
        device._wheel_reading = (start - .5, 3.)
        assert device._wheel_angle() is None
    finally:
        release.set()
        device.shutdown()
