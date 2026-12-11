"""Track-consistent obstacle range, immediate near detections, and the 2-second jump control."""
import math
import os
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from ruralav import pipeline  # noqa: E402,F401 (torch before Qt on Windows)
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ruralav.geometry.camera import CameraModel  # noqa: E402
from ruralav.gui.worker import PlaybackWorker  # noqa: E402
from ruralav.perception.obstacles import provisional_obstacles
from ruralav.perception.range_tracking import RangeConsistency
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import Obstacle

NAMES = {0: "person", 2: "car", 3: "motorcycle", 7: "truck"}


def ranger(**consistency):
    camera = CameraModel(1280, 720, 2260., 2260., 640., 360., .03, 0., 1.)
    cfg = {"obstacles": {"vehicle_classes": ["car", "motorcycle", "bus", "truck"], "distance": {
        "camera_height_m": 1.47, "reference_scale": 1., "max_m": 100.,
        "height_priors_m": {"car": [1.5, .35], "person": [1.65, .3], "motorcycle": [1.2, .4]},
        "track_consistency": {"enabled": True, **consistency}}}}
    return ObstacleRanger(cfg, camera), camera


def car_box(camera, distance, height_m=1.5, width_m=1.8, lateral=0.):
    """Image box of an upright car whose contact is at ``distance`` metres."""
    metric = SimpleNamespace(**{**camera.__dict__})
    cam = CameraModel(**{**camera.__dict__, "height_m": 1.47})
    (ul, ur), (vb, _) = cam.ground_to_image([distance, distance], [lateral+width_m/2, lateral-width_m/2])
    pixels = cam.fy*height_m/distance
    return (float(min(ul, ur)), float(vb-pixels), float(max(ul, ur)), float(vb))


def depth_map(camera, box, value):
    depth = np.full((camera.height, camera.width), np.nan, np.float32)
    x1, y1, x2, y2 = (int(v) for v in box)
    depth[max(0, y1):y2+1, max(0, x1):x2+1] = value
    return depth


def test_range_does_not_step_when_the_ground_contact_disappears():
    """Depth reads 1.3x the contact range; when the contact is hidden the display must not jump up 30 %."""
    r, camera = ranger()
    shown = []
    for k in range(40):
        distance = 30.-.25*k                                  # steadily closing
        box = car_box(camera, distance)
        car = Obstacle(1, "car", .9, box)
        others = [car]
        if 16 <= k < 28:                                      # a nearer object hides the contact row
            x1, y1, x2, y2 = box
            others.append(Obstacle(2, "truck", .9, (x1-40, y2-6, x2+40, y2+200)))
        r.update(others, k/16., depth_map(camera, box, 1.3*distance))
        assert car.distance_valid
        shown.append(car.distance_m)
    shown = np.array(shown)
    assert np.max(np.diff(shown)) < .02*shown[0]              # never steps back up
    assert shown[-1] == pytest.approx(30.-.25*39, rel=.06)     # and still follows the true closing


def test_per_frame_fusion_baseline_does_step_in_the_same_scene():
    r, camera = ranger(enabled=False)
    shown = []
    for k in range(40):
        distance = 30.-.25*k
        box = car_box(camera, distance)
        car = Obstacle(1, "car", .9, box)
        others = [car]
        if 16 <= k < 28:
            x1, y1, x2, y2 = box
            others.append(Obstacle(2, "truck", .9, (x1-40, y2-6, x2+40, y2+200)))
        r.update(others, k/16., depth_map(camera, box, 1.3*distance))
        shown.append(car.distance_m if car.distance_valid else math.nan)
    assert np.nanmax(np.diff(shown)) > .5                     # the behaviour this version removes


def test_noisy_absolute_readings_do_not_make_a_closing_range_go_back_up():
    r, camera = ranger()
    rng = np.random.default_rng(3)
    shown = []
    for k in range(64):
        distance = 40.-.4*k
        box = np.array(car_box(camera, distance))
        box[3] += rng.normal(0., 2.5)                          # contact row jitter: metres of range noise at 40 m
        car = Obstacle(1, "car", .9, tuple(box))
        r.update([car], k/16., depth_map(camera, box, 1.25*distance*(1.+rng.normal(0., .08))))
        shown.append(car.distance_m)
    shown = np.array(shown)[8:]              # the first half second still averages the initial readings
    assert np.max(shown-np.minimum.accumulate(shown)) < .06*shown[0]
    assert shown[-1] == pytest.approx(40.-.4*63, rel=.12)


def test_new_track_id_of_the_same_object_keeps_the_range_history():
    r, camera = ranger()
    first = None
    for k in range(20):
        box = car_box(camera, 25.-.2*k)
        car = Obstacle(1 if k < 12 else 7, "car", .9, box)     # the tracker renumbers the object
        r.update([car], k/16., depth_map(camera, box, 1.6*(25.-.2*k) if k >= 12 else np.nan))
        if k == 11:
            first = car.distance_m
        if k == 12:
            assert car.distance_m == pytest.approx(first, rel=.06)   # not restarted from the 1.6x depth reading


def test_a_neighbour_at_a_different_range_is_not_taken_over():
    c = RangeConsistency({"enabled": True}, .35, 1280, 720)
    old = Obstacle(1, "car", .9, (600., 300., 700., 380.))
    state, _ = c.update(old, None, 0., (math.log(20.), .08, ("ground",), False), math.log(80.), True, np.array([1., 0.]))
    new = Obstacle(2, "car", .9, (640., 305., 735., 385.))
    assert c.state_for(new, 1/16., {2}, observed=math.log(45.)) is None
    assert c.state_for(new, 1/16., {2}, observed=math.log(21.)) is state


def test_missing_observation_is_held_briefly_then_dropped():
    r, camera = ranger(coast_s=.3)
    box = car_box(camera, 20.)
    for k in range(8):
        car = Obstacle(1, "car", .9, box)
        r.update([car], k/16., depth_map(camera, box, 25.))
    level = car.distance_m
    results = []
    for k in range(8, 20):
        held = Obstacle(1, "car", .9, box, detection_source="optical_flow")
        r.update([held], k/16.)
        results.append(held)
    assert results[0].distance_valid and results[0].distance_source == "track_predicted"
    assert results[0].distance_m == pytest.approx(level, rel=.01) and results[0].distance_status == "low"
    assert not results[-1].distance_valid


def test_rider_takes_the_motorcycle_range_and_stays_continuous():
    r, camera = ranger()
    values = []
    for k in range(12):
        bike = car_box(camera, 15.-.2*k, height_m=1.2, width_m=.8)
        x1, y1, x2, y2 = bike
        person = (x1+4, y1-45, x2-4, y2-12)                    # contact hidden by the motorcycle
        obstacles = [Obstacle(1, "motorcycle", .9, bike), Obstacle(2, "person", .8, person)]
        r.update(obstacles, k/16., None)
        assert obstacles[1].distance_valid and "骑乘者" in obstacles[1].distance_note
        assert obstacles[1].distance_m == pytest.approx(obstacles[0].distance_m)
        values.append(obstacles[1].distance_m)
    assert np.max(np.abs(np.diff(values))) < .6


def test_confident_near_detection_is_shown_at_once_but_not_twice():
    rows = np.array([[10., 300., 150., 700., .90, 2.],        # near car, not tracked yet
                     [600., 330., 640., 360., .95, 2.],        # far car: left to the tracker
                     [500., 420., 560., 600., .40, 0.],        # near but weak
                     [800., 400., 900., 560., .85, 2.]], np.float32)
    tracked = [Obstacle(4, "truck", .8, (795., 398., 905., 565.))]   # the same vehicle, already shown
    out = provisional_obstacles(rows, NAMES, tracked, 1280, 720, {})
    assert [(o.cls, o.track_id) for o in out] == [("car", None)]
    assert out[0].box == (10., 300., 150., 700.) and out[0].detection_source == "detector"
    # A rider on a shown motorcycle is another object and is kept.
    rider = np.array([[410., 250., 470., 420., .8, 0.]], np.float32)
    assert len(provisional_obstacles(rider, NAMES, [Obstacle(1, "motorcycle", .9, (400., 300., 480., 440.))], 1280, 720, {})) == 1
    assert provisional_obstacles(rows, NAMES, [], 1280, 720, {"enabled": False}) == []


def test_jump_command_moves_by_seconds_and_keeps_the_play_state():
    worker = PlaybackWorker({"gui": {"seek_warmup_frames": 2}}, "test.mp4")
    worker.src = SimpleNamespace(fps=16., frame_count=1000)
    worker.cur, sought = 400, []
    worker._seek = lambda index, serial=None: sought.append(index)
    worker.playing = True
    worker._handle(("jump", 2.))
    worker._handle(("jump", -2.))
    assert sought == [432, 368] and worker.playing


def test_configuration_is_validated():
    from ruralav.config import ConfigError, validate_range_consistency
    validate_range_consistency({"obstacles": {"distance": {"track_consistency": {"enabled": True, "coast_s": .3}},
                                              "instant_near": {"min_conf": .6}}, "gui": {"jump_seconds": 2.}})
    for bad in ({"obstacles": {"distance": {"track_consistency": {"enabled": 1}}}},
                {"obstacles": {"distance": {"track_consistency": {"level_clip": 5.}}}},
                {"obstacles": {"instant_near": {"min_conf": 0.}}}, {"gui": {"jump_seconds": 0.}}):
        with pytest.raises(ConfigError):
            validate_range_consistency(bad)
