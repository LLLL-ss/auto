"""Live marking guidance must be current, calibrated to the image and pavement checked."""
from dataclasses import replace
import math

import cv2
import numpy as np
import pytest

from ruralav import config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, PredictionOutput
from test_local_cruise import road_image


CAM = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)
VEH = dict(wheelbase_m=2.861, rear_axle_to_camera_m=2.989, width_m=1.837)
PAVEMENT = np.ones((240, 320), np.float32)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["rising", "opposite", "missing", "unverified", "weak", "guard", "gap"])
def test_only_a_confirmed_measured_bend_reduces_paint_tracking_lag(side, case):
    from ruralav.types import RoadGuidanceOutput
    cfg = config.load_config()
    normal = CorridorSteeringEstimator(cfg, vehicle=VEH)
    reference = CorridorSteeringEstimator(cfg, vehicle=VEH)
    reference.entry_tau = reference.tracking_tau
    for i, displacement in enumerate([0.]*4 + [.26, .33, .41, .50, .60, .66, .77, .84]):
        guide = RoadGuidanceOutput(valid=True, source="painted_lane", vehicle_anchored=True,
                                   speed_mps=2.7, confidence=.5 if case == "weak" else .94,
                                   target_x_m=7., target_y_m=side*displacement, lookahead_m=7.,
                                   pavement_unverified=case == "unverified")
        prediction = PredictionOutput(valid=True, source="constant_speed_yaw", confidence=.87,
                                      speed_mps=2.7, motion_observation_status="observed",
                                      motion_observation_age_s=.2 if case == "missing" else 0.,
                                      wiper_guard_active=case == "guard",
                                      yaw_rate_deg_s=(-side if case == "opposite" else side)*max(0., (i-6)*.25))
        t = i*(.41 if case == "gap" else .2)
        result = normal.update(prediction, t, guide)
        old = reference.update(prediction, t, guide)
    assert result.valid and old.valid
    assert result.raw_angle_deg == old.raw_angle_deg
    if case == "rising":
        assert side*old.filter_target_deg < side*result.filter_target_deg <= side*result.raw_angle_deg
        assert normal.trajectory.rate_limit == reference.trajectory.rate_limit
        assert normal.trajectory.acceleration_limit == reference.trajectory.acceleration_limit
    else:
        assert result.filter_target_deg == old.filter_target_deg


def observe(model, image, t, pavement=PAVEMENT, speed=2.8, wiper=False):
    return model.update(image, pavement, t, speed, wiper)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['bend', 'weak', 'short', 'reversed', 'slow', 'gap', 'straight',
                                  'crossing', 'red', 'same', 'occluded'])
def test_bend_preview_requires_current_extended_lane_and_pavement(monkeypatch, side, case):
    from ruralav.perception.local_lane import LaneEstimate
    from ruralav.types import TrafficSignal

    model = MarkedLane(config.load_config(), CAM, VEH)
    img = np.zeros((480, 640, 3), np.uint8)
    lane = LaneEstimate(True, 'tracking', offset_m=side*.08, slope=side*.04,
                        quadratic=-side*.0095, left_rows=31, right_rows=10,
                        residual_m=.015, extent_m=10., left_continuous_m=7.5)
    monkeypatch.setattr(model.detector, 'estimate', lambda *a, **kw: lane)
    for t in (0., .1, .2):
        guide = observe(model, img, t)
    assert guide.valid and guide.target_x_m == 7.
    if case != 'same':
        lane = replace(lane, quadratic=-side*.011)
    if case == 'weak':
        lane = replace(lane, right_rows=5)
    elif case == 'short':
        lane = replace(lane, extent_m=8.5)
    elif case == 'reversed':
        lane = replace(lane, quadratic=side*.011, slope=-side*.04, offset_m=-side*.08)
    elif case == 'straight':
        lane = replace(lane, quadratic=0.)
    elif case == 'crossing':
        monkeypatch.setattr(model.zebra, 'update', lambda *_: True)
    pavement = PAVEMENT.copy()
    if case == 'occluded':
        pavement[140, 155:165] = 0.
    signal = TrafficSignal(state='red', raw_state='red') if case == 'red' else None
    g = model.update(img, pavement, .8 if case == 'gap' else .3,
                     .3 if case == 'slow' else 2.7, False, crossing_signal=signal)
    if case == 'bend':
        assert g.valid and g.target_x_m == g.lookahead_m == 10.
        assert g.target_y_m == pytest.approx(-lane.center(10.))
    elif case == 'occluded':
        assert not g.valid
    else:
        assert not g.valid or g.target_x_m == 7.


@pytest.mark.parametrize('bend', [-.017, 0., .017])
@pytest.mark.parametrize('scale', [1, 2])
def test_paint_turn_is_camera_relative(bend, scale):
    cfg = config.load_config()
    camera = replace(CAM, width=640*scale, height=480*scale, fx=CAM.fx*scale,
                     fy=CAM.fy*scale, cx=320*scale, cy=240*scale)
    image = cv2.resize(road_image(bend), (camera.width, camera.height))
    model = MarkedLane(cfg, camera, VEH)
    a, b, current = [observe(model, image, t) for t in (0., .1, .2)]
    assert not a.valid and not b.valid and current.valid
    assert current.source == 'painted_lane' and current.observation_age_s == 0.
    assert current.target_y_m == pytest.approx(-49*bend, abs=.1)
    turn = CorridorSteeringEstimator(cfg, vehicle=VEH).update(PredictionOutput(), .2, current)
    assert turn.valid and turn.source == 'steering_wheel_corridor'
    assert turn.raw_angle_deg/turn.steering_ratio == pytest.approx(-model.lane.wheel_deg())
    if bend:
        assert turn.filter_target_deg * bend < 0.


@pytest.mark.parametrize('case', ['missing', 'occluded', 'one_side', 'obstacle', 'gap', 'duplicate', 'unknown', 'jump'])
def test_no_stale_turn_and_three_new_observations(case):
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = road_image(.017)
    for t in (0., .1, .2):
        g = observe(model, image, t)
    assert g.valid
    pavement = PAVEMENT.copy()
    if case == 'obstacle':
        pavement[165:167, 155:165] = 0.
    changed = {'missing': road_image(sides=()), 'one_side': road_image(sides=(1,)),
               'jump': road_image(-.017)}.get(case, image)
    t = {'gap': .5, 'duplicate': .2}.get(case, .3)
    g = observe(model, changed, t, pavement, math.nan if case == 'unknown' else 2.8, case == 'occluded')
    assert not g.valid and g.polygon_px is None and model.center_px is None
    assert not observe(model, image, t+.1).valid
    assert observe(model, image, t+.2).valid == (case == 'gap')
    assert observe(model, image, t+.3).valid
    model.reset()
    assert observe(model, road_image(sides=()), 0.) is None


def test_low_camera_cannot_reuse_pixel_rows_as_separate_paint_observations():
    camera = replace(CAM, height_m=.2, pitch=.17)
    model = MarkedLane(config.load_config(), camera, VEH)
    assert model.detector is None


def test_missing_scale_cannot_acquire_a_lane():
    model = MarkedLane(config.load_config(), replace(CAM, calibrated=False), {})
    assert observe(model, road_image(), 0.) is None


def test_known_standstill_can_confirm_a_painted_lane():
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = road_image()
    results = [observe(model, image, t, speed=0.) for t in (0., .1, .2)]
    assert results[-1].valid and model.locked


@pytest.mark.parametrize('color,expected', [((0, 115, 165), 'yellow'), ((0, 190, 255), 'yellow'),
                                             ((0, 0, 255), 'red'), ((0, 255, 0), 'green')])
@pytest.mark.parametrize('profile', ['live_camera', 'carla_live_vision'])
def test_compact_signal_beside_diffuse_pigment(color, expected, profile):
    im = np.full((480, 640, 3), 45, np.uint8)
    im[150:168, 300:306] = (60, 140, 188)
    cv2.circle(im, (320, 159), 3, color, -1)
    lamps = [Obstacle(None, 'traffic light', .9, b) for b in [(300, 150, 306, 168), (317, 150, 323, 168)]]
    cfg = {'live': {'active': True}, 'vehicle': {profile: True}}
    recognizer = TrafficLightRecognizer(cfg, 640, 480)
    for i in range(5):
        signal = recognizer.update(im, lamps, i*.1)
    assert [o.color for o in signal.lamps] == ['off', expected]
    assert signal.state == expected


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('opposite_start', [5.75, 12.])
def test_bend_entry_requires_concurrent_pairs(sign, opposite_start):
    image = np.full((480, 640, 3), 45, np.uint8)
    for side in (-1, 1):
        x = np.linspace(2. if side != sign else opposite_start, 14., 300)
        y = sign*(.39 + .108*x + .0142*x*x) + side*1.75*np.hypot(1., .108+.0284*x)
        edges = [np.column_stack(CAM.ground_to_image(x, -y+offset)) for offset in (.07, -.07)]
        cv2.fillPoly(image, [np.rint(np.vstack([edges[0], edges[1][::-1]])).astype(np.int32)], (235,)*3)
    model = MarkedLane(config.load_config(), CAM, VEH)
    for t in (0., .1, .2):
        result = observe(model, image, t)
    if opposite_start > 10:
        assert result is None
    else:
        assert result.valid and result.target_y_m == pytest.approx(-sign*1.84, abs=.05)


def test_duplicate_loss_clears_steering_history():
    cfg = config.load_config()
    model = MarkedLane(cfg, CAM, VEH)
    estimator = CorridorSteeringEstimator(cfg, vehicle=VEH)
    prediction = PredictionOutput()
    for t in (0., .1, .2):
        turn = estimator.update(prediction, t, observe(model, road_image(-.017), t))
    assert turn.valid and turn.filter_target_deg > 0
    missing = observe(model, road_image(sides=()), .2)
    assert not estimator.update(prediction, .2, missing).valid
    for t in (.3, .4, .5):
        turn = estimator.update(prediction, t, observe(model, road_image(.017), t))
    assert turn.valid and turn.filter_target_deg < 0


@pytest.mark.parametrize('bend,should_wait', [(-.017, False), (.017, True), (0., True)])
def test_only_an_established_bend_towards_the_opening_is_consistent(bend, should_wait):
    from ruralav.perception.side_opening import SideOpening
    from test_side_opening import OPENING
    model = MarkedLane(config.load_config(), CAM, VEH)
    detector = SideOpening()
    for t in (0., .1, .2, .3, .4):
        g = observe(model, road_image(bend), t)
        side = detector.update(OPENING, .4, t, g)
    assert bool(side) == should_wait
    if should_wait:
        assert detector.update(OPENING, .4, .5, g) == "左"


@pytest.mark.parametrize("extent,accepted", [(7., True), (6.75, False)])
def test_target_requires_paint_up_to_the_actual_preview_station(monkeypatch, extent, accepted):
    model = MarkedLane(config.load_config(), CAM, VEH)
    detector = model.detector
    image = road_image(.015)
    rows, lateral, strength = detector.candidates(image)
    keep = detector.forward[rows] <= extent
    monkeypatch.setattr(detector, "candidates", lambda _: (rows[keep], lateral[keep], strength[keep]))
    for t in (0., .1, .2):
        g = observe(model, image, t)
    if accepted:
        assert g.valid and g.target_x_m == model.lane.extent_m == extent
    else:
        assert g is None and model.lane.reason == "short_support"


def test_early_bend_evidence_cannot_release_an_existing_junction_stop():
    from ruralav.perception.side_opening import SideOpening
    from test_side_opening import OPENING
    from ruralav.types import RoadGuidanceOutput
    x = np.arange(2.25, 7.01, .25)
    y = .04-.043*x+.008*x*x
    guide = RoadGuidanceOutput(valid=True, source='painted_lane',
                               center_ground=np.column_stack((x, y)), target_y_m=y[-1])
    detector = SideOpening()
    for t in (0., .1, .2):
        assert not detector.update(OPENING, .4, t, guide)
    for t in (.3, .4, .5):
        side = detector.update(OPENING, .4, t, RoadGuidanceOutput())
    assert side == '左'
    assert detector.update(OPENING, .4, .6, guide) == '左'


@pytest.mark.parametrize('profile', ['live_camera', 'carla_live_vision'])
def test_printed_header_is_not_an_amber_light_but_a_luminous_core_is_preserved(profile):
    from test_carla_lane_lamps import printed_panel
    config = {'live': {'active': True}, 'vehicle': {profile: True}}
    rec = TrafficLightRecognizer(config, 640, 480)
    im = np.full((480, 640, 3), 45, np.uint8)
    im[115:143, 300:312] = printed_panel()
    lights = [Obstacle(None, 'traffic light', .7, (300, 115, 312, 143))]
    assert rec.update(im, lights, .0).raw_state == 'none'
    cv2.circle(im, (306, 128), 4, (0, 190, 255), -1)
    cv2.circle(im, (306, 128), 2, (255, 255, 255), -1)
    assert rec.update(im, lights, .1).raw_state == 'yellow'


def test_irregular_slow_inference_and_actual_frame_loss_are_different():
    image = road_image()
    model = MarkedLane(config.load_config(), CAM, VEH)
    results = [observe(model, image, t, speed=0.) for t in (0., .228, .456, .576, .866, 1.094)]
    assert [bool(x.valid) for x in results] == [False, False, True, True, True, True]
    assert min(model.lane.left_continuous_m, model.lane.right_continuous_m) >= 7.
    assert not observe(model, image, 1.8, speed=0.).valid
    assert not observe(model, image, 2.028, speed=0.).valid
    assert observe(model, image, 2.256, speed=0.).valid
    model.reset()
    for t in (0., .1, .2):
        last = observe(model, image, t)
    assert last.valid and not observe(model, image, .5).valid
