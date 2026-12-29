"""End-to-end guard tests for pavement-only support and brake-time review.

These tests deliberately keep an obstacle in the perception/advisory inputs.
Pavement evidence may repair a fit, but cannot certify an obstacle or clear a
brake without a fresh, valid low-height observation.
"""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ruralav import pipeline
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.local_lane import LaneEstimate
from ruralav.perception.passing import HazardAssessor, confirmed_low_profile, object_size
from ruralav.perception.road_loss import ego_ground_homography
from ruralav.perception.surface_evidence import (SurfaceEvidence, SurfaceMatch, moving_patches_outside_path,
                                                 rolling_patch_support)
from ruralav.pipeline import Pipeline
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import (Advisory, FrameResult, Obstacle, PredictionOutput, RoadGeometry,
                           RoadGuidanceOutput, SteeringOutput, VehicleTurn, VisualMotion)
from ruralav.vehicle.camera_policy import MAX_CAMERA_AGE_S, CameraFeedback, CameraPolicy
from ruralav.vehicle.controller import VehicleController
from ruralav.vehicle.mapping import target_from_result
from test_local_cruise import road_image
from test_roaming_modes import PROFILES, replay
from test_shared_camera_modes import CARLA, _live_profile


CAM = CameraModel(640, 480, 268.511, 268.511, 320., 240., pitch=0., yaw=0.,
                  height_m=1.35, calibrated=True)


def _asphalt():
    # Texture on both sides of the object for independent registration.
    texture = np.random.default_rng(5).integers(105, 145, (480, 640), dtype=np.uint8)
    return cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)


def _pavement_object():
    # A small, low footprint near the bottom of this calibrated image.
    box = (307., 401., 333., 411.)
    width, height = object_size(CAM, box, (640, 480))
    assert 0. < width <= .6 and 0. < height <= .12
    return Obstacle(41, 'object', .4, box, zone='near', distance_m=2.1,
                    distance_forward_m=2.1, distance_lateral_m=0.,
                    distance_source='ground_calibrated', distance_status='estimated',
                    distance_observation_m=2.1)


@pytest.mark.parametrize('change', [
    dict(observation_age_s=.1), dict(distance_conflict=True), dict(distance_limited=True),
    dict(distance_borrowed=True), dict(distance_observation_m=np.nan), dict(distance_m=np.nan),
    dict(distance_source='track_predicted'), dict(wiper_overlap=.1), dict(track_id=None),
    dict(box=(307., 352., 333., 411.)), dict(cls='rock'), dict(distance_forward_m=-1.),
])
def test_rolling_patch_requires_a_fresh_range_and_the_whole_low_footprint(change):
    assessor = HazardAssessor({}, 640, 480)
    ob = replace(_pavement_object(), **change)
    match = SurfaceMatch(None, np.eye(3), (), None, ob.box, 'patch')
    assert not rolling_patch_support([ob], {id(ob): match}, CAM, assessor, 1.2)


def test_rolling_patch_requires_the_same_isolated_box_and_limited_speed():
    assessor = HazardAssessor({}, 640, 480)
    ob = _pavement_object()
    match = SurfaceMatch(None, np.eye(3), (), None, tuple(ob.box), 'patch')
    assert rolling_patch_support([ob], {id(ob): match}, CAM, assessor, 1.2) == {id(ob)}
    assert not confirmed_low_profile(ob)
    changed = replace(ob, box=(ob.box[0] + 1., *ob.box[1:]))
    other = replace(ob, track_id=42, cls='rock', box=(320., 404., 346., 411.))
    assert not rolling_patch_support([changed], {id(changed): match}, CAM, assessor, 1.2)
    assert not rolling_patch_support([ob, other], {id(ob): match}, CAM, assessor, 1.2)
    for speed in (0., .8, 3.01, np.nan):
        assert not rolling_patch_support([ob], {id(ob): match}, CAM, assessor, speed)


@pytest.mark.parametrize('interruption', ['none', 'unconfirmed', 'occlusion', 'gap', 'track', 'shadow'])
def test_only_confirmed_patch_can_be_rechecked_against_fixed_moving_reference(interruption):
    evidence = SurfaceEvidence()
    image = _asphalt()
    image[403:409, 308:332] = 210
    transform = ego_ground_homography(CAM, 1., .4, 0.)
    previous = cv2.warpPerspective(image, np.linalg.inv(transform), (640, 480))
    pavement = np.ones((240, 320), np.float32)
    ob = _pavement_object()
    motion = VisualMotion(valid=True, observation_dt_s=.2, yaw_rate_deg_s=0.)

    def observe(frame, stamp, speed, clear=True):
        patches, covers = evidence.update(frame, pavement, [ob], CAM, stamp, motion, speed,
                                          clear=clear, low_height_m=.12)
        assert not covers
        return patches

    assert not observe(previous, 0., 2.)
    previous.fill(0)  # camera buffer recycled after each observation
    moving = observe(image, .2, 2.)
    reference = moving[id(ob)]
    evidence.retain([ob], {} if interruption == 'unconfirmed' else moving)
    stopped = image.copy()
    image.fill(0)
    if interruption == 'track':
        ob = replace(ob, track_id=42)
    if interruption == 'shadow':
        stopped[405:410, 312:320] = 0
    t = .6 if interruption == 'gap' else .4
    matches = observe(stopped, t, 0., clear=interruption != 'occlusion')
    if interruption == 'none':
        assert matches[id(ob)] is reference
        assert not rolling_patch_support([ob], matches, CAM, HazardAssessor({}, 640, 480), 0.)
    else:
        assert not matches
    evidence.retain([ob], matches)
    # Repeated static frames must neither create nor replace a reference.
    again = observe(reference.anchor.copy(), t+.2, 0.)
    assert again.get(id(ob)) is (reference if interruption == 'none' else None)


@pytest.mark.parametrize('positions,occupied,blocked', [
    (((570, 374),), False, False),   # right of all four bands
    (((40, 368),), False, False),    # left
    (((570, 399),), False, True),    # below the last observed paint row
    (((310, 369),), True, True),     # on our path
    (((40, 368), (310, 369)), True, True),
])
def test_moving_patch_restart_requires_positive_separation_in_each_camera_path(
        replay, monkeypatch, positions, occupied, blocked):
    image = _asphalt()
    paint = road_image()
    image[paint > 200] = paint[paint > 200]
    road = np.ones((240, 320), np.float32)
    road[:124] = 0.
    now, specs = image.copy(), []
    for i, (x, y) in enumerate(positions):
        # A 12-pixel box exercises the real calibrated ground ranger, its
        # camera-to-bumper offset and the profile's manual distance scale.
        specs.append((41+i, 'object', .4, (x, y, x+26, y+12)))
        now[y+3:y+9, x+1:x+25] = 210
    motion = VisualMotion(valid=True, observation_dt_s=.228, yaw_rate_deg_s=0.,
                          confidence=.92, sd_rate_deg_s=.1)
    transform = ego_ground_homography(CAM, 1., .456, 0.)
    previous = cv2.warpPerspective(now, np.linalg.inv(transform), (640, 480))

    registered = set()

    def record_registration(obstacles, *args):
        accepted = rolling_patch_support(obstacles, *args)
        registered.update(ob.track_id for ob in obstacles if id(ob) in accepted)
        return accepted

    monkeypatch.setattr(pipeline.VisualMotionTracker, 'update', lambda *a, **kw: motion)
    monkeypatch.setattr(pipeline, 'rolling_patch_support', record_registration)
    exposures = [(image, (), 'none')] * 5 + [(previous, (), 'none'), (now, specs, 'none')]
    profiles = PROFILES if not blocked else (CARLA / 'client_vision.yaml',)
    for profile in profiles:
        registered.clear()
        result = replay(profile, road, exposures, speed_kmh=7.2)[-1]
        assert registered == {spec[0] for spec in specs}
        assert len(result.obstacles) == len(specs)
        assert all(ob.distance_status == 'low' and ob.clear_kind == 'pending'
                   and not confirmed_low_profile(ob) for ob in result.obstacles)
        assert any(ob.in_corridor for ob in result.obstacles) == occupied
        # At 2 m/s these on-path contacts have less than a metre left in
        # view. The road fit remains valid, but a brake must now take priority.
        assert result.advisory.state == ('WAIT' if occupied else 'CRUISE')
        if occupied:
            assert result.advisory.decision.initial_state == 'SLOW'
            assert 'surface' in result.advisory.decision.constraints
        guide = result.road_guidance
        assert guide.valid and guide.vehicle_anchored and guide.source == 'painted_lane'
        assert guide.restart_path_blocked == blocked
        assert guide.restart_path_verified != blocked


@pytest.fixture
def flank_scene():
    # Keep the coarse in_corridor vote false even when one precise path
    # overlaps below. A missing or conflicting observation must then veto.
    band = np.array([[120., 420.], [260., 300.], [380., 300.], [520., 420.]])
    lane = LaneEstimate(True, 'tracking', left_rows=20, right_rows=18, extent_m=9.)
    markings = SimpleNamespace(locked=True, straight_entry=True, crossing=False, boundary_hold=False,
                               times=[.6, .8, 1.], lane=lane, camera=CAM, body_width=1.837, band=band)
    marked = RoadGuidanceOutput(valid=True, source='painted_lane', width_m=2.337, polygon_px=band)
    prediction = PredictionOutput(valid=True, source='constant_speed_yaw', motion_observation_status='observed',
                                  width_m=1.837)
    guidance = replace(marked, vehicle_anchored=True, restart_path_verified=True, polygon_px=band.copy())
    ob = replace(_pavement_object(), box=(570., 382., 596., 392.), distance_m=3.3,
                 distance_lateral_m=-2.33, size_width_m=.23, clear_kind='pending')
    scene = dict(pending={id(ob)}, obstacles=[ob], t=1., markings=markings, marked=marked, prediction=prediction,
                 predicted_corridor=band.copy(), planned=replace(marked, polygon_px=band.copy()), guidance=guidance)
    assert moving_patches_outside_path(**scene)
    return scene


@pytest.mark.parametrize('name', ['marked', 'predicted_corridor', 'planned', 'guidance'])
@pytest.mark.parametrize('fault', ['missing', 'touch', 'overlap', 'short', 'nan', 'degenerate'])
def test_each_band_must_span_the_patch_and_be_clear_over_its_whole_width(flank_scene, name, fault):
    item = flank_scene[name]
    band = item if name == 'predicted_corridor' else item.polygon_px
    if fault == 'missing':
        flank_scene[name] = None
    elif fault == 'touch':
        band[-1, 0] = 566.  # exact boundary of the four-pixel surround
    elif fault == 'overlap':
        band[-1, 0] = 572.
    elif fault == 'short':
        band[[0, -1], 1] = 391.
    elif fault == 'nan':
        band[1, 0] = np.nan
    elif fault == 'degenerate':
        band[:, 0] = 320.
    assert not moving_patches_outside_path(**flank_scene)


@pytest.mark.parametrize('name,changes', [
    ('markings', dict(times=[.6, .8])), ('markings', dict(locked=False)), ('markings', dict(crossing=True)),
    ('markings', dict(boundary_hold=True)), ('markings', dict(lane=None)),
    ('prediction', dict(motion_observation_age_s=.1)), ('prediction', dict(wiper_guard_active=True)),
    ('prediction', dict(motion_observation_status='missing')), ('prediction', dict(width_m=1.)),
    ('marked', dict(observation_age_s=.1)), ('planned', dict(partially_visible=True)),
    ('guidance', dict(restart_path_verified=False)), ('guidance', dict(restart_path_blocked=True)),
    ('guidance', dict(vehicle_anchored=False)), ('guidance', dict(pavement_unverified=True)),
    ('guidance', dict(source='visual_fork')), ('guidance', dict(valid=False)),
    ('obstacle', dict(in_corridor=True)), ('obstacle', dict(distance_lateral_m=2.33)),
    ('obstacle', dict(distance_lateral_m=np.nan)), ('obstacle', dict(distance_scale=2.)),
    ('obstacle', dict(detector_box=(510., 382., 572., 392.))),
])
def test_separation_cannot_replace_unknown_or_conflicting_evidence(flank_scene, name, changes):
    item = flank_scene['obstacles'][0] if name == 'obstacle' else flank_scene[name]
    for key, value in changes.items():
        setattr(item, key, value)
    assert not moving_patches_outside_path(**flank_scene)


def test_separation_requires_every_pending_track_in_the_current_exposure(flank_scene):
    flank_scene['pending'].add(-1)
    assert not moving_patches_outside_path(**flank_scene)


def _unconfirmed_frame(cfg, kind):
    ob = Obstacle(73, 'object', .4, (307., 405., 333., 410.), in_corridor=True,
                  zone='near', clear_kind=kind, low_profile_confirmed=(kind == 'low'),
                  size_height_m=.05, size_width_m=.2,
                  distance_source='unavailable', distance_status='unavailable')
    assert not confirmed_low_profile(ob)

    advisory = AdvisoryFSM(cfg).update(RoadGeometry(status='ok', confidence=.9), [ob],
                                       11., True, speed_mps=1.2, corridor_verified=True)
    assert advisory.state == 'SLOW'
    return FrameResult(210, 11., RoadGeometry(status='ok', confidence=.9), SteeringOutput(),
                       obstacles=[ob], advisory=advisory, calibrated=True,
                       prediction=PredictionOutput(raw_speed_mps=1.2, speed_source='sensor'),
                       steering_wheel_turn=VehicleTurn(valid=True, source='steering_wheel_corridor',
                                                       angle_deg=0., measurement_kind='suggested'),
                       road_guidance=RoadGuidanceOutput(valid=True, near_connected=True,
                                                        vehicle_anchored=True, restart_path_blocked=True),
                       lane_capture_time=11.)


def _submit(cfg, policy, frame, *, latency=.05, feedback_ttl=.25):
    now = frame.lane_capture_time + latency
    planned = target_from_result(frame, cfg['vehicle'], cfg['steering_wheel']['steering_ratio'])
    if frame.advisory.state == 'SLOW':
        assert planned.mode == 'slow' and planned.steer_units is not None
    feedback = CameraFeedback(3.6 * frame.prediction.raw_speed_mps, frame.prediction.speed_source,
                              now + feedback_ttl, observed_at=frame.lane_capture_time)
    final = policy.evaluate(frame, planned, now, fresh=True, outage=False, feedback=feedback)
    policy.controller.set_target(final, now)
    return final


@pytest.mark.parametrize('kind', ['pending', 'low'])
@pytest.mark.parametrize('brake_sent', [True, False], ids=['braked', 'throttle_released_only'])
def test_weak_surface_cannot_cancel_camera_stop_between_release_and_brake(kind, brake_sent):
    cfg = load_config(None)
    controller = VehicleController(cfg['vehicle'])
    controller.engage(10.)
    controller.motion, controller.gear, controller.steer = 'rolling', 'D', 0
    controller.throttle, controller.brake = controller.throttle_for['cruise'], 0
    policy = CameraPolicy(cfg, controller, camera_control=True)
    weak = _unconfirmed_frame(cfg, kind)
    wait = replace(weak, frame_idx=209, t_s=10.7, lane_capture_time=10.7, advisory=Advisory('WAIT'))
    assert _submit(cfg, policy, wait).mode == 'hold'
    release = controller.poll(10.75)
    assert (release.kind, release.value) == ('throttle', controller.released)
    controller.sent(10.75)
    assert controller.motion == 'rolling'
    if brake_sent:
        brake = controller.poll(10.91)
        assert (brake.kind, brake.value) == ('brake', controller.hold_brake)
        controller.sent(10.91)

    # Both exposures are fresh. In the delayed-poll case the only command
    # sent before the second frame was the throttle release for the stop.
    final = _submit(cfg, policy, weak)
    if not brake_sent:
        brake = controller.poll(11.06)
        assert (brake.kind, brake.value) == ('brake', controller.hold_brake)
        controller.sent(11.06)
    assert controller.motion == 'braked'
    assert final.mode == 'hold'
    later = controller.poll(11.22)
    assert later is None or later.kind == 'status'
    if later is not None:
        controller.sent(11.22)

    # Once the obstacle has left, steering alone cannot make stale vision or
    # expired feedback current. A new verified frame should then release it.
    assert MAX_CAMERA_AGE_S == .6
    clear = replace(weak, obstacles=[], advisory=Advisory('CRUISE'),
                    road_guidance=replace(weak.road_guidance, restart_path_blocked=False,
                                          restart_path_verified=True))
    for index, stamp, latency, ttl in [(211, 11.3, .61, .25), (212, 12., .05, -.01)]:
        frame = replace(clear, frame_idx=index, t_s=stamp, lane_capture_time=stamp)
        assert _submit(cfg, policy, frame, latency=latency, feedback_ttl=ttl).mode == 'hold'
    ready = replace(clear, frame_idx=213, t_s=12.2, lane_capture_time=12.2)
    assert _submit(cfg, policy, ready).mode == 'cruise'
    assert controller.poll(12.26).kind == 'start'


@pytest.mark.parametrize('adapter', [True, False])
def test_unconfirmed_near_object_requires_two_fresh_clear_frames_after_brake(adapter):
    from ruralav.planning.camera_decision import camera_decision

    cfg = load_config(None)
    c = VehicleController(cfg['vehicle'])
    c.engage(10.)
    c.motion, c.gear, c.steer, c.throttle = 'rolling', 'D', 0, c.released
    policy = CameraPolicy(cfg, c, camera_control=True)
    weak = _unconfirmed_frame(cfg, 'low')
    missing = replace(weak.road_guidance, valid=False, restart_path_blocked=False)
    adv = camera_decision(weak.advisory, missing, weak.steering_wheel_turn, occupied_near_path=True)
    assert adv.state == 'WAIT' and adv.decision.constraints == ('occupied_near_path', 'path')
    assert _submit(cfg, policy, replace(weak, advisory=adv, road_guidance=missing)).mode == 'hold'
    assert c.poll(11.06).kind == 'brake'
    c.sent(11.08)

    def observe(stamp, *, blocked=False, measured=None, source='sensor'):
        guide = replace(weak.road_guidance, restart_path_blocked=blocked, restart_path_verified=not blocked)
        frame = replace(weak, lane_capture_time=stamp, t_s=stamp, obstacles=[], road_guidance=guide,
                        prediction=replace(weak.prediction, speed_source=source, raw_speed_mps=.2))
        now = stamp + .05
        feedback = CameraFeedback(.72, source, now+.25, observed_at=measured if measured is not None else stamp)
        target = target_from_result(frame, cfg['vehicle'], cfg['steering_wheel']['steering_ratio'])
        final = policy.evaluate(frame, target, now, fresh=True, outage=False, feedback=feedback if adapter else None)
        c.set_target(final, now)
        return final.mode

    assert observe(11.12, measured=11.07, source='sensor' if adapter else 'live_operator') == 'hold'
    assert observe(11.25) == 'hold'
    assert observe(11.45, blocked=True) == 'hold'
    assert observe(11.65) == 'hold'
    assert observe(11.65) == 'hold'
    assert observe(11.85) == 'hold'
    assert observe(12.5) == 'hold'
    assert observe(12.7) == 'slow'
    assert c.poll(12.76).kind == 'start'
    c.sent(12.77)
    assert observe(12.9) == 'slow'


@pytest.mark.parametrize('moving', [False, True], ids=['stopped', 'rolling_exposure'])
def test_braked_vehicle_needs_fresh_low_observations_and_a_verified_path_to_start(replay, monkeypatch, moving):
    """Exercise the whole planner and sender with controlled detector and range observations."""
    profile = CARLA / 'client_vision.yaml'
    cfg = _live_profile(profile)
    cfg['vehicle']['transport']['dry_run'] = True
    image = road_image()
    road = np.ones((240, 320), np.float32)
    road[:124] = 0.
    ob = _pavement_object()
    spec = ob.track_id, ob.cls, ob.score, ob.box
    observations = iter(['low'] * 4 + ['estimated'] * 7)

    def measure(self, objects, t, pending, occlusion):
        for o in objects:
            o.distance_m = o.distance_forward_m = o.distance_observation_m = ob.distance_m
            o.distance_lateral_m = 0.
            o.distance_source = ob.distance_source
            o.distance_status = next(observations)
        return 0.

    def match(self, img, prob, objects, *args, **kwargs):
        return {id(o): SurfaceMatch(img, np.eye(3), (), img, o.box, 'patch') for o in objects}, {}

    monkeypatch.setattr(Pipeline, '_range_exposure', measure)
    if moving:
        monkeypatch.setattr(SurfaceEvidence, 'update', match)
    sequence = [(image, (), 'none')] * 5 + [(image, (spec,), 'none')] * 11
    trace = replay(profile, road, sequence, speed_kmh=4.32 if moving else 0.)[5:]
    controller = VehicleController(cfg['vehicle'])
    controller.engage(0.)
    controller.motion, controller.gear, controller.steer = 'braked', 'D', 0
    controller.last_rolling_brake_at = trace[0].t_s - .1
    policy = CameraPolicy(cfg, controller, camera_control=True)
    for i, frame in enumerate(trace):
        target, = frame.obstacles
        assert target.in_corridor
        assert target.clear_kind == ('pending' if i < 2 else 'low')
        assert confirmed_low_profile(target) == (i >= 6)
        guide = frame.road_guidance
        final = _submit(cfg, policy, replace(frame, lane_capture_time=frame.t_s))
        if i < 6:
            if moving:
                assert guide.valid and guide.restart_path_blocked and not guide.restart_path_verified
            assert final.mode == 'hold'
        if final.mode == 'slow':
            assert confirmed_low_profile(target)
            assert guide.valid and guide.restart_path_verified and not guide.restart_path_blocked
            start = controller.poll(frame.t_s + .06)
            assert start.kind == 'start'
            controller.sent(frame.t_s + .06)
            assert controller.motion == 'rolling'
            break
    else:
        pytest.fail('A confirmed low object on a freshly verified road never released the brake')


@pytest.mark.parametrize('fault', [None, 'conflict', 'stale', 'borrowed', 'edge', 'shadow', 'neighbour',
                                  'predicted', 'limited', 'contrast', 'too_tall', 'missing', 'underfoot'])
def test_tentative_paint_fit_keeps_original_obstacle_hole_and_never_advances_height_votes(fault):
    assessor = HazardAssessor({}, 640, 480)
    ob = _pavement_object()
    changes = {
        'conflict': dict(distance_conflict=True), 'stale': dict(observation_age_s=.1),
        'borrowed': dict(distance_borrowed=True), 'edge': dict(box=(0., 401., 26., 411.)),
        'predicted': dict(distance_source='track_predicted'), 'limited': dict(distance_limited=True),
        'contrast': dict(classification_source='contrast'), 'too_tall': dict(box=(307., 357., 333., 411.)),
        'missing': dict(distance_observation_m=np.nan), 'underfoot': dict(box=(307., 468., 333., 478.)),
    }
    ob = replace(ob, **changes.get(fault, {}))
    objects = [ob]
    if fault == 'neighbour':
        objects.append(Obstacle(99, 'person', .9, (335., 374., 368., 407.)))
    current = np.ones((240, 320), np.float32)
    if fault == 'shadow':
        current[204, 159] = .2
    masked = current.copy()
    masked[197:209, 150:170] = 0.
    tentative = set()
    assert not assessor.current_low_support(objects, CAM, 5., paint_only=tentative)
    result = pipeline._paint_observation(masked, current, objects, tentative, 640, 480)
    assert not assessor.low_streaks and not assessor.tracks and not confirmed_low_profile(ob)
    assert not masked[204, 159]
    assert bool(result[204, 159]) == (fault is None)
    assert bool(tentative) == (fault is None)


@pytest.mark.parametrize('profile', PROFILES)
def test_stationary_paint_and_height_votes_share_only_fresh_exposures(replay, monkeypatch, profile):
    image = road_image()
    road = np.ones((240, 320), np.float32)
    road[:124] = 0.
    spec = (41, 'object', .62, (333., 383., 359., 394.))
    observations = iter(['low'] * 5 + ['estimated'] * 4 + ['low'])

    def measure(self, objects, t, pending, occlusion):
        ob, = objects
        ob.distance_m = ob.distance_forward_m = ob.distance_observation_m = 1.54
        ob.distance_lateral_m = -.2
        ob.distance_source = 'ground_depth_fused'
        ob.distance_status = next(observations)
        return 0.

    monkeypatch.setattr(Pipeline, '_range_exposure', measure)
    trace = replay(profile, road, [(image, (spec,), 'none')] * 10, speed_kmh=0.)
    for i, frame in enumerate(trace):
        target, = frame.obstacles
        assert target.in_corridor
        assert confirmed_low_profile(target) == (i in (7, 8))
        if i in (7, 8):
            assert frame.road_guidance.source == 'painted_lane'
            assert frame.road_guidance.restart_path_verified and frame.steering_wheel_turn.valid
            assert frame.advisory.state == 'SLOW'
        else:
            assert frame.advisory.state in ('WAIT', 'STOP')
            assert not frame.road_guidance.restart_path_verified
            assert 'occupied_near_path' in frame.advisory.decision.constraints
