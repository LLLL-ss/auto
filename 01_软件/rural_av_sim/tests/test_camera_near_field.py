"""A valid lane beyond the bonnet cannot clear a missing near obstruction."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.perception.surface_evidence import NearFieldGuard
from test_local_cruise import road_image
from test_roaming_modes import PROFILES, replay
from test_surface_observation_flow import CAM, _pavement_object


def contact(track=41, **changes):
    return replace(_pavement_object(), track_id=track, in_corridor=True, **changes)


def lost():
    guard = NearFieldGuard()
    assert not guard.update([contact()], CAM, .875, 2.4, 0.)
    assert guard.update([], CAM, .875, 0., .24)
    return guard


@pytest.mark.parametrize('fault', ['none', 'other', 'ambiguous', 'flow', 'conflict', 'stale', 'wiper',
                                   'old', 'unconfirmed', 'limited', 'borrowed', 'low_score', 'missing'])
def test_only_current_same_obstacle_with_verified_height_can_clear_blind_stop(fault):
    guard = lost()
    ob = contact(clear_kind='low', low_profile_confirmed=True)
    opts = {'other': dict(track_id=23), 'flow': dict(detection_source='optical_flow'),
            'conflict': dict(distance_conflict=True), 'stale': dict(observation_age_s=.1),
            'wiper': dict(wiper_overlap=.2), 'unconfirmed': dict(low_profile_confirmed=False),
            'limited': dict(distance_limited=True), 'borrowed': dict(distance_borrowed=True),
            'low_score': dict(distance_status='low')}
    boxes = [replace(ob, **opts.get(fault, {}))]
    if fault == 'ambiguous':
        boxes.append(contact())
    if fault == 'missing':
        boxes = []
    for i in range(12):
        assert guard.update([], CAM, .875, 0., .5 + .2*i)
    assert guard.update(boxes, CAM, .875, 0., 2.7 if fault == 'old' else 3.) == (fault != 'none')
    guard.reset()
    assert not guard.update([], CAM, .875, 0., 0.)


@pytest.mark.parametrize('cam,speed,stamp,clear', [(None, 0., .2, True), (CAM, math.nan, .2, True),
                                                 (CAM, 0., 0., True), (CAM, 0., .51, True),
                                                 (CAM, 0., .2, False)])
def test_an_unobservable_contact_cannot_be_dropped(cam, speed, stamp, clear):
    guard = NearFieldGuard()
    guard.update([contact()], CAM, .875, 0., 0.)
    assert guard.update([], cam, .875, speed, stamp, clear=clear)


def test_clear_visible_ground_and_a_verified_cover_do_not_leave_an_orphaned_stop():
    guard = NearFieldGuard()
    guard.update([contact()], CAM, .875, 0., 0.)
    assert not guard.update([], CAM, .875, 0., .2)
    guard = lost()
    ob = contact()
    assert not guard.update([ob], CAM, .875, 0., .5, covers={id(ob)})


def test_release_is_individual_for_two_occupants():
    guard = NearFieldGuard()
    assert not guard.update([contact(), contact(42)], CAM, .875, 2.2, .1)
    assert guard.update([], CAM, .875, 0., .3)
    first, second = contact(), contact(42)
    assert guard.update([first], CAM, .875, 0., .5, covers={id(first)})
    assert not guard.update([second], CAM, .875, 0., .7, covers={id(second)})


def test_brake_uses_current_lens_and_speed_and_cannot_clear_itself_at_rest():
    ob = contact(zone='mid', box=(314., 312., 327., 320.))
    guard = NearFieldGuard()
    limits = dict(reaction=1., decel=2.5)
    # About 2.5 m of visible ground remain in this crop. The same speed is
    # safe for visibility only on the wider crop. No metric range is changed.
    assert not guard.update([ob], CAM, .98, 2., 0., **limits)
    assert not guard.update([ob], CAM, .875, 1., .2, **limits)
    assert not guard.update([replace(ob, in_corridor=False)], CAM, .875, 3., .4, **limits)
    assert guard.update([ob], CAM, .875, 2., .6, **limits)
    assert guard.braking == {41} and not guard.hidden
    assert guard.update([ob], CAM, .875, .1, .8, **limits)
    for step in range(10):
        assert guard.update([], CAM, .875, 0., 1.+step*.2, **limits)
    assert guard.braking == {41} and not guard.hidden
    good = replace(ob, clear_kind='low', low_profile_confirmed=True)
    assert guard.update([replace(good, track_id=42)], CAM, .875, 0., 3., **limits)
    assert guard.update([good], CAM, .875, 0., 3., **limits)
    assert not guard.update([good], CAM, .875, 0., 3.2, **limits)


@pytest.mark.parametrize('profile', PROFILES)
def test_no_restart_after_braking_for_mid_zone_contact_that_stops_growing(replay, profile):
    road = np.ones((240, 320), np.float32)
    road[:124] = 0.
    image = road_image()
    empty = (image, (), 'none')
    ob = (41, 'object', .5, (310., 337., 331., 348.))
    trace = replay(profile, road, [empty]*5 + [(image, (ob,), 'none')] + [empty]*12, speed_kmh=9.)
    assert trace[5].obstacles[0].in_corridor and trace[5].obstacles[0].zone == 'mid'
    for out in trace[5:]:
        assert out.advisory.state in ('WAIT', 'STOP')
        assert out.road_guidance.restart_path_blocked and not out.road_guidance.restart_path_verified
        assert 'surface' in out.advisory.decision.constraints


@pytest.mark.parametrize('profile', PROFILES)
def test_complete_camera_pipeline_keeps_blind_stop_on_empty_detector_results(replay, profile):
    image = road_image()
    road = np.ones((240, 320), np.float32)
    road[:124] = 0.
    obstruction = (41, 'object', .8, (328., 383., 365., 412.))
    empty = (image, (), 'none')
    sequence = [empty]*5 + [(image, (obstruction,), 'none')] + [empty]*12
    trace = replay(profile, road, sequence, speed_kmh=8.6)
    assert trace[5].obstacles[0].in_corridor
    for result in trace[6:]:
        assert not result.obstacles
        assert result.road_guidance.restart_path_blocked and not result.road_guidance.restart_path_verified
        assert result.advisory.state in ('WAIT', 'STOP')
        assert 'surface' in result.advisory.decision.constraints


def test_tentative_growth_neither_creates_an_obstacle_nor_adds_votes():
    from test_hazard_detector import _detector, IMG
    detector = _detector()
    for i in range(3):
        detector.model.rows = [[600-i, 460+i*6, 630+i, 475+i*6, .36, 2]]
        found = detector.detect(IMG, .2*i)
        candidates = detector.approaching_candidates(.2*i)
        assert candidates == (((599., 466., 631., 481.),) if i == 1 else ())
        assert detector.approaching_candidates(.2*i) == candidates
        assert not detector.approaching_candidates(.2*i+.1)
        assert len(found) == (i == 2)
        assert len(detector.tracks[0].hits) == i+1
    detector.reset()
    assert not detector.approaching_candidates(.4)


def test_caution_is_limited_to_approach_in_path_and_one_short_gap():
    from ruralav.perception.obstacles import approaching_in_path
    corridor = np.array([[213., 460.], [283., 260.], [357., 260.], [427., 460.]])
    assert approaching_in_path([(311, 329, 345, 343)], corridor, 240., 480, .3)
    for box in [(51, 331, 79, 348), (311, 272, 333, 280), (325, 325, 350, math.nan)]:
        assert not approaching_in_path([box], corridor, 240., 480, .3)
    guard = NearFieldGuard()
    assert guard.easing_off(True, 1., 2.)
    assert guard.easing_off(False, 1.2, 2.)
    assert not guard.easing_off(False, 1.3, 2.)
    assert guard.easing_off(True, 2., 2.)
    assert not guard.easing_off(False, 2.5, 2.)


@pytest.mark.parametrize('motion,state,expected', [('rolling', 'CRUISE', 'coast'),
                                                   ('rolling', 'WAIT', 'hold'),
                                                   ('braked', 'CRUISE', 'hold')])
def test_tentative_track_can_only_reduce_throttle(motion, state, expected):
    from ruralav.config import load_config
    from ruralav.planning.camera_decision import camera_decision
    from ruralav.types import Advisory
    from ruralav.vehicle.camera_policy import CameraPolicy
    from ruralav.vehicle.controller import VehicleController
    from test_surface_observation_flow import _submit, _unconfirmed_frame
    cfg = load_config()
    c = VehicleController(cfg['vehicle'])
    c.engage(10.)
    c.motion, c.steer, c.gear, c.throttle = motion, 0, 'D', 200
    policy = CameraPolicy(cfg, c, camera_control=True)
    frame = _unconfirmed_frame(cfg, 'pending')
    frame.obstacles = []
    guide = frame.road_guidance = replace(frame.road_guidance, restart_path_blocked=False,
                                         restart_path_verified=True)
    frame.advisory = camera_decision(Advisory(state), guide, frame.steering_wheel_turn, approaching=True)
    assert _submit(cfg, policy, frame).mode == expected
    command = c.poll(11.1)
    assert command is None or command.kind != 'start'


@pytest.mark.parametrize('fault', ['clear', 'height', 'blind', 'identity', 'stale', 'wiper', 'flow', 'borrowed',
                                   'limited', 'conflict', 'wrong_depth', 'weak', 'unregistered', 'missing', 'no_ground'])
def test_zero_score_component_requires_independent_range_and_current_contact(fault):
    from ruralav.perception.passing import HazardAssessor, confirmed_low_profile
    from ruralav.perception.ranging import ObstacleRanger

    assessor = HazardAssessor({}, 640, 480)
    ranger = ObstacleRanger({}, CAM)
    pavement = np.ones((480, 640), bool)
    guard = lost()
    for i in range(3):
        stamp = .45 + .2*i
        ob = contact(score=0., classification_source='contrast', compact_ground_match=True,
                     box=(309., 358., 327., 367.))
        z = 1.5 if fault == 'wrong_depth' and i == 2 else 2.86
        ranger.update([ob], stamp, np.full_like(pavement, z, dtype=np.float32))
        if z == 2.86:
            assert ob.distance_source == 'ground_depth_fused' and ob.distance_status == 'low'
        assert ob.distance_confidence == ob.score == 0.
        if i == 2:
            changes = {'height': dict(box=(309., 333., 327., 367.)), 'blind': dict(zone='truncated'),
                       'identity': dict(track_id=44), 'stale': dict(observation_age_s=.1),
                       'wiper': dict(wiper_overlap=.1), 'flow': dict(detection_source='optical_flow'),
                       'borrowed': dict(distance_borrowed=True), 'limited': dict(distance_limited=True),
                       'conflict': dict(distance_conflict=True),
                       'weak': dict(score=.1), 'unregistered': dict(compact_ground_match=False),
                       'missing': dict(distance_observation_m=math.nan), 'no_ground': dict(distance_ground_m=math.nan)}
            ob = replace(ob, **changes.get(fault, {}))
        assessor.update([ob], pavement, CAM, stamp)
        released = i == 2 and fault == 'clear'
        assert confirmed_low_profile(ob) == released
        assert guard.update([ob], CAM, .875, 0., stamp) != released


@pytest.mark.parametrize('offset', [0., .846, 1.2])
@pytest.mark.parametrize('fault', ['none', 'depth', 'bearing', 'occluded', 'surface', 'missing', 'behind'])
def test_current_ground_depth_agreement_uses_camera_scale(offset, fault):
    from ruralav.perception.ranging import ObstacleRanger, _Estimate

    ranger = ObstacleRanger({'obstacles': {'distance': {'camera_to_front_m': offset}}}, CAM)
    ground = _Estimate(np.array([3.1-offset, .3]), .2, 'ground', '')
    depth = _Estimate(np.array([2.49-offset, .28]), .2, 'depth', '')
    if fault == 'depth':
        depth = replace(depth, xy=np.array([2.1-offset, .28]))
    elif fault == 'bearing':
        depth = replace(depth, xy=np.array([3.1-offset, -.6]))
    elif fault == 'occluded':
        ground = replace(ground, quality=.6)
    elif fault == 'surface':
        depth = replace(depth, target='visible_surface')
    elif fault == 'missing':
        depth = None
    elif fault == 'behind':
        depth = replace(depth, xy=np.array([-.1, .28]))
    relative_error = ranger._ground_depth_relative_error(ground, depth)
    if fault == 'none':
        assert relative_error == pytest.approx(math.hypot(.61, .02)/math.hypot(3.1, .3))
    elif fault in ('depth', 'bearing'):
        assert relative_error > .25
    else:
        assert math.isnan(relative_error)


@pytest.mark.parametrize('fault', ['none', 'dark', 'displaced', 'masked', 'overlap', 'mono', 'missing_strip'])
def test_compact_measurement_requires_its_own_outline_and_two_road_strips(fault):
    from ruralav.perception.pavement_patch import compact_ground_match
    from test_surface_observation_flow import _asphalt

    image = _asphalt()
    road = np.ones((480, 640), np.float32)
    image[358:367, 313:323] = 235
    image[361:364, 309:327] = 235
    image[358:361, 313:321] = (40, 88, 197)
    previous = image.copy()
    ob = contact(score=0., classification_source='contrast', box=(309., 358., 327., 367.))
    objects = [ob]
    if fault == 'dark':
        image[363:365, 318:321] = 30
    elif fault == 'displaced':
        previous[352:372, 303:332] = 120
    elif fault == 'masked':
        road[362, 319] = .4
    elif fault == 'overlap':
        objects.append(contact(55, box=ob.box))
    elif fault == 'mono':
        image[358:361, 313:321] = 235
    elif fault == 'missing_strip':
        image[342:382, 258:305] = 100
    assert bool(compact_ground_match(image, previous, road, ob, objects, np.eye(3))) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'start_parked', 'duplicate_id', 'missing', 'clock', 'wiper',
                                   'occlusion', 'drift', 'reset'])
def test_compact_standstill_needs_an_unbroken_moving_reference(fault):
    import cv2
    from ruralav.perception.road_loss import ego_ground_homography
    from ruralav.perception.surface_evidence import SurfaceEvidence
    from ruralav.types import VisualMotion
    from test_surface_observation_flow import _asphalt

    image = _asphalt()
    image[358:367, 313:323] = 235
    image[361:364, 309:327] = 235
    image[358:361, 313:321] = (40, 88, 197)
    road = np.ones((480, 640), np.float32)
    ob = contact(score=0., classification_source='contrast', box=(309., 358., 327., 367.))
    evidence = SurfaceEvidence()
    motion = VisualMotion(valid=True, observation_dt_s=.15, yaw_rate_deg_s=0.)
    warp = ego_ground_homography(CAM, 1., .15, 0.)
    earlier = cv2.warpPerspective(image, np.linalg.inv(warp), (640, 480))

    def step(frame, stamp, items, speed=0., clear=True):
        evidence.update(frame, road, items, CAM, stamp, motion, speed, clear=clear, low_height_m=.12)

    step(earlier, 0., [], 1.)
    step(image, .15, [ob], 0. if fault == 'start_parked' else 1.)
    assert ob.compact_ground_match == (fault != 'start_parked')
    items = [ob]
    if fault == 'missing':
        items.clear()
    if fault == 'duplicate_id':
        items.append(replace(ob, box=(400., 348., 422., 358.)))
    if fault == 'occlusion':
        items[0] = replace(ob, wiper_overlap=.1)
    if fault == 'reset':
        evidence.reset()
    step(image.copy(), .15 if fault == 'clock' else .30, items, clear=fault != 'wiper')
    for i in range(1, 7):
        shift = i if fault == 'drift' else 0
        now = np.roll(image, shift, axis=1)
        current = replace(ob, box=tuple(np.array(ob.box) + [shift, 0, shift, 0]))
        step(now, .30+.15*i, [current])
    assert current.compact_ground_match == (fault == 'none')
    assert current.score == 0. and not current.low_profile_confirmed


@pytest.mark.parametrize('fault', ['none', 'too_high', 'missing', 'different', 'moved', 'stale', 'depth'])
def test_detector_handoff_keeps_both_outlines_and_restarts_independent_votes(fault):
    from ruralav.perception.passing import HazardAssessor, confirmed_low_profile
    from ruralav.perception.ranging import ObstacleRanger

    road = np.ones((480, 640), bool)
    assessor, ranger = HazardAssessor({}, 640, 480), ObstacleRanger({}, CAM)
    outline = (309., 357., 327., 367.)
    for i in range(5):
        stamp = 1.+.16*i
        ob = contact(score=0., classification_source='contrast', compact_ground_match=True, box=outline)
        if i >= 2:
            ob = replace(ob, classification_source='detector', score=.36, compact_box=outline,
                         box=(309., 357., 327., 368.))
        ranger.update([ob], stamp, np.full(road.shape, 2.85, dtype=np.float32))
        if i == 4:
            changes = {'too_high': dict(compact_box=(309., 356., 327., 367.)),
                       'missing': dict(compact_box=None), 'different': dict(track_id=17),
                       'moved': dict(compact_ground_match=False), 'stale': dict(observation_age_s=.1),
                       'depth': dict(distance_conflict=True)}
            ob = replace(ob, **changes.get(fault, {}))
        assessor.update([ob], road, CAM, stamp)
        assert confirmed_low_profile(ob) == (fault == 'none' and i == 4)


@pytest.mark.parametrize('fault', ['none', 'one_view', 'large_union', 'upper_row', 'depth', 'different', 'gap'])
def test_short_confirmed_component_still_requires_conservative_height_and_depth(fault):
    from ruralav.perception.passing import HazardAssessor, confirmed_low_profile
    from ruralav.perception.ranging import ObstacleRanger

    road = np.ones((480, 640), bool)
    assessor, ranger = HazardAssessor({}, 640, 480), ObstacleRanger({}, CAM)
    for i in range(3):
        t = 1.+.18*i
        ob = contact(score=0., classification_source='contrast', compact_ground_match=True,
                     compact_multiview=True, box=(318., 356., 334., 363.))
        if i == 2:
            if fault == 'one_view':
                ob.compact_multiview = False
            elif fault == 'different':
                ob.track_id = 13
            elif fault == 'gap':
                t += .4
            elif fault == 'upper_row':
                ob.box = (318., 331., 334., 338.)
        ranger.update([ob], t, np.full(road.shape, 2.95, np.float32))
        if i == 2 and fault == 'depth':
            ob.distance_conflict = True
        scene = [ob]
        if i == 2 and fault == 'large_union':
            scene.append(contact(73, cls='rock', box=(330., 327., 353., 363.)))
        measured, _ = assessor._cluster(ob, scene)
        if i < 2 or fault == 'none':
            assert measured.box == (318., 355., 334., 364.)
        assessor.update(scene, road, CAM, t)
        assert confirmed_low_profile(ob) == (i == 2 and fault == 'none')


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('touching', ['first', 'second', 'third'])
def test_cluster_uses_contour_before_growing_transitive_hazards(touching, reverse):
    from ruralav.perception.passing import HazardAssessor

    items = [contact(41, box=(300., 351., 320., 360.), compact_box=(300., 351., 322., 360.)),
             contact(42, box=(324., 351., 340., 360.), compact_box=(322., 351., 340., 360.)),
             contact(43, box=(340., 319., 350., 357.))]
    separate = contact(44, box=(354., 340., 370., 350.))
    ob = items[['first', 'second', 'third'].index(touching)]
    original = tuple(ob.box)
    scene = [*items, separate]
    whole, rest = HazardAssessor._cluster(ob, scene[::-1] if reverse else scene)
    assert whole.box == (300., 319., 350., 360.) and rest == [separate]
    assert tuple(ob.box) == original


def test_duplicate_id_breaks_clearance_streak_even_with_identical_boxes():
    from ruralav.perception.passing import HazardAssessor

    assessor = HazardAssessor({}, 640, 480)
    road = np.ones((480, 640), bool)
    for i in range(6):
        ob = contact(box=(309., 358., 327., 367.))
        items = [ob, replace(ob)] if i == 2 else [ob]
        assert bool(assessor.current_low_support(items, CAM, i*.15)) == (i == 5)
        assessor.update(items, road, CAM, i*.15)
        assert all(bool(item.low_profile_confirmed) == (i == 5) for item in items)
        if i == 2:
            assert all(item.clear_kind == 'pending' for item in items)
