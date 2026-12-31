"""Cross-check road motion, detector handoff and signal crops on the camera path."""
from dataclasses import replace
import math

import cv2
import numpy as np
import pytest

from ruralav.perception.hazards import HazardDetector, _Track
from ruralav.perception.lamp_surface import pale_overhead_reflector, split_print
from ruralav.perception.passing import contact_key
from ruralav.perception.road_loss import ego_ground_homography
from ruralav.perception.road_motion import measured_advance, passage_advance, passage_view
from ruralav.perception.surface_evidence import NearFieldGuard
from ruralav.types import TrafficLamp, VisualMotion
from test_braking_outline_reference import _approach_views
from test_surface_observation_flow import CAM, _asphalt


def _view(image, road=None):
    if road is None:
        road = np.ones(image.shape[:2], np.float32)
    return passage_view(image, road, [], CAM, .875)


@pytest.mark.parametrize('fault', ['none', 'stopped', 'reverse', 'invalid', 'masked', 'left', 'right', 'blank'])
def test_forward_progress_needs_two_independent_road_flanks(fault):
    frame = _asphalt()
    distance = {'reverse': -.08, 'stopped': 0.}.get(fault, .08)
    transform = ego_ground_homography(CAM, 1., distance, 0.)
    current = cv2.warpPerspective(frame, transform, (640, 480))
    road = np.ones((240, 320), np.float32)
    if fault in ('left', 'right'):
        road[:, :160] = float(fault == 'right')
        road[:, 160:] = float(fault == 'left')
    if fault == 'blank':
        current.fill(120)
    if fault == 'masked':
        road.fill(0.)
    if fault == 'invalid':
        transform[:] = math.nan
    assert measured_advance(transform, CAM) == pytest.approx(max(distance, 0.) if fault != 'invalid' else 0., abs=.001)
    progress = passage_advance(_view(frame), None if fault == 'invalid' else _view(current, road), CAM)
    if fault == 'none':
        assert .05 < progress <= .085
    else:
        assert progress == 0.


@pytest.mark.parametrize('fault', ['none', 'dial', 'repeat', 'old', 'masked', 'stale', 'no_flow', 'zero',
                                   'invalid_motion', 'wrong_interval', 'turn', 'missing_axle', 'hidden'])
def test_passage_only_tightens_cap_and_never_clears_a_blind_stop(fault):
    guard = NearFieldGuard(None if fault == 'missing_axle' else 2.9)
    _, ob = list(_approach_views())[-1]
    box = (309, 405, 330, 419)
    ob = replace(ob, box=box, compact_box=box, clear_kind='low', low_profile_confirmed=True,
                 road_profile_m=(.2, .11), in_corridor=True, distance_lateral_m=.5, distance_scale=.55)
    ob.road_profile_key = contact_key(ob)
    frame = _asphalt()
    moved = cv2.warpPerspective(frame, ego_ground_homography(CAM, 1., .10, 0.), (640, 480))
    motion = VisualMotion(valid=True, observation_dt_s=.2, yaw_rate_deg_s=0.)
    opts = dict(reaction=1., decel=2.5, pavement=np.ones((480, 640), np.float32))
    key = lambda n: None if fault == 'dial' else n
    guard.update([], CAM, .875, .4, .1, speed_key=key(0), **opts)
    guard.update([ob], CAM, .875, .4, .3, speed_key=key(1), **opts)
    limit = guard.contact_limit_mps
    assert 0. < limit < 1. and guard.passage.remaining_m > 4.
    guard.update([], CAM, .875, .4, .5, motion=motion, speed_key=key(2), image=frame, **opts)
    remaining = guard.passage.remaining_m
    if fault == 'hidden':
        guard.hidden.add(88)
        guard.braking.add(88)
    if fault == 'turn':
        motion.yaw_rate_deg_s = 10.
    if fault == 'invalid_motion':
        motion.valid = False
    if fault == 'wrong_interval':
        motion.observation_dt_s = .1
    stamp = {'repeat': .5, 'stale': .95}.get(fault, .7)
    held = guard.update([], CAM, .875, 0. if fault == 'zero' else .4, stamp, motion=motion,
                        speed_key=key(2 if fault == 'old' else 3), clear=fault != 'masked',
                        image=frame if fault == 'no_flow' else moved, **opts)
    assert held == (fault == 'hidden')
    assert guard.contact_limit_mps == limit
    if fault in ('none', 'dial', 'hidden'):
        assert .05 < remaining-guard.passage.remaining_m <= .08001
        guard.passage.remaining_m = .035
        guard.update([], CAM, .875, .4, .9, motion=motion, speed_key=key(4), image=frame, **opts)
        assert guard.contact_limit_mps == limit  # reverse
        held = guard.update([], CAM, .875, .4, 1.1, motion=motion, speed_key=key(5), image=moved, **opts)
        assert held == (fault == 'hidden') and guard.contact_limit_mps is None
    else:
        assert guard.passage.remaining_m == remaining


@pytest.mark.parametrize('fault', ['none', 'wrong', 'stale', 'missing', 'changed', 'unmatched', 'duplicate'])
def test_braking_handoff_requires_a_continuous_component_and_fresh_box(fault):
    image = _asphalt()
    image[360:372, 314:324] = 235
    image[364:368, 308:330] = 235
    image[360:364, 314:322] = (40, 88, 197)
    now = image.copy()
    if fault == 'changed':
        now[360:372, 308:330] = 125
    component = _Track(5, (305, 357, 333, 375), 'object', .5, 5)
    component.previous = component.box, .3
    component.hits.extend([True, True])
    track = _Track(9, (307., 360.5, 331., 373.5), 'object', .5, 5)
    track.previous = (308., 362., 332., 376.), .3
    track.paired_outline = (6 if fault == 'wrong' else 5, .2 if fault == 'stale' else .3)
    track.hits.extend([True, True])
    history = {track: (track.previous[0], True)}
    if fault == 'duplicate':
        history[object()] = history[track]
    ok = HazardDetector._first_publication(track, component, history, aligned=fault != 'unmatched',
                                           images=None if fault == 'missing' else (now, image))
    assert bool(ok) == (fault == 'none')
    assert track.tid == 9 and track.box == (307., 360.5, 331., 373.5)


@pytest.mark.parametrize('fault', ['none', 'no_seam', 'dark', 'red', 'green', 'core', 'strong', 'round',
                                   'margin', 'unpaired', 'small', 'amber'])
@pytest.mark.parametrize('mirrored', [False, True])
def test_two_printed_faces_need_a_neutral_seam_and_no_colour_source(fault, mirrored):
    hsv = np.full((100, 180, 3), (10, 30, 120), np.uint8)
    hsv[40:58, 85:88] = (8, 110, 181)
    hsv[40:58, 88:91] = (15, 110, 181)
    hsv[40:58, 92:98] = (18, 110, 185)
    lamp = TrafficLamp((85, 40, 91, 58), .26, 'red', 'unknown', True, 20.)
    if mirrored:
        lamp.box = (89, 40, 95, 58)
    if fault == 'strong':
        lamp.score = .7
    if fault == 'round':
        lamp.shape = 'round'
    if fault == 'small':
        lamp.size_px = 6.
    if fault == 'no_seam':
        hsv[40:58, 91] = (14, 110, 181)
    if fault == 'unpaired':
        hsv[40:58, 92:98] = (15, 10, 155)
    if fault == 'margin':
        hsv[45, 83] = (0, 155, 195)
    if fault == 'amber':
        hsv[44, 95] = (18, 218, 235)
    pixels = dict(dark=(10, 95, 60), red=(0, 155, 170), green=(70, 180, 140), core=(0, 0, 242))
    if fault in pixels:
        hsv[49, 87] = pixels[fault]
    image = cv2.cvtColor(hsv[:, ::-1] if mirrored else hsv, cv2.COLOR_HSV2BGR)
    assert bool(split_print(image, lamp, 2)) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'dark', 'lens', 'arm', 'gap', 'strong', 'red'])
def test_overhead_fixture_needs_a_rim_and_a_separate_arm(fault):
    image = np.full((480, 640, 3), 134, np.uint8)
    image[40:55, 255:285] = 14
    image[40, 255:285] = 128
    if fault != 'dark':
        image[40:42, 260:271] = 190
    image[46:52, 261:269] = 188
    if fault == 'lens':
        image[47, 263] = (12, 120, 209)
    if fault == 'gap':
        image[42:48, 263] = 190
    if fault != 'arm':
        for i in range(15):
            image[48+i//3, 285+i] = 22
    lamp = TrafficLamp((255, 40, 285, 55), .64 if fault == 'strong' else .42,
                       'red' if fault == 'red' else 'yellow', 'unknown', True, 6.)
    assert bool(pale_overhead_reflector(image, lamp)) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'repeated', 'shadow', 'tall', 'ambiguous', 'wiper', 'person',
                                   'drift', 'late', 'bad_road', 'weak', 'new_id', 'class', 'masked'])
def test_monochrome_observation_requires_current_full_extent_and_two_road_fits(fault):
    from ruralav.perception.surface_evidence import SurfaceEvidence
    from ruralav.types import Obstacle

    texture = np.random.default_rng(7).integers(91, 158, (480, 640), dtype=np.uint8)
    image = cv2.GaussianBlur(cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR), (3, 3), .7)
    image[358:370, 312:325] = 234
    image[362:366, 305:332] = 234
    image = cv2.GaussianBlur(image, (5, 5), .8)
    target = np.float64([[[305, 358]], [[332, 370]]])
    motion = VisualMotion(valid=True, observation_dt_s=.2, yaw_rate_deg_s=0.)
    evidence = SurfaceEvidence()
    road = np.ones((480, 640), np.float32)
    for i in range(7):
        advance = 0. if fault == 'repeated' else 1.8-.3*i
        warp = np.linalg.inv(ego_ground_homography(CAM, 1., advance, 0.))
        box = tuple(np.rint(cv2.perspectiveTransform(target, warp).ravel()).astype(int))
        frame = cv2.warpPerspective(image, warp, (640, 480))
        ob = Obstacle(12, 'object', .48, box, zone='mid')
        scene = [ob] if i >= 4 else []
        stamp = i*.2
        if i == 6:
            if fault == 'shadow':
                frame[356:359, 309:316] = 0
            if fault == 'tall':
                ob.box = (305, 350, 332, 370)
            if fault == 'ambiguous':
                scene.append(replace(ob))
            if fault == 'wiper':
                ob.wiper_overlap = .5
            if fault == 'person':
                scene.append(Obstacle(7, 'person', .9, (338, 316, 360, 370)))
            if fault == 'drift':
                frame[350:380] = np.roll(frame[350:380], 7, axis=1)
            if fault == 'late':
                stamp += .4
            if fault == 'bad_road':
                road[360, 305] = 0.
            if fault == 'weak':
                ob.score = .15
            if fault == 'new_id':
                ob.track_id += 1
            if fault == 'class':
                ob.original_cls = 'rock'
        evidence.update(frame, road, scene, CAM, stamp, motion, 1.5,
                        clear=i != 6 or fault != 'masked', low_height_m=.12)
        assert not ob.low_profile_confirmed
    if fault == 'none':
        assert ob.compact_multiview and ob.compact_ground_match
        assert .10 < ob.road_profile_m[1] <= .12 and ob.compact_box == box
    else:
        assert ob.road_profile_m is None


@pytest.mark.parametrize('label', [0, 1, 2])
def test_provisional_network_class_cannot_hide_an_observed_outline(label):
    from test_hazard_detector import _detector

    detector = _detector()
    for i, (x, y, width, height) in enumerate([(313, 314, 14, 7), (316, 326, 17, 9), (319, 340, 21, 12)]):
        image = np.full((480, 640, 3), 103, np.uint8)
        image[y:y+height, x:x+width] = 232
        image[y:y+height//2, x:x+width] = (30, 51, 216)
        detector.model.rows = [[x, y, x+width, y+height, .28, label]] if i == 2 else []
        found = detector.detect(image, .16*i)
    current, = found
    assert current.classification_source == 'contrast' and not current.low_profile_confirmed
    assert current.box == (319, 340, 340, 352)


@pytest.mark.parametrize('fault', ['clear', 'changed', 'shift', 'missing', 'duplicate', 'gap',
                                   'prior_id', 'no_id', 'unmatched', 'late', 'short', 'prior_class'])
def test_handoff_checks_edge_motion_and_registered_pavement(fault):
    image = _asphalt()
    image[358:366, 313:323] = 235
    image[361:364, 309:327] = 235
    image[358:361, 313:321] = (40, 88, 197)
    now = image.copy()
    if fault == 'changed':
        now[358:361, 313:321] = 235
    rect = (306, 355, 330, 369)
    component = _Track(None if fault == 'no_id' else 5, rect, 'object', .4, 5)
    component.hits.extend([fault != 'gap', True])
    component.previous = rect, .2
    current = (309., 359., 328., 368.5)
    track = _Track(9, current, 'object', .6 if fault == 'late' else .4, 5)
    track.hits.extend([True] if fault == 'short' else [True, True])
    track.previous = (309., 359., 327.5, 368.75 if fault == 'shift' else 369.), .2
    if fault == 'shift':
        track.box = (309., 359., 328., 368.)
    if fault == 'prior_id':
        track.paired_outline = (7, .2)
    history = {track: (track.previous[0], fault != 'prior_class')}
    if fault == 'duplicate':
        history[object()] = history[track]
    images = None if fault == 'missing' else (now, image)
    ok = HazardDetector._first_publication(track, component, history, aligned=fault != 'unmatched', images=images)
    assert bool(ok) == (fault == 'clear')
    assert track.tid == 9 and not track.shown


@pytest.mark.parametrize('fault', ['none', 'repeat', 'invalid', 'mask', 'stationary', 'reverse',
                                   'changed_source', 'gap', 'new_contact'])
def test_subpixel_passage_requires_one_continuous_measured_baseline(fault):
    from ruralav.perception.surface_evidence import PassageLimit

    limit = PassageLimit(2., .38)
    image = _asphalt()
    for i in range(4):
        dt = .4 if i == 2 and fault == 'gap' else .1
        motion = VisualMotion(valid=not (i == 2 and fault == 'invalid'), observation_dt_s=dt, yaw_rate_deg_s=0.)
        distance = {'stationary': 0., 'reverse': -.012}.get(fault, .012)*i
        moved = cv2.warpPerspective(image, ego_ground_homography(CAM, 1., distance, 0.), (640, 480))
        key = {'repeat': 1, 'changed_source': None}.get(fault, i) if i == 2 else i
        view = None if fault == 'mask' and i == 2 else _view(moved)
        limit.advance(CAM, motion, dt, .12, .12, key, view)
        if fault == 'new_contact' and i == 2:
            limit.retain(CAM, (310, 402, 328, 418), 2.9, .37)
        if i == 2:
            remaining = limit.remaining_m
            assert remaining >= 2.
    if fault == 'none':
        assert .025 < remaining-limit.remaining_m <= .036001
        assert limit.span_s == limit.span_m == 0.
    else:
        assert limit.remaining_m == remaining


@pytest.mark.parametrize('state, cap, expected', [('CRUISE', .39, 'SLOW'), ('WAIT', .39, 'WAIT'),
                                                  ('STOP', .39, 'STOP'), ('SLOW', .39, 'SLOW'),
                                                  ('CRUISE', None, 'WAIT'), ('CRUISE', 0., 'WAIT')])
def test_passage_is_a_shared_caution_until_the_rear_axle_clears(state, cap, expected):
    from ruralav.planning.camera_decision import camera_decision
    from ruralav.types import Advisory, RoadGuidanceOutput

    result = camera_decision(Advisory(state), RoadGuidanceOutput(enabled=False), None,
                             visible_braking_speed_mps=cap, passing_low=True)
    assert result.state == expected and 'passage' in result.decision.constraints
    assert result.decision.visible_braking_speed_mps == cap
