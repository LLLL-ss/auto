"""Frame, feedback and range evidence on one camera timeline."""
from dataclasses import replace
import json
import math

import cv2
import numpy as np
import pytest

from ruralav.perception.hazards import HazardDetector, _Track, _contrast_boxes
from ruralav.perception.lamp_surface import adjacent_ink_strips
from ruralav.perception.passing import HazardAssessor, confirmed_low_profile, registered_range
from ruralav.perception.surface_evidence import NearFieldGuard, SurfaceEvidence
from ruralav.planning.advisory import AdvisoryFSM, stop_approach
from ruralav.planning.braking import MAX_CAMERA_AGE_S
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, StopTarget, TrafficLamp, TrafficSignal, VisualMotion
from test_braking_outline_reference import _approach_views
from test_camera_stop_stability import PROFILES, profile
from test_recovery_link_signals import drive
from test_surface_observation_flow import CAM
from test_vehicle_crossing_approach import observe


LIMITS = dict(verified_path=True, moving=.8, reaction=1., decel=2.5, signal_near=25.)


def test_queue_and_bar_share_one_bumper_origin_and_keep_a_coast_veto():
    stop = StopTarget('lead_vehicle', 4.5, observation_age_s=.6, stop_bar_m=5.)
    line = VisualStop('stop_line', 9., approach=True, row_v=270., coast_range_m=9.,
                      segment_px=(260., 270., 382., 270.))
    selected = line.reconcile(stop, CAM)
    signal = TrafficSignal(state='yellow', raw_state='yellow', stop=selected)
    bound = stop_approach(signal, 1., **LIMITS)
    assert bound.coast_only and bound.remaining_m == pytest.approx(3.9)
    cap = bound.throttle_limit_mps
    assert (1.+MAX_CAMERA_AGE_S)*cap+cap**2/5. == pytest.approx(3.9-1.5)
    assert selected.stop_bar_m == 5. and stop.distance_m == 4.5
    assert stop_approach(replace(signal, stop=StopTarget('lead_vehicle', 8.)), 1., **LIMITS) is None
    assert stop_approach(signal, 2., **LIMITS) is None
    for bar in (math.nan, 2.65, 0.):
        signal.stop = replace(selected, stop_bar_m=bar)
        assert stop_approach(signal, 1., **LIMITS) is None


@pytest.mark.parametrize('kind', ['tracked', 'measured'])
def test_one_speed_sample_tapers_then_coasts_then_holds(kind, tmp_path):
    targets = [drive(PROFILES[-1], tmp_path, kind, speed=4.5, distance=d)[0]
               for d in (12., 4., 3.6, 3.)]
    assert [t.mode for t in targets] == ['slow', 'slow', 'coast', 'hold']
    assert not targets[0].throttle_floor and 180 < targets[1].throttle_floor < 254


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('fault', ['none', 'weaker', 'range_jump', 'wrong_track', 'outward', 'stopped'])
def test_crossing_vehicle_with_measured_relative_closure(side, fault):
    fsm = AdvisoryFSM(profile(None))
    rows = [(235, 272, 8.78, 2.29), (243, 281, 8.54, 1.94), (256, 293, 7.71, 1.38)]
    for i, (x, r, z, y) in enumerate(rows):
        if side < 0:
            x, r = 640-r, 640-x
        if i == 1 and fault == 'range_jump':
            z = 9.
        if i == 2 and fault == 'outward':
            y = 2.4
        box = (x, 240., r, 262.+i)
        ob = Obstacle(3 if i == 2 and fault == 'wrong_track' else 1, 'car', .85, box,
                      detector_box=box, distance_m=math.hypot(z, y), distance_forward_m=z,
                      distance_lateral_m=side*y, distance_source='ground_depth_fused',
                      distance_status='low' if i == 2 and fault == 'weaker' else 'estimated')
        advice = observe(fsm, [ob], 1.+i*.18, speed=0. if fault == 'stopped' else 1.6)
        assert advice.state == ('WAIT' if i == 2 and fault == 'none' else 'CRUISE')


@pytest.mark.parametrize('fault', ['none', 'blocked', 'bad_depth', 'neighbour', 'wiper', 'lost',
                                   'turn', 'gap', 'changed', 'wide', 'old', 'limited', 'new_id'])
def test_full_contact_measurement_needs_current_road_range_and_three_votes(fault):
    surface, guard = SurfaceEvidence(), NearFieldGuard()
    assessor = HazardAssessor({}, CAM.width, CAM.height)
    pavement = np.ones((480, 640), np.float32)
    for i, (frame, ob) in enumerate(_approach_views()):
        outline, = _contrast_boxes(frame, extend_near=True)
        ob = replace(ob, compact_box=None, compact_ground_match=False, compact_multiview=False,
                     in_corridor=True)
        if i < 6:
            ob = replace(ob, box=outline, score=0., classification_source='contrast')
        motion = VisualMotion(valid=True, yaw_rate_deg_s=0., observation_dt_s=.2)
        t = .2*i
        obs = [ob]
        if i == 7:
            if fault == 'blocked':
                pavement[387, 320] = 0.
            if fault == 'bad_depth':
                ob.distance_ground_depth_relative_error = .3
                ob.distance_status = 'low'
            if fault == 'neighbour':
                obs.append(replace(ob, track_id=44, cls='person', box=(340, 380, 362, 400)))
            if fault == 'wiper':
                ob.wiper_contact_occluded = True
            if fault == 'lost':
                obs.clear()
            if fault == 'turn':
                motion.yaw_rate_deg_s = 15.
            if fault == 'gap':
                t += .45
            if fault == 'changed':
                frame[383:399, 306:333] = 110
            if fault == 'wide':
                ob.box = (302., 378., 333., 401.)
            if fault == 'old':
                ob.observation_age_s = .1
            if fault == 'limited':
                ob.distance_limited = True
            if fault == 'new_id':
                ob.track_id += 1
        surface.update(frame, pavement, obs, CAM, t, motion, .6, clear=True, low_height_m=.12)
        ob.distance_status = 'low'
        preview = assessor.current_low_support(obs, CAM, t)
        assessor.update(obs, pavement, CAM, t)
        guard.update(obs, CAM, .875, .6, t, reaction=1., decel=2.5)
        json.dumps([ob.road_profile_m, ob.low_profile_confirmed], allow_nan=False)
        if i < 2:
            assert not preview and not confirmed_low_profile(ob)
    if fault == 'none':
        assert registered_range(ob) and 0.10 < ob.road_profile_m[1] <= .12
        assert id(ob) in preview and confirmed_low_profile(ob)
        assert not guard.braking and not guard.hidden
    else:
        assert not preview and not confirmed_low_profile(ob)


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('fault', ['none', 'single', 'stale', 'other', 'centre', 'hole', 'lens', 'confirmed',
                                   'shadow', 'seam', 'wrong_colour', 'white', 'saturated'])
def test_neighbouring_prints_require_two_current_views_and_no_lens(mirror, fault):
    hsv = np.full((240, 320, 3), (0, 0, 120), np.uint8)
    hsv[90:102, 70:74] = (18, 126, 107)
    hsv[90:92, 70:74] = (130, 56, 96)
    hsv[91:102, 74:78] = (20, 150, 187)
    hsv[91, 75:77] = (21, 148, 217)
    hsv[101, 75:77] = (18, 150, 213)
    if fault == 'centre':
        hsv[96, 75:77, 2] = 223
    if fault == 'hole':
        hsv[95, 76, 1] = 12
    if fault == 'lens':
        hsv[94:97, 75:77] = (23, 190, 250)
    if fault == 'white':
        hsv[94:97, 75:77] = (0, 0, 250)
    if fault == 'saturated':
        hsv[95:97, 75:77] = (18, 226, 162)
    if fault == 'wrong_colour':
        hsv[96, 75] = (0, 165, 185)
    if fault == 'shadow':
        hsv[90:92, 71:73] = (0, 0, 65)
    if mirror:
        hsv = np.ascontiguousarray(hsv[:, ::-1])

    def box(x, b):
        x = 316-x if mirror else x
        return (x, 90, x+4, b)

    lamp = TrafficLamp(box(74, 103), .25, 'yellow', relevant=True, size_px=11.)
    other = TrafficLamp(box(69 if fault == 'seam' else 70, 102), .22, relevant=True,
                        surface_verified=fault != 'other')
    lamps = [lamp] if fault == 'single' else [lamp, other]
    if fault == 'confirmed':
        lamps.append(replace(lamp, color='red'))
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert adjacent_ink_strips(image, lamp, lamps, current_pair=fault != 'stale') == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'reordered', 'two_misses', 'changed', 'duplicate', 'lost', 'wrong',
                                   'late', 'not_aligned', 'unregistered'])
def test_one_neural_miss_cannot_bridge_a_missing_contour(fault):
    image, ob = list(_approach_views())[-1]
    box, = _contrast_boxes(image, extend_near=True)
    x, y, r, b = box
    padded = (x-3, y-3, r+3, b+3)
    contour = _Track(44, padded, 'object', .6, 5)
    contour.previous = (padded, .2 if fault == 'reordered' else .4)
    contour.hits.extend((fault != 'lost', True))
    network = _Track(45, box, 'object', .61 if fault == 'late' else .59, 5)
    network.paired_outline = (49 if fault == 'wrong' else 44, .2)
    if fault == 'two_misses':
        network.hits.append(False)
    network.hits.extend((False, True))
    previous = image.copy()
    if fault == 'changed':
        previous[y:b, x:r] = 132
    if fault == 'unregistered':
        previous[:, :x-4] = 112
    history = {network: (box, True)}
    if fault == 'duplicate':
        history[object()] = (box, True)
    ok = HazardDetector._first_publication(network, contour, history, aligned=fault != 'not_aligned',
                                           images=(image, previous))
    assert bool(ok) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'gap', 'lost', 'changed', 'new_id', 'rolling', 'duplicate', 'reverse'])
def test_extra_stopped_exposure_preserves_raw_views_only(fault):
    surface = SurfaceEvidence()
    pavement = np.ones((480, 640), np.float32)

    def observe(img, item, t, speed, dt, valid=True):
        motion = VisualMotion(valid=valid, yaw_rate_deg_s=0., observation_dt_s=dt)
        surface.update(img, pavement, [item] if item else [], CAM, t, motion, speed, clear=True, low_height_m=.12)

    for i, (image, ob) in enumerate(_approach_views()):
        ob = replace(ob, compact_box=None)
        if i < 6:
            outline, = _contrast_boxes(image, extend_near=True)
            ob = replace(ob, box=outline, score=0., classification_source='contrast')
        observe(image, ob, i*.2, .6, .2)
    observe(image, ob, 1.6, 0., .2)
    assert registered_range(ob) and ob.road_profile_m
    extra = image.copy()
    if fault == 'changed':
        extra[384:392, 311:321] = 128
    early = replace(ob, track_id=53 if fault == 'new_id' else ob.track_id)
    t = {'reverse': 1.59, 'duplicate': 1.6}.get(fault, 1.64)
    observe(extra, None if fault == 'lost' else early, t, .1 if fault == 'rolling' else 0., t-1.6, False)
    if fault != 'lost':
        assert early.road_profile_m is None and not registered_range(early)
    dt = .405 if fault == 'gap' else .38
    observe(image, ob, t+dt, 0., dt, False)
    assert ob.road_profile_m is None and not registered_range(ob)
    observe(image, ob, t+dt+.2, 0., .2)
    assert bool(registered_range(ob) and ob.road_profile_m) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'old', 'uncertain', 'lateral', 'conflict', 'changed', 'gap', 'repeat',
                                   'masked', 'unmeasured', 'wrong_track', 'no_depth', 'occluded'])
def test_only_fresh_multiview_contact_has_an_independent_bumper_limit(fault):
    from ruralav.perception.passing import contact_key

    guard = NearFieldGuard()
    guard.update([], CAM, .875, 0., .1)
    _, ob = list(_approach_views())[-1]
    ob = replace(ob, box=(309, 405, 330, 419), compact_box=(309, 405, 330, 419),
                 clear_kind='low', low_profile_confirmed=True, road_profile_m=(.2, .11),
                 in_corridor=True, distance_lateral_m=.5, distance_scale=.55)
    ob.road_profile_key = contact_key(ob)
    if fault == 'changed':
        ob.box = (309., 404., 330., 419.)
    if fault == 'wrong_track':
        ob.track_id += 1
    if fault == 'uncertain':
        ob.distance_limited = True
    if fault == 'unmeasured':
        ob.road_profile_m = None
    if fault == 'conflict':
        ob.distance_conflict = True
    if fault == 'lateral':
        ob.distance_lateral_m = 1.
    if fault == 'old':
        ob.low_profile_confirmed = False
    if fault == 'occluded':
        ob.wiper_contact_occluded = True
    if fault == 'no_depth':
        ob.distance_depth_m = math.nan
    t = {'repeat': .1, 'gap': .46}.get(fault, .3)
    guard.update([ob], CAM, .875, .4, t, clear=fault != 'masked', reaction=1., decel=2.5)
    cap = guard.contact_limit_mps
    if fault == 'none':
        assert cap+cap**2/5. == pytest.approx(math.sqrt((1.5*.55)**2-.5**2))
    else:
        assert cap == 0.


@pytest.mark.parametrize('fault', ['none', 'left', 'right', 'larger', 'missing', 'replaced', 'truncated', 'shadow'])
def test_near_edge_identity_requires_two_flanks_and_entire_face(fault):
    from ruralav.perception.pavement_patch import edge_component

    previous, _ = list(_approach_views())[-1]
    box, = _contrast_boxes(previous, extend_near=True)
    x, y, r, b = box
    image, current = previous.copy(), box
    if fault == 'left':
        image[:, :x-5] = 120
    if fault == 'right':
        previous[:, r+5:] = 120
    if fault == 'larger':
        current = x-6, y-6, r+6, b
    if fault == 'missing':
        previous = None
    if fault == 'replaced':
        image[y:b, x:r] = (40, 220, 240)
    if fault == 'truncated':
        image, previous = image[:b+1], previous[:b+1]
    if fault == 'shadow':
        image[y-3:y, x:x+3] = 0
    assert bool(edge_component(image, previous, current, box)) == (fault == 'none')


def test_dense_braking_images_do_not_replace_independent_distant_contacts():
    from ruralav.perception.road_profile import _Contact, _spaced_contacts

    history = ()
    for i, depth in enumerate([4.6, 3.3, 3.05, 2.6, *np.linspace(2.4, 2., 30)]):
        now = _Contact(None, (), (), float(depth), float(i))
        history = _spaced_contacts(history, now)
        assert history[-1] is now and len(history) <= 12
        assert all(k.depth <= 2.*depth for k in history)
    assert [k.depth for k in history[:3]] == [3.3, 3.05, 2.6]
    assert all(a.odometer < b.odometer for a, b in zip(history, history[1:]))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('fault', ['none', 'inside', 'lost', 'second', 'wiper', 'blocked', 'new_id', 'changed',
                                   'other', 'late', 'repeat', 'changed_after', 'truncated', 'duplicate'])
def test_passing_flank_interrupts_votes_without_hiding_a_current_contact(side, fault):
    surface = SurfaceEvidence()
    assessor = HazardAssessor({}, CAM.width, CAM.height)
    pavement = np.ones((480, 640), np.float32)
    motion = VisualMotion(valid=True, yaw_rate_deg_s=0., observation_dt_s=.2)

    def step(frame, scene, t, speed):
        surface.update(frame, pavement, scene, CAM, t, motion, speed, clear=True, low_height_m=.12)
        for item in scene:
            if item.cls == 'object':
                item.distance_status = 'low'
        assessor.update(scene, pavement, CAM, t)

    for i, (image, ob) in enumerate(_approach_views()):
        outline, = _contrast_boxes(image, extend_near=True)
        ob = replace(ob, box=outline, score=0., classification_source='contrast', compact_box=None)
        step(image, [ob], i*.2, .6)
    step(image, [ob], 1.6, 0.)
    assert ob.road_profile_m and confirmed_low_profile(ob)
    x, y, r, b = outline
    edge = (r if side > 0 else x)+side*(15 if fault == 'inside' else 3*(r-x)-2)
    left, right = sorted((edge, edge+side*70))
    passing = Obstacle(100, 'person' if fault == 'other' else 'car', .95, (left, y-60, right, y+1))
    frame = image.copy()
    if fault == 'blocked':
        pavement[y, r+8] = 0.
    if fault == 'changed':
        frame[y:b, x:r] = 80
    target = replace(ob, track_id=94 if fault == 'new_id' else ob.track_id,
                     wiper_contact_occluded=fault == 'wiper')
    scene = [passing] if fault == 'lost' else [target, passing]
    if fault == 'duplicate':
        scene.append(replace(target))
    step(frame, scene, 1.8, 0.)
    if fault != 'lost':
        assert target.road_profile_m is None and not confirmed_low_profile(target)
    pavement.fill(1.)
    if fault == 'changed_after':
        image[y:b, x:r] = 100
    if fault == 'truncated':
        ob.box = (x, y, r, CAM.height-1)
    t = {'late': 2.3, 'repeat': 1.8}.get(fault, 2.)
    step(image, [ob, passing] if fault == 'second' else [ob], t, 0.)
    assert not confirmed_low_profile(ob)
    for j in (1, 2, 3):
        step(image, [ob], t+.2*j, 0.)
        assert bool(ob.road_profile_m) == (fault == 'none')
        assert confirmed_low_profile(ob) == (fault == 'none' and j >= 2)


@pytest.mark.parametrize('fault', ['none', 'shift', 'scale', 'singular', 'invalid', 'now', 'old', 'middle'])
def test_closed_camera_cycle_encloses_three_full_detections(fault):
    from ruralav.perception.road_profile import _Contact, _triangle_extent

    def sample(name):
        outline = (308, 353, 332, 361)
        extent = (308, 344, 332, 361) if name == fault else outline
        return _Contact(None, outline, extent, 3., 0.)

    direct, first, second = (np.eye(3) for _ in range(3))
    if fault == 'shift':
        first[0, 2] = .76
    if fault == 'scale':
        second[1, 1] = 1.12
        second[1, 2] = -.12*361
    if fault == 'singular':
        first[0] = direct[0] = 0.
    if fault == 'invalid':
        direct[1, 2] = math.nan
    result = _triangle_extent(CAM, sample('now'), sample('middle'), sample('old'), direct, first, second)
    if fault in ('shift', 'scale', 'singular', 'invalid'):
        assert result is None
    else:
        assert (result[1] <= .12) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'missing', 'no_direct', 'single', 'no_parallax', 'invalid_step',
                                   'cycle_error', 'tall', 'beyond', 'tiny'])
def test_wide_registration_needs_the_direct_anchor_and_both_measured_steps(monkeypatch, fault):
    import ruralav.perception.road_profile as rp

    def view(bottom, height, depth, odo):
        box = (310, bottom-height, 330, bottom)
        return rp._Contact(None, box, box, depth, odo)

    old = view(345, 5 if fault == 'tiny' else 7, 4.1 if fault == 'beyond' else 3.5, 0.)
    middle = view(375, 11, 2.7, .1 if fault == 'no_parallax' else .8)
    near = view(410, 17, 2., 1.5)
    if fault == 'tall':
        middle = replace(middle, extent=(310, 338, 330, 375))

    def register(cam, to, origin, pad):
        if fault == 'no_direct' and to is near and origin is old:
            return None
        if fault == 'single' and origin is middle:
            return None
        if fault == 'invalid_step' and to is middle:
            return None
        scale = (to.outline[3]-to.outline[1])/(origin.outline[3]-origin.outline[1])
        return np.float64([[1., 0., float(fault == 'cycle_error' and to is middle)],
                           [0., scale, to.outline[3]-scale*origin.outline[3]], [0., 0., 1.]])

    monkeypatch.setattr(rp, '_contact_flow', register)
    history = [old] if fault == 'missing' else [old, middle]
    result = rp._contact_size(CAM, near, [middle], history, 4)
    if fault in ('none', 'tall'):
        assert (result[1] <= .12) == (fault == 'none')
    else:
        assert result is None


@pytest.mark.parametrize('fault', ['none', 'cycle', 'missing_step', 'narrow', 'short', 'tall', 'same_width',
                                   'luminance', 'stationary', 'thin_baseline', 'tall_detector'])
def test_intermediate_contact_needs_three_measured_views_and_full_extent(monkeypatch, fault):
    import ruralav.perception.road_profile as rp

    def view(bottom, height, width, depth, odo):
        box = (310, bottom-height, 310+width, bottom)
        return rp._Contact(None, box, box, depth, odo)

    old = view(340, 5, 13, 3.9, 0.)
    mid = view(353, 5 if fault == 'short' else 6, 13 if fault == 'narrow' else 16, 3.35, .55)
    near = view(370, 7, 16, 2.85, 1.05)
    if fault != 'same_width':
        near = replace(near, extent=(310, 363, 328, 370))
    if fault == 'luminance':
        mid = replace(mid, luminance=True)
    if fault == 'stationary':
        mid = replace(mid, odometer=0.)
    if fault == 'thin_baseline':
        mid = replace(mid, depth=old.depth-.02)
    if fault == 'tall':
        mid = replace(mid, extent=(310, 320, 326, 353))
    if fault == 'tall_detector':
        near = replace(near, extent=(310, 341, 328, 370))

    def register(cam, to, origin, pad):
        if fault == 'missing_step' and origin is mid:
            return None
        y = to.outline[3]-origin.outline[3]
        return np.float64([[1., 0., float(fault == 'cycle' and to is mid)], [0., 1., y], [0., 0., 1.]])

    monkeypatch.setattr(rp, '_contact_flow', register)
    direct = register(CAM, near, old, 4)
    result = rp._intermediate_contact(CAM, near, old, direct, [old, mid], 4)
    if fault in ('none', 'tall', 'tall_detector'):
        assert bool(result[1] <= .12) == (fault == 'none')
    else:
        assert result is None
