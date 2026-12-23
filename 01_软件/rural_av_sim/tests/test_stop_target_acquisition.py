"""Start measuring the bar while the signal colour is still being confirmed."""
from dataclasses import replace

import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach
from ruralav.types import Obstacle, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import dim_pair
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import GREEN, RED, YELLOW, camera, housing, light, ok_road, road_image


@pytest.mark.parametrize('path', PROFILES)
def test_first_confirmed_red_uses_the_current_bar_without_a_spurious_brake(path):
    cfg, cam = profile(path), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    fsm = AdvisoryFSM(cfg)
    lamp, box = housing(RED)
    states = []
    # At 2.5 m/s the front bumper is still about 12.9 m from the line
    # when the fourth image confirms red. A single WAIT latches the brake.
    for t in (0., .175, .350, .525, .700):
        image = road_image(cam, stop_line_m=15.-2.5*t)
        image[:300] = lamp[:300]
        signal = lights.update(image, [light(box)], t, 0., cam.fx)
        lights.locate_stop(signal, image, cam, [], t, offset_m=.8)
        advice = fsm.update(ok_road(), [], t, True, signal, 2.5, corridor_verified=True)
        states.append(advice.state)
        if t < .525:
            assert signal.state == 'none' and signal.stop is None and not signal.stop_measured
        else:
            assert signal.state == 'red' and signal.stop_measured
            assert signal.stop.kind == 'stop_line'
            assert signal.stop.distance_m == pytest.approx(14.2-2.5*t, abs=.2)
    assert states == ['CRUISE']*3 + ['SLOW']*2


@pytest.mark.parametrize('case', ['missing', 'changed', 'stale', 'turning', 'unknown', 'uncalibrated',
                                  'after_gap', 'replayed', 'queue', 'previous_queue', 'crosswalk', 'near'])
def test_earlier_red_candidate_never_replaces_fresh_evidence_or_a_queue(case):
    cfg, cam = profile(None), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    prior = TrafficSignal(raw_state='none' if case == 'unknown' else 'red', turning=case == 'turning',
                          observation_age_s=.15 if case == 'stale' else 0.)
    lead = Obstacle(4, 'car', .9, (550., 390., 735., 555.), in_corridor=True,
                    distance_m=7., distance_forward_m=7., distance_lateral_m=.1)
    depth = 5.4 if case == 'near' else 12.
    image = road_image(cam, stop_line_m=depth)
    lights.locate_stop(prior, image, replace(cam, calibrated=case != 'uncalibrated'),
                       [lead] if case == 'previous_queue' else [], .1, offset_m=.8)
    assert prior.stop is None and not prior.stop_measured
    current = TrafficSignal(state='red', raw_state='red')
    if case == 'missing':
        image = road_image(cam)
    elif case == 'changed':
        image = road_image(cam, stop_line_m=14.2)
    elif case == 'crosswalk':
        image = road_image(cam, crossing_m=depth)
    t = {'after_gap': .55, 'replayed': .1}.get(case, .3)
    lights.locate_stop(current, image, cam, [lead] if case == 'queue' else [], t, offset_m=.8)
    advice = AdvisoryFSM(cfg).update(ok_road(), [], t, True, current, 2.5, corridor_verified=True)
    assert advice.state == 'WAIT'
    if case in ('queue', 'previous_queue'):
        assert current.stop.kind == 'lead_vehicle' and not current.stop_measured


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('colour,expected', [(RED, 'red'), (YELLOW, 'yellow')])
def test_stop_colour_is_confirmed_on_a_slow_camera_without_shortening_the_vote(path, colour, expected):
    cfg, cam = profile(path), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    image, box = housing(colour)
    # Four consecutive exposures cannot fit in the ordinary 750 ms window.
    states = [lights.update(image, [light(box)], t).state for t in (0., .305, .68, 1.02)]
    assert states == ['none', 'none', 'none', expected]
    missed = lights.update(image, [], 1.37)
    assert missed.state == expected and missed.observation_age_s == pytest.approx(.35)


@pytest.mark.parametrize('case', ['gap', 'turn', 'missing', 'different_head', 'stale', 'wiper',
                                  'other_colour', 'turn_arrow', 'green'])
def test_slow_stop_vote_rejects_a_break_and_does_not_grant_green(case):
    cam = camera()
    lights = TrafficLightRecognizer(profile(None), cam.width, cam.height)
    for i, t in enumerate((0., .32, .64, 1.06 if case == 'gap' else .96)):
        colour = GREEN if case == 'green' or (case == 'other_colour' and i == 2) else RED
        image, box = housing(colour, 'arrow' if case == 'turn_arrow' else 'round',
                             at=(680 if case == 'different_head' and i == 2 else 600, 150))
        candidate = light(box)
        if case == 'stale' and i == 2:
            candidate.observation_age_s = .25
        if case == 'wiper' and i == 2:
            candidate.wiper_overlap = .3
        seen = [] if case == 'missing' and i == 2 else [candidate]
        signal = lights.update(image, seen, t, 20. if case == 'turn' and i == 2 else 0.)
        assert signal.state == 'none'


@pytest.mark.parametrize('case', ['steady', 'expired', 'miss_between', 'different_line', 'stale', 'crossing'])
def test_same_bar_requires_adjacent_fresh_measurements_even_with_slow_exposures(case):
    cfg, cam = profile(None), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    first = TrafficSignal(state='red', raw_state='red', observation_age_s=.1 if case == 'stale' else 0.)
    lights.locate_stop(first, road_image(cam, stop_line_m=12.), cam, [], 0., offset_m=.8)
    if case == 'miss_between':
        lights.locate_stop(TrafficSignal(state='red', raw_state='red'), road_image(cam), cam, [], .12, offset_m=.8)
    current = TrafficSignal(state='red', raw_state='red')
    image = road_image(cam, stop_line_m=14.2 if case == 'different_line' else 11.2)
    if case == 'crossing':
        image = road_image(cam, crossing_m=11.2)
    t = {'steady': .355, 'expired': .405}.get(case, .24)
    lights.locate_stop(current, image, cam, [], t, offset_m=.8)
    advice = AdvisoryFSM(cfg).update(ok_road(), [], t, True, current, 2.5, corridor_verified=True)
    if case == 'steady':
        assert current.stop_measured and current.stop.distance_m == pytest.approx(10.4, abs=.15)
        assert advice.state == 'SLOW'
    else:
        assert not current.stop_measured and advice.state == 'WAIT'


@pytest.mark.parametrize('interval', [.18, .34])
def test_fresh_pair_and_two_transverse_markings_can_be_observed_during_the_red_vote(interval):
    cfg = profile(None)
    lights, tracker = TrafficLightRecognizer(cfg, CAM.width, CAM.height), VisualApproach()
    fsm = AdvisoryFSM(cfg)
    decisions = []
    for i in range(6):
        t = i*interval
        image, lane, _ = _approach_fixture(7.6-1.4*t)
        image[:220] = dim_pair('red')[:220]
        signal = lights.update(image, [light((286., 207., 290., 217.), .84)], t, 0., CAM.fx)
        phase = tracker.update(image, CAM, lane, signal, t, 1.4, True, False)
        lights.locate_stop(signal, image, CAM, [], t, offset_m=.84)
        if i < 3:
            assert signal.state == 'none' and phase is None and tracker.current is None
        else:
            assert signal.state == 'red' and tracker.current is not None
            signal.stop = tracker.current.reconcile(signal.stop, CAM, measured=signal.stop_measured)
            assert signal.stop.distance_m == pytest.approx(7.6-1.4*t, abs=.15)
        decisions.append(fsm.update(ok_road(), [], t, True, signal, 1.4, corridor_verified=True).state)
    assert decisions == ['CRUISE']*3 + ['SLOW']*3


@pytest.mark.parametrize('case', ['same', 'single', 'missed', 'shifted', 'turn_arrow', 'green', 'stale',
                                  'stopped', 'changed_bar', 'no_lane', 'excessive_gap', 'reset', 'current_arrow'])
def test_only_a_continuous_red_pair_may_use_an_earlier_bar_measurement(case):
    tracker = VisualApproach()
    image, lane, red = _approach_fixture(5.4)
    red.lamps = [replace(lamp, shape='round') for lamp in red.lamps]
    pending = replace(red, state='none', observation_age_s=.15 if case == 'stale' else 0.)
    if case == 'single':
        pending.lamps = pending.lamps[:1]
    elif case == 'shifted':
        pending.lamps = [replace(lamp, box=(x, 185, x+6, 201)) for lamp, x in zip(red.lamps, (285, 325))]
    elif case == 'turn_arrow':
        pending.lamps = [replace(lamp, shape='arrow_left') for lamp in red.lamps]
    elif case == 'green':
        pending.raw_state = 'green'
    tracker.update(image, CAM, replace(lane, valid=case != 'no_lane'), pending, .1,
                   0. if case == 'stopped' else 1.4, True, False)
    assert tracker.current is None
    if case == 'missed':
        tracker.update(image, CAM, lane, TrafficSignal(), .15, 1.4, True, False)
    elif case == 'reset':
        tracker.reset()
    elif case == 'current_arrow':
        red.lamps = [replace(lamp, shape='arrow_left') for lamp in red.lamps]
    current_image = _approach_fixture(7. if case == 'changed_bar' else 5.1)[0]
    t = .55 if case == 'excessive_gap' else .3
    phase = tracker.update(current_image, CAM, lane, red, t, 1.4, True, False)
    assert phase is None  # a pre-confirmation sample cannot supply a steering path
    assert bool(tracker.current and tracker.current.approach) == (case == 'same')


@pytest.mark.parametrize('case', ['side_head', 'turn_arrow', 'shifted', 'stale', 'occluded', 'predicted'])
def test_an_ambiguous_red_head_cannot_promote_a_bar_to_a_measured_approach(case):
    cfg, cam = profile(None), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    for i in range(4):
        t = .15*i
        image = road_image(cam, stop_line_m=14.-.35*i)
        x = 880 if case == 'side_head' or (i == 2 and case == 'shifted') else 600
        lamp, box = housing(RED, 'arrow' if case == 'turn_arrow' else 'round', at=(x, 150))
        image[:300] = lamp[:300]
        candidate = light(box)
        if case == 'stale':
            candidate.observation_age_s = .1
        elif case == 'occluded':
            candidate.wiper_contact_occluded = True
        elif case == 'predicted':
            candidate.detection_source = 'optical_flow'
        signal = lights.update(image, [candidate], t, 0., cam.fx)
        lights.locate_stop(signal, image, cam, [], t, offset_m=.8)
    assert signal.state == 'red' and not signal.stop_measured
    assert AdvisoryFSM(cfg).update(ok_road(), [], t, True, signal, 2.5, corridor_verified=True).state == 'WAIT'


def test_turn_arrows_alone_are_neither_a_straight_approach_nor_a_green_release():
    tracker = VisualApproach()
    for i, color in enumerate(('red', 'red', 'green', 'green')):
        image, lane, signal = _approach_fixture(5., color)
        signal.lamps = [replace(lamp, shape='arrow_left') for lamp in signal.lamps]
        phase = tracker.update(image, CAM, lane, signal, i*.15, 1.4, True, False)
        assert not (tracker.current and tracker.current.approach)
        assert phase != 'release'


@pytest.mark.parametrize('interval', [.2, .34])
def test_two_resolved_housings_confirm_the_same_bar_at_either_frame_rate(interval):
    cfg, cam = profile(None), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    for i in range(4):
        t = i*interval
        image = road_image(cam, stop_line_m=15.-2.*t)
        boxes = []
        for x in (523, 657):
            lamp, box = housing(RED, at=(x, 150))
            image[130:194, x-8:x+104] = lamp[130:194, x-8:x+104]
            boxes.append(light(box))
        signal = lights.update(image, boxes, t, 0., cam.fx)
        lights.locate_stop(signal, image, cam, [], t, offset_m=.8)
        if i < 3:
            assert signal.state == 'none' and signal.stop is None
    assert signal.state == 'red' and signal.stop_measured
    assert AdvisoryFSM(cfg).update(ok_road(), [], t, True, signal, 2., corridor_verified=True).state == 'SLOW'
