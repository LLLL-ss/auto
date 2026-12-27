"""Camera-only red-light approaches, including a missing exposure and zebra fallback."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, _nested_housing
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach, VisualStop
from ruralav.types import TrafficLamp, TrafficSignal, StopTarget
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import camera, ok_road, road_image, light, housing, RED


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['single', 'repeated', 'similar', 'current', 'measured'])
def test_one_shared_head_cannot_transfer_a_provisional_diameter_to_a_new_pair(mirror, case):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(5):
        # Initially a side lamp and one forward lamp are visible. A new
        # pair has to earn its own consecutive votes before using its size.
        old = i == 0 or (case == 'repeated' and i == 1) or (case == 'current' and i == 4)
        pair = (336, 365 if case == 'similar' else 382) if old else (313, 336)
        image = np.full((480, 640, 3), 55, np.uint8)
        lamps = []
        for column in pair:
            x = 640-column if mirror else column
            image[207:219, x-2:x+2] = (5, 204, 240)
            image[208:210, x-1:x+1] = (83, 177, 251)
            image[211:213, x-1:x+1] = image[214:216, x-1:x+1] = 35
            lamps.append(light((x-2, 207, x+2, 219), .7))
        if case == 'measured' and i == 0:
            # A real, independently resolved disc has no inferred spacing.
            image.fill(40)
            x = 304 if mirror else 336
            image[210:220, x-5:x+5] = (0, 0, 255)
            lamps = [light((x-6, 207, x+6, 236), .85)]
        signal = reader.update(image, lamps, .15*i, fx=268.)
        if i == 0:
            initial = signal.light_distance_m
            assert math.isfinite(initial)
            assert bool(signal.lamps[0].size_pair_px) == (case != 'measured')
        if i <= 2:
            assert signal.light_distance_m == pytest.approx(initial)
    assert signal.state == signal.raw_state == 'red'
    assert signal.light_distance_m == pytest.approx(initial * (2 if case == 'single' else 1))


@pytest.mark.parametrize('defect', ['none', 'unrelated', 'wide', 'strong', 'resolved', 'green', 'unlit'])
def test_only_a_weak_nested_housing_is_excluded_from_lens_diameter(defect):
    outer = TrafficLamp((40., 20., 45., 36.), .24, 'yellow', 'unknown', True, 15.)
    inner = TrafficLamp((40.2, 25., 44., 34.), .5, 'red', 'round', True, 1.9)
    if defect == 'unrelated':
        inner.box = (46., 25., 50., 34.)
    if defect == 'wide':
        outer.box = (40., 20., 52., 36.)
    if defect == 'strong':
        outer.score = .8
    if defect == 'resolved':
        outer.shape = 'round'
    if defect == 'green':
        inner.color = 'green'
    if defect == 'unlit':
        inner.size_px = 0.
    assert _nested_housing(outer, [inner, outer]) == (defect == 'none')


@pytest.mark.parametrize('case', ['rim', 'central', 'compact', 'strong', 'green', 'single'])
def test_side_housing_height_is_not_a_lens_diameter_for_a_confirmed_red_pair(case):
    from ruralav.perception.traffic_light import _spans_side_housing

    heads = [(314., 209.), (342., 209.)]
    lamp = TrafficLamp((430., 201., 437., 218.), .41, 'yellow', 'arrow', True, 21.)
    if case == 'central':
        lamp.box = (336., 201., 343., 218.)
    if case == 'compact':
        lamp.size_px = 6.
    if case == 'strong':
        lamp.score = .8
    if case == 'green':
        lamp.color = 'green'
    if case == 'single':
        heads.pop()
    assert _spans_side_housing(lamp, heads) == (case == 'rim')


@pytest.mark.parametrize('path', PROFILES)
def test_stop_at_near_edge_when_only_zebra_is_visible(path):
    cfg, cam = profile(path), replace(camera(), pitch=.15)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    states = []
    lamp, box = housing(RED)
    for i in range(30):
        gap = 11.-.3*i
        image = road_image(cam, crossing_m=gap+.8)
        image[:300] = lamp[:300]
        t = i*.2
        signal = reader.update(image, [light(box)], t, 0., cam.fx)
        reader.locate_stop(signal, image, cam, [], t, offset_m=.8, road_mask=np.ones(image.shape[:2], np.uint8))
        advice = fsm.update(ok_road(), [], t, True, signal, 1.5, corridor_verified=True)
        if signal.state == 'red':
            assert signal.stop.kind == 'crosswalk' and signal.stop_measured
            assert signal.stop.distance_m == pytest.approx(gap, abs=.2)
            states.append((advice.state, gap))
    assert states[0][0] == 'SLOW'
    first = next(i for i, (s, _) in enumerate(states) if s == 'WAIT')
    assert 3. <= states[first][1] <= 3.6
    assert all(s == 'WAIT' for s, _ in states[first:])


@pytest.mark.parametrize('path', PROFILES)
def test_unlocated_red_keeps_the_conservative_lamp_fallback(path):
    fsm = AdvisoryFSM(profile(path))
    tracker = VisualApproach()
    image, lane, signal = _approach_fixture()
    image.fill(117)
    for lamp in signal.lamps:
        lamp.shape = 'round'
    signal.state = signal.raw_state = 'red'
    signal.light_distance_m = 40.
    tracker.update(image, CAM, lane, signal, 0., 2.5, True, False)
    signal.stop = tracker.current
    assert isinstance(signal.stop, VisualStop) and signal.stop.approach
    farther = fsm.update(ok_road(), [], 0., True, signal, 2.5, corridor_verified=True)
    assert farther.state == 'SLOW'

    # The lamp may be across the intersection, beyond the crossing.
    signal.light_distance_m = 18.
    tracker.update(image, CAM, lane, signal, .2, 2.5, True, False)
    signal.stop = tracker.current
    closer = fsm.update(ok_road(), [], .2, True, signal, 2.5, corridor_verified=True)
    assert closer.state == 'WAIT'


@pytest.mark.parametrize('path', PROFILES)
def test_unlocated_red_cannot_approach_without_a_current_visual_pair(path):
    fsm, tracker = AdvisoryFSM(profile(path)), VisualApproach()
    image, lane, signal = _approach_fixture()
    image.fill(117)
    signal.state = signal.raw_state = 'red'
    signal.light_distance_m = 18.
    signal.lamps = []
    tracker.update(image, CAM, lane, signal, 0., 2.5, True, False)
    signal.stop = tracker.current
    advice = fsm.update(ok_road(), [], 0., True, signal, 2.5, corridor_verified=True)
    assert advice.state == 'WAIT'


@pytest.mark.parametrize('defect', ['miss', 'replayed', 'lost_road', 'prior_bar', 'stopped', 'unverified'])
def test_zebra_cannot_reset_a_nearer_stop_or_replace_a_current_measurement(defect):
    cam, cfg = camera(), profile(None)
    reader = TrafficLightRecognizer(cfg, cam.width, cam.height)
    for i in range(4):
        signal = TrafficSignal(state='red', raw_state='red')
        image = road_image(cam, **({'stop_line_m': 5.} if defect=='prior_bar' and i<2 else {'crossing_m': 10.}))
        mask = np.ones(image.shape[:2], np.uint8)
        if i == 3 and defect == 'miss':
            image.fill(90)
        if i == 3 and defect == 'lost_road':
            mask.fill(0)
        t = .4 if i == 3 and defect == 'replayed' else i*.2
        reader.locate_stop(signal, image, cam, [], t, offset_m=.8, road_mask=mask)
    advice = AdvisoryFSM(cfg).update(ok_road(), [], t, True, signal, 0. if defect=='stopped' else 1.5,
                                     corridor_verified=defect!='unverified')
    assert advice.state == 'WAIT'


@pytest.mark.parametrize('defect', ['clear', 'stopped', 'late', 'close', 'unverified', 'paint', 'one_side',
                                    'conflict', 'queue', 'stale', 'twice', 'repeat'])
def test_only_one_unobstructed_exposure_can_coast_on_a_distant_red(defect):
    tracker, fsm = VisualApproach(), AdvisoryFSM(profile(None))
    image, lane, red = _approach_fixture()
    image.fill(117)
    for lamp in red.lamps:
        lamp.shape = 'round'
    red.light_distance_m = 25.4 if defect == 'close' else 42.
    tracker.update(image, CAM, lane, red, 1., 2.7, True, False)
    red.stop = tracker.current
    assert fsm.update(ok_road(), [], 1., True, red, 2.7, corridor_verified=True).state == 'SLOW'
    if defect == 'paint':
        image[310:316] = 245
    if defect == 'one_side':
        lane = replace(lane, right_rows=0)
    speed = 0. if defect == 'stopped' else 2.7
    missed = TrafficSignal(state='red', raw_state='yellow' if defect == 'conflict' else 'none',
                           observation_age_s=.5 if defect == 'stale' else .2)
    for t in ([1.2, 1.3] if defect == 'twice' else [{'late':1.5, 'repeat':1.}.get(defect, 1.2)]):
        tracker.update(image, CAM, lane, missed, t, speed, True, False)
        missed.stop = StopTarget('lead_vehicle', 5.) if defect == 'queue' else StopTarget()
        if tracker.current:
            missed.stop = tracker.current.reconcile(missed.stop, CAM)
    state = fsm.update(ok_road(), [], t, True, missed, speed, corridor_verified=defect!='unverified').state
    assert state == ('SLOW' if defect == 'clear' else 'WAIT')
    if defect == 'clear':
        assert isinstance(missed.stop, VisualStop) and math.isfinite(missed.stop.coast_range_m)
        assert fsm.update(ok_road(), [], 1.4, True, missed, 0., corridor_verified=True).state == 'WAIT'
        assert fsm.update(ok_road(), [], 1.6, True, red, 2., corridor_verified=True).state == 'WAIT'


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('case', ['clear', 'second', 'near', 'moved', 'conflict', 'unknown_range',
                                  'strong', 'queue', 'late', 'stale', 'paint', 'no_path', 'stopped'])
def test_side_red_candidate_can_only_coast_once_with_the_same_two_red_discs(side, case):
    tracker = VisualApproach()
    image, lane, red = _approach_fixture()
    image.fill(110)
    red.light_distance_m = 43.
    for lamp in red.lamps:
        lamp.shape = 'round'
    tracker.update(image, CAM, lane, red, 1., 2.4, True, False)
    assert tracker.current.approach
    x = 251 if side == 'left' else 386
    if case == 'near':
        x = 327
    if case == 'moved':
        red.lamps[1].box = (346., 185., 352., 201.)
    red.lamps.append(TrafficLamp((x, 189, x+4, 199), .7 if case == 'strong' else .42,
                                 'green' if case == 'conflict' else 'red', 'unknown', True, 4.))
    red.light_distance_m = math.nan if case == 'unknown_range' else 38.
    if case == 'paint':
        image[309:315] = 245
    if case == 'stale':
        red.observation_age_s = .2
    speed = 0. if case == 'stopped' else 2.4
    if case == 'second':
        tracker.update(image, CAM, lane, red, 1.1, speed, True, False)
    t = 1.5 if case == 'late' else 1.2
    tracker.update(image, CAM, lane, red, t, speed, True, False)
    red.stop = StopTarget('lead_vehicle', 1.) if case == 'queue' else StopTarget()
    if tracker.current:
        red.stop = tracker.current.reconcile(red.stop, CAM)
    advice = AdvisoryFSM(profile(None)).update(ok_road(), [], t, True, red, speed,
                                                corridor_verified=case != 'no_path')
    assert advice.state == ('SLOW' if case == 'clear' else 'WAIT')
    if case == 'clear':
        assert red.stop.coast_range_m == 38.
        assert red.state == red.raw_state == 'red' and len(red.lamps) == 3


@pytest.mark.parametrize('color, conflict', [('red', 'green'), ('yellow', 'green'), ('green', 'red'),
                                            ('green', 'yellow')])
def test_conflicting_straight_signal_cannot_supply_an_approach_or_release(color, conflict):
    from ruralav.planning.visual_stop import front_pair
    _, _, signal = _approach_fixture(color=color)
    signal.lamps.append(TrafficLamp((352, 184, 358, 202), .85, conflict, 'round', True, 5.))
    assert not front_pair(signal, CAM, color)


@pytest.mark.parametrize('case', ['same', 'shifted', 'stale', 'green', 'two_misses', 'repeat', 'turn'])
def test_current_red_pair_after_a_single_miss_must_match_the_confirmed_heads(case):
    from test_clipped_queue import dim_pair
    from test_lamp_departure import _box
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image = dim_pair('red')
    boxes = [_box(286, 207, 4, 10, .84)]
    for i in range(4):
        initial = reader.update(image, boxes, i*.23, fx=268.)
    assert initial.state == 'red' and initial.observation_age_s == 0.
    blank = np.full_like(image, 110)
    assert reader.update(blank, [], .92, fx=268., yaw_rate_deg_s=14. if case == 'turn' else 0.).observation_age_s > 0.
    t = 1.15
    if case == 'shifted':
        image, boxes = np.roll(image, 12, axis=1), [_box(298, 207, 4, 10, .84)]
    elif case == 'stale':
        t = 1.39
    elif case == 'green':
        image = dim_pair('green')
    elif case == 'two_misses':
        reader.update(blank, [], 1.02, fx=268.)
    elif case == 'repeat':
        t = .92
    result = reader.update(image, boxes, t, fx=268.)
    assert result.state != 'green'
    assert (result.state == result.raw_state == 'red' and result.observation_age_s == 0.) == (case == 'same')
    if case == 'same':
        for i in range(1, 4):
            again = reader.update(image, boxes, t+.23*i, fx=268.)
            assert again.state == 'red' and again.observation_age_s == 0.


def painted_intersection(gap, *, bar=True, tinted=False):
    """Low resolution crossing with one bar, without any extra parallel line."""
    image = np.full((CAM.height, CAM.width, 3), 116, np.uint8)
    v = np.arange(CAM.height)
    depth, _ = CAM.image_to_ground(np.full(len(v), CAM.cx), v)
    for y in np.flatnonzero((depth >= gap+2.84) & (depth <= gap+6.84)):
        lateral = (np.arange(CAM.width)-CAM.cx)*depth[y]/CAM.fx
        image[y, np.abs(lateral-np.rint(lateral)) < .25] = (70, 210, 235) if tinted else 190
    if bar:
        row = round(CAM.cy+CAM.fy*CAM.height_m/(gap+.84))
        image[row-1:row+1] = 195
    return image


@pytest.mark.parametrize('case', ['clear', 'side', 'central', 'strong', 'unseen', 'one_row', 'gap',
                                  'late', 'tinted', 'stopped', 'one_head', 'short_lane', 'shift',
                                  'no_zebra', 'weak', 'glare', 'conflict', 'stale', 'wrong_light'])
def test_split_near_bar_follows_a_current_distant_approach_only(case):
    _, lane, signal = _approach_fixture()
    for lamp in signal.lamps:
        lamp.shape = 'round'
    tracker = VisualApproach()
    for i in range(2):
        tracker.update(painted_intersection(10.85, bar=case != 'unseen'),
                       CAM, lane, signal, .2*i, 1.5, True, False)
    if case != 'unseen':
        assert tracker.current.approach and tracker.current.kind == 'stop_line'
    image = painted_intersection(10.5, bar=False)
    if case == 'no_zebra':
        image.fill(116)
    image[271:273] = 138
    if case in ('side', 'central', 'strong'):
        x = 310 if case == 'central' else 220
        signal.lamps.append(TrafficLamp((x, 178, x+7, 199), .7 if case == 'strong' else .27,
                                        'yellow', 'arrow', True, 17.))
    elif case == 'one_row':
        image[271] = 116
    elif case == 'gap':
        image[271:273, 307:334] = 116
    elif case == 'tinted':
        image[271:273] = (80, 159, 175)
    elif case == 'one_head':
        signal.lamps.pop()
    elif case == 'short_lane':
        lane = replace(lane, extent_m=7.)
    elif case == 'shift':
        image[271:273], image[274:276] = 116, 138
    elif case == 'weak':
        image[271:273] = 130
    elif case == 'glare':
        image[271:273, 311:335] = 116
    elif case == 'conflict':
        signal.lamps.append(TrafficLamp((310, 180, 315, 200), .7, 'green', 'round', True, 12.))
    elif case == 'stale':
        signal.observation_age_s = .2
    elif case == 'wrong_light':
        signal.raw_state = 'yellow'
    phase = tracker.update(image, CAM, lane, signal, .7 if case == 'late' else .4,
                           0. if case == 'stopped' else 1.5, True, False)
    assert phase is None
    rolling = tracker.current and tracker.current.kind == 'stop_line' and tracker.current.approach
    assert bool(rolling) == (case in ('clear', 'side'))
    if rolling:
        assert tracker.current.row_v == 272 and tracker.current.distance_m == pytest.approx(10.49, abs=.02)
        image[271:273] = 116
        tracker.update(image, CAM, lane, signal, .6, 1.5, True, False)
        assert not tracker.current.approach


@pytest.mark.parametrize('case', ['yellow', 'red', 'green', 'miss', 'stale', 'shift', 'no_bar', 'no_road'])
def test_yellow_vote_requires_a_current_bar_crossing_and_restrictive_lamp(case):
    tracker = VisualApproach()
    _, lane, light = _approach_fixture(color='yellow')
    for i in range(3):
        if i == 2:
            light.observation_age_s = 1.1 if case == 'stale' else .25
            if case in ('red', 'green'):
                light.raw_state = case
                light.lamps = [replace(head, color=case) for head in light.lamps]
            if case == 'miss':
                light.lamps = []
            if case == 'shift':
                light.lamps = [replace(light.lamps[0], box=(317., 185., 323., 201.))]
        frame = painted_intersection(16., bar=not (i == 2 and case == 'no_bar'))
        tracker.update(frame, CAM, lane, light, .25*i, 1.8, True, False)
    light.stop = tracker.current or StopTarget()
    decision = AdvisoryFSM(profile(None)).update(ok_road(), [], .5, True, light, 1.8,
                                                  corridor_verified=case != 'no_road')
    if case in ('red', 'yellow'):
        assert decision.state == 'SLOW' and 11. < light.stop.coast_range_m < light.stop.distance_m
    else:
        assert decision.state == 'WAIT'


@pytest.mark.parametrize('color', ['red', 'yellow'])
def test_one_transverse_bar_and_a_zebra_provide_a_continuous_braking_target(color):
    tracker, fsm = VisualApproach(), AdvisoryFSM(profile(None))
    _, lane, _ = _approach_fixture()
    decisions = []
    for i in range(56):
        gap, t = 16.-i*.25, i*.18
        signal = TrafficSignal(state=color if i else 'none', raw_state=color)
        phase = tracker.update(painted_intersection(gap), CAM, lane, signal, t, 1.4, True, False)
        if i == 0:
            assert tracker.current is None
            continue
        signal.stop = tracker.current
        assert signal.stop is not None, gap
        if gap > 13.:
            assert signal.stop.kind == 'crosswalk'
        if gap < 8.:
            assert phase == 'bar' and signal.stop.kind == 'stop_line'
            assert signal.stop.distance_m == pytest.approx(gap, abs=.16)
        decisions.append((gap, fsm.update(ok_road(), [], t, True, signal, 1.4, corridor_verified=True).state))
    first = next(i for i, (_, state) in enumerate(decisions) if state == 'WAIT')
    assert 3. <= decisions[first][0] <= 3.5
    assert all(state == 'SLOW' for _, state in decisions[:first])
    assert all(state == 'WAIT' for _, state in decisions[first:])


@pytest.mark.parametrize('case', ['unconfirmed', 'repeated', 'coloured', 'off_axis', 'interrupted',
                                  'missing_lane', 'turning', 'stale', 'near', 'green_conflict'])
def test_far_crossing_requires_current_repeated_evidence(case):
    tracker = VisualApproach()
    _, lane, _ = _approach_fixture()
    image = painted_intersection(7. if case == 'near' else 16., bar=False, tinted=case == 'coloured')
    cam = replace(CAM, yaw=.1) if case == 'off_axis' else CAM
    signal = TrafficSignal(state='red', raw_state='red')
    if case != 'unconfirmed':
        tracker.update(image, cam, lane, signal, 0., 2., True, False)
    if case == 'missing_lane':
        lane = replace(lane, left_rows=0)
    if case == 'green_conflict':
        signal.lamps = _approach_fixture(color='green')[2].lamps
    signal.turning = case == 'turning'
    signal.observation_age_s = .2 if case == 'stale' else 0.
    t = {'interrupted': .45, 'repeated': 0.}.get(case, .2)
    tracker.update(image, cam, lane, signal, t, 2., True, False)
    assert not (tracker.current and tracker.current.approach)


@pytest.mark.parametrize("case", ["casing", "independent", "lit", "strong"])
def test_nested_red_housing_and_lens_have_one_approach_vote(case):
    from ruralav.planning.visual_stop import front_pair

    image = np.full((CAM.height, CAM.width, 3), 40, np.uint8)
    heads = [TrafficLamp((x, 209., x+4, 218.), .7, "red", "round", True, 1.9)
             for x in (313., 341.)]
    outer = TrafficLamp((340., 204., 346., 220.), .24, "yellow", "unknown", True, 15.)
    if case == "independent":
        outer.box = (333., 204., 339., 220.)
    if case == "lit":
        image[211:214, 342:345] = (15, 180, 245)
    if case == "strong":
        outer.score = .8
    signal = TrafficSignal(state="red", raw_state="red", lamps=[*heads, outer])
    assert front_pair(signal, CAM, "red", image) == (case == "casing")


@pytest.mark.parametrize('case', ['coast', 'twice', 'reacquired', 'no_history', 'one_head', 'shift',
                                  'side', 'stale', 'gap', 'duplicate', 'too_close', 'no_zebra',
                                  'blocked', 'no_road', 'stopped', 'fast', 'amber', 'conflict', 'turn'])
def test_brief_bar_loss_during_restrictive_phase_change(case):
    tracker = VisualApproach()
    _, lane, signal = _approach_fixture(color='yellow')
    gap = 10. if case == 'too_close' else 13.5
    for t in (0., .17):
        tracker.update(painted_intersection(gap, bar=case != 'no_history'), CAM, lane, signal,
                       t, 1.25, True, False)
    frame = painted_intersection(gap, bar=False)
    signal.raw_state = 'yellow' if case == 'amber' else 'red'
    signal.lamps = [replace(lamp, color=signal.raw_state, shape='round') for lamp in signal.lamps]
    signal.observation_age_s = .72 if case == 'stale' else .17
    if case == 'one_head':
        signal.lamps.pop()
    elif case == 'shift':
        signal.lamps[1].box = (345, 185, 351, 201)
    elif case == 'side':
        signal.lamps[0].shape = 'arrow_left'
    elif case == 'no_zebra':
        frame[:] = 116
    elif case == 'blocked':
        frame[301:317, 280:360] = 15
    elif case == 'conflict':
        signal.lamps.append(replace(signal.lamps[0], color='green'))
    elif case == 'turn':
        signal.turning = True
    speed = {'stopped': 0., 'fast': 2.5}.get(case, 1.25)
    t = {'gap': .47, 'duplicate': .17}.get(case, .34)
    tracker.update(frame, CAM, lane, signal, t, speed, True, False)
    if case in ('twice', 'reacquired'):
        assert tracker.current and math.isfinite(tracker.current.coast_range_m)
        assert tracker.crossing_vote.t == .17
        t += .17
        signal.observation_age_s += .17
        tracker.update(painted_intersection(gap, bar=case == 'reacquired'), CAM, lane, signal,
                       t, speed, True, False)
    signal.stop = tracker.current or StopTarget()
    decision = AdvisoryFSM(profile(None)).update(ok_road(), [], t, True, signal, speed,
                                                  corridor_verified=case != 'no_road')
    if case in ('coast', 'reacquired'):
        assert decision.state == 'SLOW'
        assert signal.stop.kind == 'crosswalk' and signal.stop.segment_px is None
        assert 11. < signal.stop.coast_range_m < signal.stop.distance_m
    else:
        assert decision.state == 'WAIT'


@pytest.mark.parametrize("case", ["red", "yellow", "green", "moving", "turn", "conflict",
                                  "age", "no_edge", "single", "uncalibrated", "queue", "reached"])
def test_stationary_bar_only_labels_a_hold(case):
    from ruralav.planning.visual_stop import stationary_bar, zebra_edge

    frame = painted_intersection(5., bar=case != "single")
    _, row, multi = zebra_edge(frame, CAM, .84)
    assert multi
    if case != "no_edge":
        frame[int(row)+1] = 195
    color = case if case in ("green", "yellow") else "red"
    signal = TrafficSignal(state=color, raw_state=color, stop=StopTarget())
    if case == "queue":
        signal.stop = StopTarget("lead_vehicle", 2.)
    if case == "reached":
        signal.stop.reached = True
    if case == "age":
        signal.observation_age_s = .1
    if case == "conflict":
        signal.lamps = _approach_fixture(color='green')[2].lamps
    signal.turning = case == "turn"
    camera = replace(CAM, calibrated=False) if case == "uncalibrated" else CAM
    bar = stationary_bar(frame, camera, .84, signal, .25 if case == "moving" else 0.)
    if case not in ("red", "yellow"):
        assert bar is None
        return
    assert bar.kind == "stop_line" and bar.distance_m == pytest.approx(5., abs=.1)
    assert not bar.approach and not bar.confirm_with_marking
    signal.stop = bar
    assert AdvisoryFSM(profile(None)).update(ok_road(), [], .25, True, signal, 0.,
                                             corridor_verified=True).state == "WAIT"


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['bar', 'far_car', 'queue', 'nearer', 'unknown_range', 'straight',
                                  'gap', 'turn', 'faint', 'shift', 'short', 'one_head', 'moving'])
def test_aligned_edge_recovers_only_the_nearer_stationary_label(mirror, case):
    from ruralav.planning.visual_stop import stationary_bar, zebra_edge
    from ruralav.planning.advisory import can_approach_stop

    frame = painted_intersection(5.8)
    _, row, multi = zebra_edge(frame, CAM, .84)
    assert multi
    frame[int(row)+1] = 200
    _, lane, signal = _approach_fixture()
    lane = replace(lane, valid=False, reason="one_side", left_rows=27, right_rows=0,
                   left_continuous_m=6.5, right_continuous_m=0.)
    if case == 'gap':
        lane = replace(lane, left_continuous_m=2.)
    elif case == 'turn':
        lane = replace(lane, slope=.1)
    elif case == 'faint':
        lane = replace(lane, left_rows=12)
    elif case == 'short':
        lane = replace(lane, extent_m=5.)
    elif case == 'shift':
        lane = replace(lane, offset_m=.4)
    elif case == 'straight':
        lane = replace(lane, reason='tracking')
    elif case == 'one_head':
        signal.lamps.pop()
    if mirror:
        lane = replace(lane, left_rows=0, right_rows=lane.left_rows,
                       right_continuous_m=lane.left_continuous_m, left_continuous_m=0.)
        frame = frame[:, ::-1].copy()
    signal.stop = StopTarget()
    if case in ('queue', 'far_car', 'nearer', 'unknown_range'):
        gap = dict(queue=3., unknown_range=math.nan).get(case, 13.)
        signal.stop = StopTarget('lead_vehicle', gap, stop_bar_m=4. if case == 'nearer' else math.inf)
    bar = stationary_bar(frame, CAM, .84, signal, .2 if case == 'moving' else 0., entry_lane=lane)
    if case not in ('bar', 'far_car'):
        assert bar is None
        return
    assert bar.distance_m == pytest.approx(5.8, abs=.15) and not bar.approach
    signal.stop = bar
    assert not can_approach_stop(signal, 1., verified_path=True, moving=.8, reaction=1.,
                                 decel=2.5, signal_near=25.)
