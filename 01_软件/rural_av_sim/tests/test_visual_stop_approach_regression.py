"""A confirmed red or yellow must brake for the same measured bumper gap."""
from dataclasses import replace

import pytest

from ruralav.perception.local_lane import LaneEstimate
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach
from ruralav.types import StopTarget
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_stop_target_camera_approach import exposure
from test_traffic_light import RED, YELLOW, camera, housing, light, ok_road, road_image


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('colour,state', [(RED, 'red'), (YELLOW, 'yellow')])
@pytest.mark.parametrize('interval,origin', [(.2, 0.), (.4, 0.), (.4, 1500000000.)])
def test_two_stop_heads_and_a_bar_slow_until_the_braking_boundary(path, colour, state, interval, origin):
    cfg, cam = profile(path), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    tracker, fsm = VisualApproach(), AdvisoryFSM(cfg)
    lane = LaneEstimate(True, 'tracking', left_rows=29, right_rows=9, residual_m=.013, extent_m=10.)
    lamps = [housing(colour, at=(x, 150)) for x in (523, 657)]
    states = []
    for i in range(round(2./interval)+1):
        t = origin + interval*i
        gap = 6.4 - 1.6*interval*i
        image = road_image(cam, stop_line_m=gap+.84)
        # A parallel edge behind the bar prevents treating the two full
        # stripes as a single isolated mark in the ground-grid detector.
        row = round(cam.cy + cam.fy*cam.height_m/(gap+2.84))
        image[row-2:row+1] = 200
        for lamp, (x, y, u, v) in lamps:
            image[y:v+1, x:u+1] = lamp[y:v+1, x:u+1]
        signal = lights.update(image, [light(box) for _, box in lamps], t, 0., cam.fx)
        phase = tracker.update(image, cam, lane, signal, t, 1.6, True, False)
        lights.locate_stop(signal, image, cam, [], t, offset_m=.84)
        if i < 3:
            assert signal.state == 'none' and phase is None and tracker.current is None
        else:
            assert signal.state == signal.raw_state == state
            assert tracker.current and tracker.current.distance_m == pytest.approx(gap, abs=.03)
            if i == 3:
                assert phase is None  # The vote alone cannot supply a crossing path.
            signal.stop = tracker.current.reconcile(signal.stop, cam, measured=signal.stop_measured)
        states.append(fsm.update(ok_road(), [], t, True, signal, 1.6, corridor_verified=True).state)
    # The stopping margin at 1.6 m/s is 3.612 m. Only the last two
    # exposures at 5 Hz (one at 2.5 Hz) fall inside it.
    expected = ['SLOW']*6 + ['WAIT']*2 if interval == .2 else ['SLOW']*2 + ['WAIT']
    assert states == ['CRUISE']*3 + expected


@pytest.mark.parametrize('earlier,current', [('yellow', 'red'), ('red', 'yellow')])
def test_a_stop_colour_change_cannot_borrow_a_preliminary_bar(earlier, current):
    tracker = VisualApproach()
    for i, colour in enumerate((earlier, current)):
        image, lane, signal = _approach_fixture(5.4-.3*i, colour)
        signal.lamps = [replace(lamp, shape='round') for lamp in signal.lamps]
        if i == 0:
            signal.state = 'none'
        assert tracker.update(image, CAM, lane, signal, i*.2, 1.5, True, False) is None
    assert tracker.current and not tracker.current.approach


@pytest.mark.parametrize('colour', ['red', 'yellow'])
@pytest.mark.parametrize('distances,speed', [((7.8, 7.4, 7.), 2.), ((4.36, 4.08, 3.8), 1.4)])
def test_both_orders_of_subpixel_rounding_keep_the_nearer_bar(colour, distances, speed):
    cfg = profile(None)
    lights = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    tracker, fsm = VisualApproach(), AdvisoryFSM(cfg)
    for i, distance in enumerate(distances):
        t = .2*i
        image, lane, signal = exposure(distance)
        signal.state = signal.raw_state = colour
        signal.lamps = [replace(lamp, color=colour) for lamp in signal.lamps]
        tracker.update(image, CAM, lane, signal, t, speed, True, False)
        lights.locate_stop(signal, image, CAM, [], t, offset_m=.84)
        bar = tracker.current
        if i == 1:
            assert signal.stop_measured and abs(bar.row_v-signal.stop.row_v) < 1.
            # The grid reports 7.277 m against 7.398 m in the first case,
            # but 4.077 m against 4.059 m when the stripe is closer.
            assert (signal.stop.distance_m < bar.distance_m) == (distance == 7.4)
        target = signal.stop
        signal.stop = bar.reconcile(target, CAM, measured=signal.stop_measured)
        if i:
            assert signal.stop.distance_m <= min(target.distance_m, bar.distance_m) + 1e-6
        advice = fsm.update(ok_road(), [], t, True, signal, speed, corridor_verified=True)
        assert advice.state == 'SLOW'


def distant_markings(colour='red', *, crossing=False):
    """Two adjacent positions at 640x480, sampled from a 4x render.

    The 35 cm stop bar is followed by a 15 cm transverse stripe 2 m back.
    At the second position the thin stripe covers 1/4 of each of two
    image rows. Road has intensity 99 and a fully painted pixel has 209.
    """
    image, lane, signal = _approach_fixture(10., colour)
    signal.lamps = [replace(lamp, shape='round') for lamp in signal.lamps]
    signal.light_distance_m = 32.
    image.fill(99)
    first = image.copy()
    first[267] = 154
    first[271], first[272] = 126, 209
    image[267:269] = 126
    image[272], image[273] = 182, 154
    if crossing:
        for x in range(292, 350, 19):
            first[263:267, x:x+8] = 209
            image[263:268, x:x+8] = 209
    return first, image, lane, signal


@pytest.mark.parametrize('colour', ['red', 'yellow'])
@pytest.mark.parametrize('crossing', [False, True])
def test_split_parallel_stripe_uses_the_current_strong_near_edge(colour, crossing):
    first, image, lane, signal = distant_markings(colour, crossing=crossing)
    tracker = VisualApproach()
    for i, frame in enumerate((first, first, image)):
        phase = tracker.update(frame, CAM, lane, signal, .1*i, 1.45, True, False)
        assert phase is None
    bar = tracker.current
    # The previous near edge was row 272 (10.49 m). The nearer one is
    # now at 273 (10.14 m). Neither the old range nor a farther stripe fits.
    assert bar.kind == 'stop_line' and bar.approach
    assert bar.row_v == 273. and bar.distance_m == pytest.approx(10.14, abs=.01)
    for veto in (StopTarget('lead_vehicle', 5.), StopTarget('crosswalk', 7.),
                 StopTarget('stop_line', 6.), StopTarget('stop_line', 0., reached=True)):
        assert bar.reconcile(veto, CAM) is veto
    # A split stripe never provides two consecutive observations by itself.
    assert tracker.update(image, CAM, lane, signal, .3, 1.45, True, False) is None
    assert not (tracker.current and tracker.current.approach)


@pytest.mark.parametrize('prior_row', [280, 281])
def test_near_stripe_straddling_eight_metres_keeps_the_closer_edge(prior_row):
    first, image, lane, signal = distant_markings()
    tracker = VisualApproach(offset_m=.846)
    first.fill(99)
    first[273] = 154
    first[prior_row-1:prior_row+1] = 209
    for t in (0., .1):
        tracker.update(first, CAM, lane, signal, t, 1.45, True, False)
    image.fill(99)
    image[273:275] = 126
    image[280:282] = 209
    phase = tracker.update(image, CAM, lane, signal, .2, 1.45, True, False)
    assert phase is None
    assert tracker.current.approach and tracker.current.distance_m == pytest.approx(7.995, abs=.002)
    # Both edges of the strong stripe are now within 8 m. No split-only
    # recovery is allowed here, even after an ordinary observation.
    first[prior_row-1:prior_row+1] = 99
    first[281:283] = 209
    for t in (.3, .4):
        tracker.update(first, CAM, lane, signal, t, 1.45, True, False)
    image[280] = 99
    image[282] = 209
    tracker.update(image, CAM, lane, signal, .5, 1.45, True, False)
    assert not (tracker.current and tracker.current.approach)


def test_slow_camera_reacquires_the_same_bar_but_split_pixels_never_supply_steering():
    first, image, lane, signal = distant_markings()
    tracker = VisualApproach(offset_m=.846)
    first.fill(99)
    first[270], first[275:277] = 154, 209
    for t in (0., .32):
        tracker.update(first, CAM, lane, signal, t, 2., True, False)
    image.fill(99)
    image[271:273] = 126
    image[277:279] = 209
    assert tracker.update(image, CAM, lane, signal, .64, 2., True, False) is None
    assert tracker.current.approach and tracker.current.row_v == 278
    image.fill(99)
    image[273], image[280:282] = 154, 209
    assert tracker.update(image, CAM, lane, signal, .96, 2., True, False) is None
    assert tracker.current.approach and tracker.current.row_v == 281


@pytest.mark.parametrize('case', ['unconfirmed', 'near_missing', 'near_tinted', 'weak_near',
                                  'far_missing', 'one_row', 'partial', 'reflection',
                                  'faded', 'tinted', 'nearer_stripe', 'wrong_spacing', 'shifted_bar',
                                  'stale', 'different_heads', 'one_head', 'colour_change', 'unresolved',
                                  'turn', 'short_lane', 'braked', 'no_calibration', 'late', 'replay'])
def test_distant_split_stripe_needs_both_current_edges_and_a_continuous_vote(case):
    first, image, lane, signal = distant_markings()
    tracker = VisualApproach()
    for t in ((.1,) if case == 'unconfirmed' else (0., .1)):
        tracker.update(first, CAM, lane, signal, t, 1.45, True, False)
    assert tracker.current.approach == (case != 'unconfirmed')
    if case == 'near_missing':
        image[272:274] = 99
    if case == 'near_tinted':
        image[272:274, 297:308] = (75, 190, 230)
    if case == 'weak_near':
        image[272:274] = 151
        image[274:278] = 120
    if case == 'far_missing':
        image[267:269] = 99
    if case == 'one_row':
        image[267] = 99
    if case == 'partial':
        image[267:269, :320] = 99
    if case == 'reflection':
        image[262:267] = 126
    if case == 'faded':
        image[267:269] = 113
    if case == 'tinted':
        image[267:269] = (82, 130, 174)
    if case == 'nearer_stripe':
        image[285] = 209
    if case == 'wrong_spacing':
        image[267:269], image[260:262] = 99, 126
    if case == 'shifted_bar':
        image[267:274] = 99
        image[271:273], image[277:279] = 126, 209
    if case == 'stale':
        signal.observation_age_s = .1
    if case == 'different_heads':
        signal.lamps = [replace(lamp, box=(x, 185, x+6, 201))
                        for lamp, x in zip(signal.lamps, (285, 325))]
    if case == 'one_head':
        signal.lamps.pop()
    if case == 'colour_change':
        signal.state = signal.raw_state = 'yellow'
        signal.lamps = [replace(lamp, color='yellow') for lamp in signal.lamps]
    if case == 'unresolved':
        signal.lamps[0].shape = 'unknown'
    if case == 'short_lane':
        lane = replace(lane, extent_m=7.)
    cam = replace(CAM, calibrated=case != 'no_calibration')
    t = {'late': .51, 'replay': .1}.get(case, .2)
    speed = 0. if case == 'braked' else 1.45
    assert tracker.update(image, cam, lane, signal, t, speed, case != 'turn', False) is None
    assert not (tracker.current and tracker.current.approach)
