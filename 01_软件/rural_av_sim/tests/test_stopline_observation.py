"""Keep a measured stop bar as a thinner stripe behind it becomes visible."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, find_stop_marking
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach, transverse_bar
from ruralav.types import Obstacle
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import ok_road


def markings(gap, offset, *, crossing=False):
    """Integrate the fraction of each pixel covered by 35 cm and 15 cm paint."""
    rows = np.arange(CAM.height)
    image = np.full((CAM.height, CAM.width, 3), 99, np.uint8)
    for depth, width in ((gap + offset, .35), (gap + offset + 2., .15)):
        _, (bottom, top) = CAM.ground_to_image([depth, depth + width], [0., 0.])
        coverage = np.minimum(rows + .5, bottom) - np.maximum(rows - .5, top)
        image += np.rint(110 * np.clip(coverage, 0., 1.)).astype(np.uint8)[:, None, None]
    if crossing:
        depth = gap + offset + np.array([2.15, 2.15, 6., 6.])
        for left in np.arange(-1.4, 1.6, .8):
            pixels = CAM.ground_to_image(depth, left + np.array([0., .45, .45, 0.]))
            cv2.fillConvexPoly(image, np.rint(np.column_stack(pixels)).astype(np.int32), (209,)*3, cv2.LINE_AA)
    return image


def observation(colour='red'):
    _, lane, signal = _approach_fixture(6., colour)
    signal.lamps = [replace(lamp, shape='round') for lamp in signal.lamps]
    signal.light_distance_m = 36.
    return lane, signal


@pytest.mark.parametrize('case', ['current', 'missing', 'stale', 'unconfirmed', 'reversed', 'lost_road',
                                  'no_segment', 'other_row', 'green_conflict', 'no_approach',
                                  'no_matching_head', 'old_classification'])
def test_colour_window_and_grid_agree_only_on_a_fresh_repeated_edge(monkeypatch, case):
    from ruralav.planning.visual_stop import VisualStop
    from ruralav.types import StopTarget

    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    image = markings(9.2, .846, crossing=True)
    mask = np.ones((240, 320), np.float32)
    for i, row in enumerate((275., 276.)):
        # The narrow scan samples complete pixels. The ground scan sees
        # the near edge within the next pixel, over 25 cm closer.
        grid_row = row + (1.3 if case == 'other_row' else .93)
        depths, _ = CAM.image_to_ground([CAM.cx]*2, [row, grid_row])
        grid = StopTarget('stop_line', depths[1], row_v=grid_row,
                          segment_px=None if case == 'no_segment' else (280., grid_row, 360., grid_row))
        found = None if case == 'missing' and i else grid
        monkeypatch.setattr('ruralav.perception.traffic_light.find_stop_marking', lambda *_a, **_k: found)
        bar = VisualStop('stop_line', depths[0]-.846, row_v=row, segment_px=(290., row, 350., row),
                         approach=case != 'no_approach')
        _, signal = observation('yellow')
        if case == 'stale':
            signal.observation_age_s = .2
        if case == 'unconfirmed':
            signal.raw_state = 'red'
        if case == 'green_conflict':
            signal.lamps[0].color = 'green'
        if case == 'no_matching_head':
            signal.lamps.clear()
        t = .2*i if case != 'reversed' else .3-.2*i
        # The ordinary colour window has confirmed yellow, without
        # dedicated pair votes from the separate housing classifier.
        reader.last_t = t-.1 if case == 'old_classification' else t
        reader.locate_stop(signal, image, CAM, [], t, offset_m=.846, visual_stop=bar,
                           road_mask=None if case == 'lost_road' else mask)
    assert not signal.stop_measured
    if case == 'current':
        assert signal.stop.approach
        assert signal.stop.distance_m == pytest.approx(depths[1]-.846)
    elif case in ('stale', 'unconfirmed', 'lost_road', 'no_segment', 'other_row', 'green_conflict',
                  'no_matching_head', 'old_classification'):
        assert signal.stop is grid and not getattr(signal.stop, 'approach', False)
    else:
        assert signal.stop is bar


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('interval,crossing', [(.18, False), (.31, True)])
def test_bumper_measurement_survives_the_first_visible_parallel_stripe(path, interval, crossing):
    cfg = profile(path)
    speed, offset = 1.45, .846
    reader = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    tracker, fsm = VisualApproach(offset), AdvisoryFSM(cfg)
    states = []
    # The thin stripe falls on and off the pixel grid. At 7.82 m it
    # becomes visible for one frame. The near bar remains clear throughout.
    for i, gap in enumerate(np.arange(12., 2.45, -speed*interval)):
        image = markings(gap, offset, crossing=crossing)
        lane, signal = observation()
        t = i*interval
        tracker.update(image, CAM, lane, signal, t, speed, True, False)
        reader.locate_stop(signal, image, CAM, [], t, offset_m=offset)
        if tracker.current:
            signal.stop = tracker.current.reconcile(signal.stop, CAM, offset, measured=signal.stop_measured)
        if gap < 9.:
            assert signal.stop.kind == 'stop_line'
            assert signal.stop.distance_m == pytest.approx(gap, abs=.22)
        advice = fsm.update(ok_road(), [], t, True, signal, speed, corridor_verified=True)
        states.append((gap, advice.state))
    assert all(s == 'SLOW' for g, s in states if g > 3.6)
    assert all(s == 'WAIT' for g, s in states if g < 3.2)


@pytest.mark.parametrize('case', ['same', 'single', 'stale', 'different_colour', 'no_calibration',
                                  'replayed', 'late', 'missing', 'offset_change', 'farther', 'queue',
                                  'off_road', 'several', 'similar_width', 'occluded'])
def test_an_extra_stripe_alone_never_establishes_a_new_stop_line(case):
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    offset = .846
    for i, gap in enumerate([8.607, 8.346, 8.085]):
        if case == 'single' and i < 2:
            continue
        image = markings(gap, offset)
        if case == 'missing' and i == 2:
            image.fill(99)
        _, signal = observation()
        reader.locate_stop(signal, image, CAM, [], .18*i, offset_m=offset)
    _, signal = observation('yellow' if case == 'different_colour' else 'red')
    image = markings(7.824, offset)
    if case == 'farther':
        image.fill(99)
        image[271], image[277] = 154, 209
    if case == 'several':
        image[277] = 200
    if case == 'similar_width':
        image[273:275] = 209
    if case == 'occluded':
        image[279:284, 290:323] = 99
    if case == 'stale':
        signal.observation_age_s = .15
    if case == 'offset_change':
        offset = 1.3
    cam = replace(CAM, calibrated=case != 'no_calibration')
    mask = np.zeros(image.shape[:2], np.uint8) if case == 'off_road' else None
    lead = Obstacle(4, 'car', .9, (266., 211., 377., 347.), in_corridor=True,
                    distance_m=6., distance_forward_m=6., distance_lateral_m=.1)
    t = {'replayed': .36, 'late': .77}.get(case, .54)
    if case == 'same':
        assert find_stop_marking(image, cam, []) is None
    reader.locate_stop(signal, image, cam, [lead] if case == 'queue' else [], t,
                       offset_m=offset, road_mask=mask)
    assert signal.stop_measured == (case == 'same')
    if case == 'same':
        assert signal.stop.distance_m == pytest.approx(7.824, abs=.1)
    if case == 'queue':
        assert signal.stop.kind == 'lead_vehicle'


def projected_markings(cam, gap, offset, near_half, far_half):
    image = np.full((cam.height, cam.width, 3), 95, np.uint8)
    for z, half_width in ((gap+offset, near_half), (gap+offset+2., far_half)):
        pixels = cam.ground_to_image([z, z+.25, z+.25, z], np.array([1., 1., -1., -1.])*half_width)
        cv2.fillConvexPoly(image, np.rint(np.column_stack(pixels)).astype(np.int32), (205,)*3)
    return image


@pytest.mark.parametrize('yaw', [-8., 8.])
@pytest.mark.parametrize('gap,offset', [(3., .45), (5., 1.15), (8., .84)])
def test_a_yawed_camera_observes_the_same_ground_band_and_bumper_gap(yaw, gap, offset):
    cam = replace(CAM, yaw=np.deg2rad(yaw), pitch=.03)
    for half_width in (.52, 1.75):
        image = projected_markings(cam, gap, offset, half_width, half_width)
        bar = transverse_bar(image, cam, offset)
        if half_width < 1.:
            assert bar is None
            continue
        assert bar and bar.distance_m == pytest.approx(gap, abs=.15)
        left, top, right, bottom = bar.segment_px
        depth, side = cam.image_to_ground([left, right], [top, bottom])
        assert depth == pytest.approx([gap+offset]*2, abs=.2)
        assert side == pytest.approx([1.25, -1.25], abs=.06)


@pytest.mark.parametrize('yaw', [-8., 8.])
@pytest.mark.parametrize('case', ['current', 'stale', 'inconsistent_endpoints'])
def test_grid_confirmation_uses_the_projected_segment_across_the_lane(yaw, case):
    cam = replace(CAM, yaw=np.deg2rad(yaw), pitch=.03)
    image = projected_markings(cam, 7.5, .846, 1.75, 1.1)
    bar = transverse_bar(image, cam, .846)
    bar.confirm_with_marking = True
    grid = find_stop_marking(image, cam, [])
    grid.distance_m -= .846
    if case == 'inconsistent_endpoints':
        x, y, u, v = grid.segment_px
        grid.segment_px = (x, y+3., u, v-3.)
    stop = bar.reconcile(grid, cam, .846, measured=case != 'stale')
    assert stop.approach == (case == 'current')
    if case == 'current':
        assert stop.distance_m == pytest.approx(min(bar.distance_m, grid.distance_m))


@pytest.mark.parametrize('case', ['uncalibrated', 'wrong_size', 'negative_offset', 'infinite_offset',
                                  'replayed', 'backwards'])
def test_invalid_camera_frames_do_not_turn_a_missed_bar_into_a_distant_approach(case):
    tracker = VisualApproach({'negative_offset': -1., 'infinite_offset': np.inf}.get(case, .846))
    lane, signal = observation()
    image = np.full((CAM.height, CAM.width, 3), 95, np.uint8)
    if case in ('replayed', 'backwards'):
        tracker.update(image, CAM, lane, signal, 1., 1.4, True, False)
        assert tracker.current.approach
    if case == 'wrong_size':
        image = image[:-1]
    cam = replace(CAM, calibrated=case != 'uncalibrated')
    t = .9 if case == 'backwards' else 1.
    for _ in range(2):
        assert tracker.update(image, cam, lane, signal, t, 1.4, True, False) is None
        assert not (tracker.current and tracker.current.approach)
