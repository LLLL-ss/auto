"""RGB stop and departure sequences, including nearby amber-coloured clutter."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, classify_lamp
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import dim_pair
from test_compact_signal_pair import compact
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import GREEN, RED, YELLOW, housing, light, ok_road


def amber_clutter(image, shape, mirror=False, lens=None):
    # The small rear casing has two continuous, uneven yellow columns,
    # a pale side reflection and a dark base. The detector crop jitters.
    if shape == 'edge':
        chip = np.full((25, 12, 3), 22, np.uint8)
        chip[1, 1] = (54, 154, 201)
        chip[3:10, 0] = (52, 130, 184)
        chip[15, 5] = 200
    elif shape in ('cropped', 'base', 'high', 'low', 'glint', 'long'):
        h, begin, end = {'cropped': (6, 0, 6), 'base': (6, 0, 3),
                         'high': (8, 2, 7), 'low': (11, 5, 11), 'glint': (8, 0, 6),
                         'long': (13, 3, 10)}[shape]
        chip = np.full((h, 5, 3), 27, np.uint8)
        chip[begin:end, 1] = (53, 114, 146)
        chip[begin:end, 2] = (4, 124, 159)
        if shape == 'base':
            chip[3, 1] = (28, 109, 136)
        if shape == 'low':
            chip[:8, -1] = (146, 175, 192)
            chip[5, 1] = 92
        if shape == 'long':
            chip[[3, 7, 9], 2] = 122
            chip[5, 1] = (52, 100, 142)
        if shape == 'glint':
            chip[:6, 1] = (127, 190, 218)
            chip[1, 1] = 34
    else:
        chip = np.array([
            [[98, 94, 100], [54, 110, 135], [0, 126, 167], [180, 189, 186]],
            [[94, 86, 103], [54, 118, 142], [3, 126, 162], [174, 166, 183]],
            [[12, 5, 2], [52, 113, 147], [0, 125, 153], [140, 166, 180]],
            [[21, 25, 26], [126, 169, 212], [19, 22, 27], [138, 140, 141]],
            [[31, 23, 23], [33, 20, 22], [41, 23, 22], [34, 27, 18]],
        ], np.uint8)
        if shape == 'padded':
            chip = np.pad(chip, ((1, 0), (0, 0), (0, 0)), constant_values=114)
    h, w = chip.shape[:2]
    if lens is not None:
        chip[h//2, w//2] = lens
    x, y = 275, 200
    image[y:y+h, x:x+w] = chip[:, ::-1] if mirror else chip
    return light((x, y, x+w, y+h), .28)


@pytest.mark.parametrize('shape', ['short', 'padded', 'edge', 'cropped', 'base', 'high', 'low', 'glint', 'long'])
@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (5, 158, 221), (225, 225, 225)])
def test_unlit_colour_is_distinct_from_a_current_middle_aperture(shape, mirror, lens):
    image = np.full((480, 640, 3), 94, np.uint8)
    obj = amber_clutter(image, shape, mirror, lens)
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    expected = 'yellow' if lens else 'none'
    for i in range(5):
        signal = reader.update(image, [obj], .16*i)
        assert signal.raw_state == expected
    assert signal.state == expected


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('defect', ['clear', 'yellow', 'miss'])
def test_side_housing_does_not_prevent_a_matching_release_or_excuse_a_miss(path, defect):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    reader.state, reader.sim_red_pending = 'red', True
    reader.seen_t = reader.last_t = 0.
    reader.sim_red_heads = (0., ((290.5, 192.), (313.5, 192.)))
    fsm = AdvisoryFSM(cfg)
    for i in range(1, 6):
        image = compact()
        if defect == 'miss' and i == 3:
            image[195:197, 313] = 20
        lens = (10, 181, 232) if defect == 'yellow' and i == 3 else None
        obj = amber_clutter(image, 'short' if i % 2 else 'padded', lens=lens)
        signal = reader.update(image, [obj], i*.2)
        advice = fsm.update(ok_road(), [], i*.2, True, signal, 0., corridor_verified=True)
        released = defect == 'clear' and i >= 4
        assert (signal.state == 'green') == released
        assert advice.state == ('CRUISE' if released else 'WAIT')


@pytest.mark.parametrize('age', [.04, .2, .4])
def test_cached_green_cannot_create_a_crossing_path_at_a_stopped_bar(age):
    tracker = VisualApproach()
    image, lane, red = _approach_fixture(2.2)
    green = _approach_fixture(2.2, 'green')[2]
    for t in (0., .2, .4):
        tracker.update(image, CAM, lane, red, t, 0., True, False)
    assert tracker.stopped
    stale = replace(green, observation_age_s=age)
    assert tracker.update(image, CAM, lane, stale, .6, 0., True, False) is None
    assert tracker.update(image, CAM, lane, green, .8, 0., True, False) == 'release'


@pytest.mark.parametrize('defect', ['clear', 'offset_divider', 'cap', 'amber', 'dim', 'red', 'partial', 'no_foot',
                                    'no_divider', 'shift', 'missing'])
def test_tracked_lower_aperture_can_cover_two_rows_but_requires_a_dark_stack(defect):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    reader.state, reader.sim_red_pending = 'red', True
    reader.seen_t = reader.last_t = 0.
    reader.sim_red_heads = (0., ((291.5, 209.), (320., 209.)))
    image = np.full((480, 640, 3), 26, np.uint8)
    for x in (291, 319):
        image[210, x:x+2] = (0, 119, 145)
        image[213:215, x] = (164, 252, 204)
        image[214, x+1] = (170, 252, 209)
        image[215, x:x+2] = (15, 113, 159)
    if defect == 'offset_divider':
        image[210, 291] = (63, 108, 135)
    if defect == 'cap':
        image[207, 319] = (113, 210, 230)
    if defect in ('amber', 'dim', 'red'):
        image[211 if defect != 'red' else 209, 319] = {
            'amber': (15, 226, 255), 'dim': (0, 97, 135), 'red': (20, 20, 255)}[defect]
    if defect in ('partial', 'no_foot', 'no_divider'):
        image[{'partial': 213, 'no_foot': 215, 'no_divider': 210}[defect], 319:321] = 26
    if defect == 'shift':
        image = np.roll(image, 6, axis=1)
    for i in range(1, 6 if defect == 'missing' else 11):
        current = image*0 if defect == 'missing' and i == 3 else image
        signal = reader.update(current, [], .18*i)
        good = defect in ('clear', 'offset_divider', 'cap') and i >= 4
        assert (signal.state == 'green') == good
        if good:
            assert signal.raw_state == 'green' and signal.observation_age_s == 0.


@pytest.mark.parametrize('height', [7, 8, 9])
@pytest.mark.parametrize('side', [(0, 125, 158), (57, 114, 146)])
def test_isolated_amber_centre_with_dark_upper_and_lower_slots_is_still_a_lamp(height, side):
    image = np.full((480, 640, 3), 25, np.uint8)
    image[200+height//2-1:200+height//2+2, 303:305] = (0, 125, 158)
    image[200+height//2-1:200+height//2+2, 303] = side
    lamp = light((302, 200, 307, 200+height), .33)
    signal = TrafficLightRecognizer(profile(None), 640, 480).update(image, [lamp], 0.)
    assert signal.raw_state == 'yellow'


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('x', [205, 288])
def test_previous_unresolved_blob_cannot_replace_the_range_of_the_confirmed_pair(path, x):
    cfg = profile(path)
    reader, tracker = TrafficLightRecognizer(cfg, 640, 480), VisualApproach()
    image, lane, _ = _approach_fixture()
    image.fill(27)
    image[204:213, x:x+3] = (30, 181, 229)
    first = reader.update(image, [light((x-3, 199, x+7, 218))], 0., fx=CAM.fx)
    assert first.raw_state == 'yellow' and first.light_distance_m < 15.
    lamp = light((286., 207., 290., 217.), .84)
    for i in range(1, 5):
        current = dim_pair('red')
        signal = reader.update(current, [lamp], .16*i, fx=CAM.fx)
        tracker.update(current, CAM, lane, signal, .16*i, 2.7, True, False)
    assert signal.state == signal.raw_state == 'red'
    assert signal.light_distance_m > 25.
    assert tracker.current and tracker.current.approach
    signal.stop = tracker.current
    assert AdvisoryFSM(cfg).update(ok_road(), [], .64, True, signal, 2.7,
                                   corridor_verified=True).state == 'SLOW'


@pytest.mark.parametrize('width', [5, 6, 7])
@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (10, 175, 221), (225, 225, 225)])
def test_bright_background_outside_a_narrow_dark_support_is_not_a_start_veto(width, mirror, lens):
    image = np.full((480, 640, 3), 105, np.uint8)
    y, x = 190, 348
    patch = image[y:y+18, x-2:x+width+2]
    patch[:, 2:-2] = 24
    patch[:, 2] = 92
    patch[:2, -4] = (82, 142, 141)
    patch[6:14, 1] = (82, 142, 161)
    patch[8:12, 2] = (160, 171, 187)
    if lens is not None:
        patch[9, 2+width//2] = lens
    if mirror:
        patch[:] = patch[:, ::-1].copy()
    ob = light((x, y, x+width, y+18), .28)
    assert classify_lamp(image, ob.box)[0] == 'yellow'
    cfg = profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    sample = reader.update(image, [ob], 0.)
    assert sample.raw_state == ('yellow' if lens else 'none')
    for i in range(5):
        if i:
            sample = reader.update(image, [], i*.15)
        advice = fsm.update(ok_road(), [], i*.15, True, sample, 0., corridor_verified=True)
        assert advice.state == ('WAIT' if lens else 'CRUISE')


@pytest.mark.parametrize('interval', [.08, .18, .34])
@pytest.mark.parametrize('stop', [RED, YELLOW])
@pytest.mark.parametrize('defect', ['clear', 'other', 'missing', 'stale'])
def test_one_stop_candidate_breaks_the_old_green_vote_at_any_camera_rate(interval, stop, defect):
    cfg = profile(None)
    image, box = housing(GREEN)
    reader, fsm = TrafficLightRecognizer(cfg, 1280, 720), AdvisoryFSM(cfg)
    for i in range(7):
        reader.update(image, [light(box)], i*interval)
    candidate = reader.update(housing(stop)[0], [light(box)], 7*interval)
    assert fsm.update(ok_road(), [], 7*interval, True, candidate, 0.).state == 'WAIT'
    if defect == 'other':
        image, box = housing(GREEN, at=(690, 150))
    for i in range(8, 13):
        detected = light(box)
        if i == 10 and defect == 'stale':
            detected.observation_age_s = .15
        boxes = [] if i == 10 and defect == 'missing' else [detected]
        signal = reader.update(image, boxes, i*interval)
        advice = fsm.update(ok_road(), [], i*interval, True, signal, 0.)
        released = defect == 'clear' and i >= 11
        assert (signal.state == signal.raw_state == 'green' and signal.observation_age_s == 0.) == released
        assert advice.state == ('CRUISE' if released else 'WAIT')
