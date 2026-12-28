"""Paired lower slots require two real current samples per housing."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import _narrow_phase_change, _red_faces
from ruralav.perception.lamp_surface import separated_yellow_rims, side_paint_without_red
from ruralav.types import TrafficLamp


def _tiny_red_to_green_pair(*, faults=()):
    from ruralav.perception.traffic_light import _registered_disc_pair

    old = np.zeros((40, 80, 3), np.uint8)
    now = old.copy()
    faces = []
    cores = []
    for x in (20, 50):
        y = 10
        crop = old[y-1:y+7, x-2:x+2]
        crop[0, 1:3] = (30, 55, 250)
        crop[1, 1:3] = (30, 55, 250)
        crop[2, 1:3] = (45, 145, 200)
        crop[5, 1:3] = (45, 145, 200)
        before = crop.copy()
        current = now[y-1:y+7, x-2:x+2]
        current[2, 1:3] = (45, 145, 200)
        current[5, 1:3] = (45, 145, 200)
        current[6, 1:3] = (150, 245, 180)
        current[7, 1:3] = (70, 100, 135)
        faces.append((x+.5, y+.5, before))
        cores.append((x+.5, y+5.5))
    if 'one_lens' in faults:
        now[15, 50] = 0
    if 'yellow_middle' in faults:
        now[12, 20] = (20, 238, 230)
    if 'red_still_lit' in faults:
        now[10, 20] = (25, 45, 250)
    if 'housing_changed' in faults:
        now[9, 18] = (150, 180, 230)
    return _registered_disc_pair(now, faces, cores)


@pytest.mark.parametrize('faults,expected', [
    ((), True), (('one_lens',), False), (('yellow_middle',), False),
    (('red_still_lit',), False), (('housing_changed',), False),
])
def test_registered_tiny_pair_requires_both_fixed_lamps_to_switch(faults, expected):
    assert _tiny_red_to_green_pair(faults=faults) is expected


def _rim_exposures():
    old = np.full((480, 640, 3), 55, np.uint8)
    now = old.copy()
    for x in (304, 334):
        before = old[199:207, x-1:x+1]
        before[0] = (60, 145, 195)
        before[1] = ((60, 125, 200), (110, 175, 252))
        before[2] = before[5] = (18, 158, 189)
        before[2, 0] = (4, 212, 244)
        before[3:5, 0] = (42, 115, 138)
        before[3:5, 1] = (74, 86, 93)
        before[6] = (55, 80, 83)
        face = now[199:207, x-1:x+1]
        face[:] = before
        face[:2] = (63, 89, 104)
        face[4, 0] = (46, 124, 158)
        face[6] = ((124, 188, 176), (180, 250, 205))
        face[7] = (87, 140, 155)
    return old, now


@pytest.mark.parametrize('x', [304, 334])
@pytest.mark.parametrize('fault', ['clear', 'middle', 'centre', 'flashed', 'changed', 'no_rim', 'upper',
                                   'missing', 'weak', 'glare', 'isolated', 'dim_green', 'dim_blue', 'moved'])
def test_static_warm_rim_needs_two_current_green_lenses(x, fault):
    from ruralav.perception.traffic_light import _registered_disc_pair

    old, now = _rim_exposures()
    if fault == 'clear':
        other = 334 if x == 304 else 304
        now[203, other-1] = old[203, other-1]
    elif fault == 'middle':
        now[202, x] = (35, 245, 250)
    elif fault == 'centre':
        old[203, x] = now[203, x] = (46, 124, 158)
    elif fault == 'flashed':
        old[203, x-1] = (42, 106, 138)
    elif fault == 'changed':
        old[203, x-1] = (42, 115, 132)
    elif fault == 'no_rim':
        old[202, x-1] = now[202, x-1] = (110, 115, 138)
    elif fault == 'upper':
        now[200, x] = (60, 80, 244)
    elif fault == 'missing':
        now[205, x] = old[205, x]
    elif fault == 'weak':
        now[205, x] = (180, 250, 221)
    elif fault == 'glare':
        now[205, x] = 250
    elif fault == 'isolated':
        now[205, x-1] = (124, 188, 184)
    elif fault == 'dim_green':
        old[205, x-1, 1] = 104
    elif fault == 'dim_blue':
        now[205, x-1, 0] = 114
    elif fault == 'moved':
        now[203, x+1] = 100
    faces = _red_faces(old, [(304.5, 200.5), (334.5, 200.5)])
    assert _registered_disc_pair(now, faces, [(304.5, 205.5), (334.5, 205.5)]) == (fault == 'clear')


@pytest.mark.parametrize('fault', ['clear', 'stale', 'duplicate', 'turn', 'conflict', 'interrupted'])
def test_static_warm_rim_requires_four_fresh_matching_exposures(fault):
    from ruralav.perception.traffic_light import TrafficLightRecognizer
    from test_traffic_light import light

    old, now = _rim_exposures()
    reader = TrafficLightRecognizer({}, 640, 480)
    boxes = [light((x-2, 198, x+3, 208)) for x in (304, 334)]
    for i in range(4):
        signal = reader.update(old, boxes, .2*i)
    assert signal.state == 'red' and reader.sim_red_pending
    for i in range(4):
        stamp = .8 + .2*i
        image, boxes = now.copy(), []
        if fault == 'stale':
            stamp += 2.5
        elif fault == 'duplicate':
            stamp = .8
        elif fault == 'conflict':
            image[200:203, 318:321] = (12, 24, 247)
            boxes.append(light((317, 199, 322, 208), .9))
        elif fault == 'interrupted' and i == 2:
            image[205, 334] = 55
        signal = reader.update(image, boxes, stamp, 20. if fault == 'turn' else 0.)
        if i == 3 and fault == 'clear':
            assert signal.state == signal.raw_state == 'green'
            assert signal.green_pair_frames == 4 and signal.observation_age_s == 0.
        else:
            assert signal.state != 'green' and reader.sim_red_pending


def _sampled_lower_pair(*, mirror=False, wide_upper=False):
    from test_traffic_light import light

    old = np.full((480, 640, 3), 65, np.uint8)
    now = old.copy()
    boxes = []
    for x in (302, 336):
        boxes.append(light((x-2, 189, x+2, 200), .47))
        upper = old[190:199, x-1:x+1]
        upper[2] = upper[5] = (22, 165, 190)
        if x == 302:
            upper[5, 1] = (18, 216, 242)  # Stationary yellow divider.
        lower = now[190:199, x-1:x+1]
        lower[:] = upper
        upper[:2] = (80, 174, 252)
        if x == 302:
            upper[0, 1] = (85, 172, 242)
        elif not wide_upper:
            upper[:2, 0] = 65
        # Both lower apertures light over two rows. Only one row survives
        # the strict green mask. On the right just one column survives.
        cols = slice(0 if x == 302 else 1, 2)
        lower[6, cols] = (128, 198, 172)
        lower[7, cols] = (171, 253, 205)
        lower[8] = (169, 195, 195)
        if x == 336:
            lower[7, 0] = (101, 232, 230)
    if mirror:
        old, now = old[:, ::-1].copy(), now[:, ::-1].copy()
        for ob in boxes:
            x1, y1, x2, y2 = ob.box
            ob.box = 640-x2, y1, 640-x1, y2
    return old, now, boxes


def _stopped_at_sampled_pair(old, boxes):
    from ruralav.perception.traffic_light import TrafficLightRecognizer

    reader = TrafficLightRecognizer({}, 640, 480)
    for i in range(4):
        signal = reader.update(old, boxes, .2*i)
    assert signal.state == 'red' and reader.sim_red_pending
    assert len(reader.red_faces) == 2
    return reader


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('wide_upper', [False, True])
@pytest.mark.parametrize('fault', ['clear', 'middle', 'removed_divider'])
def test_registered_lower_pair_rejects_a_new_amber_beside_a_fixed_rim(mirror, wide_upper, fault):
    old, now, boxes = _sampled_lower_pair(mirror=mirror, wide_upper=wide_upper)
    reader = _stopped_at_sampled_pair(old, boxes)
    x = 640-1-302 if mirror else 302
    if fault == 'middle':
        # Two disconnected warm pixels previously escaped the ordinary
        # upper-slot check, although a single one vetoed the same pair.
        now[193, x] = (60, 238, 252)
    elif fault == 'removed_divider':
        now[195, x] = 65
    for i in range(4):
        signal = reader.update(now, boxes, .8+.2*i)
        if fault == 'clear' and i == 3:
            assert signal.state == signal.raw_state == 'green'
            assert signal.green_pair_frames == 4 and signal.observation_age_s == 0.
        else:
            assert signal.state != 'green' and reader.sim_red_pending
        if fault != 'clear':
            assert not reader.pair_votes and signal.green_pair_frames == 0


@pytest.mark.parametrize('fault', ['middle', 'other_middle', 'adjacent_red', 'red', 'moved', 'halo',
                                   'weak', 'missing', 'stale', 'flow', 'wiper', 'occluded', 'short',
                                   'conflict', 'turn', 'duplicate', 'expired'])
def test_registered_lower_pair_discards_interrupted_votes(fault):
    from test_traffic_light import light

    old, now, boxes = _sampled_lower_pair()
    reader = _stopped_at_sampled_pair(old, boxes)
    for i in range(2):
        reader.update(now, boxes, .8+.2*i)
    assert len(reader.pair_votes) == 2
    changed, signals = now.copy(), boxes[:]
    signals[1] = light(boxes[1].box, boxes[1].score)
    if fault == 'middle':
        changed[193, 302] = (60, 238, 252)
    elif fault == 'other_middle':
        changed[194, 336] = (60, 238, 252)
    elif fault == 'adjacent_red':
        changed[194, 335] = (41, 95, 249)
    elif fault == 'red':
        changed[191, 302] = old[191, 302]
    elif fault == 'moved':
        changed = np.roll(changed, 1, axis=1)
    elif fault == 'halo':
        changed[196, 336] = old[196, 336]
    elif fault == 'weak':
        changed[197, 336] = (171, 239, 205)
    elif fault == 'missing':
        signals.pop()
    elif fault == 'stale':
        signals[1].observation_age_s = .1
    elif fault == 'flow':
        signals[1].detection_source = 'optical_flow'
    elif fault == 'wiper':
        signals[1].wiper_overlap = True
    elif fault == 'occluded':
        signals[1].wiper_contact_occluded = True
    elif fault == 'short':
        signals[1].box = (334., 189., 338., 196.)
    elif fault == 'conflict':
        changed[191:195, 318:321] = (28, 43, 250)
        signals.append(light((317, 189, 322, 200)))
    stamp = {'duplicate': 1., 'expired': 3.}.get(fault, 1.2)
    signal = reader.update(changed, signals, stamp, 18. if fault == 'turn' else 0.)
    assert signal.state != 'green' and reader.sim_red_pending and not reader.pair_votes
    for i in range(4):
        signal = reader.update(now, boxes, stamp+.2*(i+1))
        if fault == 'expired' or i < 3:
            assert signal.state != 'green' and reader.sim_red_pending
        else:
            assert signal.state == 'green' and signal.green_pair_frames == 4


@pytest.mark.parametrize('fault', ['middle', 'other_middle', 'upper', 'missing', 'stale', 'flow', 'wiper', 'halo'])
@pytest.mark.parametrize('duration,interval', [(2, .08), (22, .2)])
def test_registered_lower_pair_cannot_reacquire_through_conflict(fault, duration, interval):
    from ruralav.planning.advisory import pending_start_signal
    from test_traffic_light import light

    old, now, boxes = _sampled_lower_pair()
    reader = _stopped_at_sampled_pair(old, boxes)
    for i in range(4):
        signal = reader.update(now, boxes, .8+.2*i)
    assert signal.state == 'green' and signal.green_pair_frames == 4
    changed, damaged = now.copy(), [boxes[0], light(boxes[1].box, boxes[1].score)]
    if fault == 'middle':
        changed[193, 302] = (60, 238, 252)
    elif fault == 'other_middle':
        changed[194, 336] = (60, 238, 252)
    elif fault == 'upper':
        changed[191, 302] = old[191, 302]
    elif fault == 'missing':
        damaged.pop()
    elif fault == 'stale':
        damaged[1].observation_age_s = .1
    elif fault == 'flow':
        damaged[1].detection_source = 'optical_flow'
    elif fault == 'wiper':
        damaged[1].wiper_overlap = True
    elif fault == 'halo':
        changed[196, 336] = 65
    # The short interruption stays inside the ordinary colour window.
    # The long one outlives both the 0.6 s and 4 s position memories.
    for i in range(1, duration+1):
        signal = reader.update(changed, damaged, 1.4+interval*i)
        assert pending_start_signal(signal, True, stopped=True)
        assert not reader.pair_votes and signal.green_pair_frames == 0
    if duration*interval > 4.:
        assert reader.green_reference is None
    for i in range(1, 5):
        signal = reader.update(now, boxes, 1.4+interval*(duration+i))
        assert pending_start_signal(signal, True, stopped=True) == (i < 4)
        if i == 4:
            assert signal.state == signal.raw_state == 'green'
            assert signal.green_pair_frames == 4 and signal.observation_age_s == 0.


@pytest.mark.parametrize('switch', ['moved', 'reset', 'next_red'])
def test_registered_lower_pair_new_scene_uses_only_current_lamps(switch):
    from test_traffic_light import light

    old, now, boxes = _sampled_lower_pair()
    reader = _stopped_at_sampled_pair(old, boxes)
    for i in range(4):
        signal = reader.update(now, boxes, .8+.2*i)
    assert signal.state == 'green' and signal.green_pair_frames == 4
    changed = now.copy()
    changed[193, 302] = (60, 238, 252)
    for i in range(1, 8):
        reader.update(changed, boxes, 1.4+.2*i)
    if switch == 'reset':
        reader.reset()
    elif switch == 'moved':
        now = np.roll(now, 16, axis=1)
        boxes = [light((x+16, y, right+16, bottom)) for x, y, right, bottom in (ob.box for ob in boxes)]
    else:
        for i in range(4):
            signal = reader.update(old, boxes, 3.+.2*i)
        assert signal.state == 'red' and reader.sim_red_pending
    stamp = 3.8 if switch == 'next_red' else 3.
    for i in range(4):
        signal = reader.update(now, boxes, stamp+.2*i)
        assert (signal.state == signal.raw_state == 'green' and signal.observation_age_s == 0.) == (i == 3)
    assert signal.green_pair_frames == 4 and not reader.sim_red_pending


@pytest.mark.parametrize('change', ['wider', 'narrower', 'taller', 'shift', 'gap', 'turn', 'duplicate'])
@pytest.mark.parametrize('released', [False, True])
def test_registered_middle_conflict_cannot_hide_behind_a_different_lower_blob(change, released):
    from ruralav.planning.advisory import pending_start_signal

    old, now, boxes = _sampled_lower_pair()
    reader = _stopped_at_sampled_pair(old, boxes)
    stamp = .6
    if released:
        for i in range(4):
            stamp = .8+.2*i
            signal = reader.update(now, boxes, stamp)
        assert signal.green_pair_frames == 4
    changed = now.copy()
    changed[193, 302] = (60, 238, 252)
    if change == 'wider':
        changed[197, 335] = changed[197, 336]
    elif change == 'narrower':
        changed[197, 301] = 65
    elif change == 'taller':
        changed[196, 301:303] = changed[197, 301:303]
    elif change == 'shift':
        changed = np.roll(changed, 1, axis=1)
    elif change == 'gap':
        stamp += .55
    elif change == 'duplicate':
        stamp = reader.last_t
        signal = reader.update(changed, boxes, stamp)
        assert pending_start_signal(signal, True, stopped=True)
    for i in range(1, 15):
        yaw = 20. if change == 'turn' and i == 1 else 0.
        signal = reader.update(changed, boxes, stamp+.08*i, yaw)
        assert pending_start_signal(signal, True, stopped=True)
        assert not signal.green_pair_frames


@pytest.mark.parametrize('offset', [6, 16, -15])
def test_registered_lower_pair_cannot_donate_green_votes_to_another_scene(offset):
    from ruralav.planning.advisory import pending_start_signal
    from test_traffic_light import light

    old, now, boxes = _sampled_lower_pair()
    reader = _stopped_at_sampled_pair(old, boxes)
    for i in range(4):
        signal = reader.update(now, boxes, .8+.2*i)
    assert signal.green_pair_frames == 4
    shifted = np.roll(now, offset, axis=1)
    other = [light((x+offset, y, right+offset, bottom)) for x, y, right, bottom in (ob.box for ob in boxes)]
    for i in range(1, 5):
        signal = reader.update(shifted, other, 1.4+.08*i)
        assert pending_start_signal(signal, True, stopped=True) == (i < 4)
    assert signal.green_pair_frames == 4


@pytest.mark.parametrize('wait', [0, 28])
@pytest.mark.parametrize('top', [127, 182])
def test_registered_pair_does_not_latch_onto_a_different_horizontal_head(wait, top):
    from ruralav.planning.advisory import pending_start_signal
    from test_traffic_light import GREEN, housing, light

    old, now, boxes = _sampled_lower_pair()
    reader = _stopped_at_sampled_pair(old, boxes)
    for i in range(4):
        signal = reader.update(now, boxes, .8+.2*i)
    assert signal.green_pair_frames == 4
    for i in range(1, wait+1):
        reader.update(np.zeros_like(now), [], 1.4+.2*i)
    # A single resolved horizontal head can span both previous positions.
    image, box = housing(GREEN, at=(275, top))
    image = image[:480, :640].copy()
    for i in range(1, 5):
        signal = reader.update(image, [light(box)], 1.4+.2*wait+.08*i)
        assert pending_start_signal(signal, True, stopped=True) == (i < 4)
    assert signal.green_pair_frames == 0


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('fault', ['clear', 'bright', 'no_panel', 'red', 'dark', 'compact',
                                   'strong', 'round', 'white', 'unpaired', 'single_ink'])
def test_arrow_spanning_a_mixed_print_requires_both_surfaces(mirror, fault):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((120, 200, 3), (15, 10, 104), np.uint8)
    hsv[41:60, 88:92] = (8, 118, 180)
    hsv[41:60, 92:95] = (16, 113, 182)
    hsv[45:49, 88] = (9, 179, 177)
    hsv[41:60, 96:103] = (17, 102, 186)
    lamp = TrafficLamp((88, 41, 95, 60), .21, 'red', 'arrow_up', True, 23.)
    if fault == 'no_panel':
        hsv[41:60, 96:103] = 0
    elif fault == 'unpaired':
        hsv[45:49, 88] = (9, 118, 177)
    elif fault == 'single_ink':
        hsv[41:60, 92:95] = (8, 118, 180)
    elif fault == 'compact':
        lamp.size_px = 6.
    elif fault == 'round':
        lamp.shape = 'round'
    elif fault == 'strong':
        lamp.score = .81
    elif fault == 'white':
        hsv[46, 99] = (0, 0, 250)
    elif fault in ('bright', 'red', 'dark'):
        hsv[48, 91] = dict(bright=(10, 170, 250), red=(0, 190, 153), dark=(10, 18, 37))[fault]
    if mirror:
        hsv = hsv[:, ::-1]
        lamp.box = (105, 41, 112, 60)
    assert red_vertical_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (fault == 'clear')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('width', [3, 4])
@pytest.mark.parametrize('fault', ['clear', 'missing', 'gap', 'lit', 'strong', 'red', 'cap', 'rim',
                                   'bright', 'middle', 'broken', 'turn'])
def test_clipped_header_and_adjacent_unlit_strip(mirror, width, fault):
    import cv2
    from ruralav.perception.lamp_surface import adjacent_ink_strips

    hsv = np.full((200, 400, 3), (8, 25, 92), np.uint8)
    hsv[70:72, 95:98] = (114, 52, 90)
    hsv[73:81, 95:98] = (18, 115, 102)
    hsv[71:83, 99:103] = (18, 123, 179)
    first = TrafficLamp((95, 70, 95+width, 82), .28, 'yellow', 'unknown', True, 10.)
    other = TrafficLamp((99, 71, 103, 83), .26, 'off', 'unknown', True, 9.)
    if fault == 'gap':
        other.box = (101, 71, 105, 83)
    elif fault == 'lit':
        other.color = 'yellow'
    elif fault == 'strong':
        first.score = .46
    elif fault == 'turn':
        first.shape = 'arrow_up'
    elif fault == 'cap':
        hsv[70:72, 96] = (19, 83, 101)
    elif fault == 'rim':
        hsv[79, 98] = (18, 159, 223)
    elif fault == 'bright':
        hsv[78, 101] = (18, 160, 241)
    elif fault in ('red', 'middle', 'broken'):
        hsv[76, 96] = dict(red=(0, 160, 164), middle=(21, 96, 220), broken=(10, 22, 89))[fault]
    if mirror:
        hsv = hsv[:, ::-1]
        for lamp in (first, other):
            x, y, u, v = lamp.box
            lamp.box = (400-u, y, 400-x, v)
    lamps = [first] if fault == 'missing' else [first, other]
    assert adjacent_ink_strips(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), first, lamps) == (fault == 'clear')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('fault', ['stripe', 'red', 'white', 'dim', 'edge', 'weak', 'short',
                                   'missing', 'arrow', 'no_header', 'strong', 'crop'])
def test_dim_streak_has_no_resolved_diameter(mirror, fault):
    import cv2
    from ruralav.perception.lamp_surface import diffuse_amber_edge
    hsv = np.full((64, 96, 3), (0, 0, 50), np.uint8)
    panel = hsv[20:34, 42:48]
    panel[:2] = (125, 80, 95)
    panel[4:11, 1] = (20, 152, 130)
    panel[4:11, 2:4] = (20, 85, 145)
    lamp = TrafficLamp((42, 20, 48, 34), .24, 'yellow', 'unknown', True, 13.)
    if fault == 'no_header':
        panel[:2] = (0, 0, 90)
    elif fault == 'red':
        panel[6, 3] = (0, 145, 160)
    elif fault == 'white':
        panel[6, 3] = (0, 0, 225)
    elif fault == 'dim':
        panel[6, 3] = (20, 232, 132)
    elif fault == 'edge':
        panel[6, 5] = (20, 142, 130)
    elif fault == 'missing':
        panel[5, 2] = (0, 0, 80)
    elif fault == 'weak':
        panel[5, 1:4, 2] = 75
    elif fault == 'short':
        lamp.size_px = 5.
    elif fault == 'arrow':
        lamp.shape = 'arrow'
    elif fault == 'strong':
        lamp.score = .6
    elif fault == 'crop':
        hsv = hsv[:34]
    if mirror:
        hsv = hsv[:, ::-1]
        lamp.box = (48, 20, 54, 34)
    assert diffuse_amber_edge(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp) == (fault == 'stripe')
    assert lamp.color == 'yellow'


@pytest.mark.parametrize('fault', ['paint', 'bright', 'lens', 'red', 'no_edge', 'weak_ends', 'washed'])
def test_graphic_with_dark_seams_requires_matching_pigment_in_all_thirds(fault):
    from ruralav.perception.lamp_surface import _full_height_graphic

    hue = np.full((21, 10), 21, np.uint8)
    sat = np.full_like(hue, 132)
    val = np.full_like(hue, 184)
    val[:, 1] = 65
    for start in (0, 14):
        val[start:start+7, 2:5] = 166
        val[start, 5] = 166
    val[7:14, 2:-1] = 198
    if fault == 'bright':
        val[10, 6] = 240
    elif fault == 'lens':
        sat[10, 6] = 220
    elif fault == 'red':
        hue[10, 6] = 0
    elif fault == 'no_edge':
        val[7:14, 1] = 198
    elif fault == 'weak_ends':
        val[:7, 5:] = 151
    elif fault == 'washed':
        sat[7:10, 3:8] = 45
    assert _full_height_graphic(hue, sat, val) == (fault == 'paint')


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("fault", ["clear", "weak_red", "no_history", "missing", "opposite", "amber",
                                   "wrong_row", "drift", "glare", "no_separator", "old_green"])
def test_only_measured_dark_to_bright_changes(mirror, horizontal, fault):
    old = np.full((480, 640, 3), 48, np.uint8)
    previous = [(310., 201.5), (334.5, 201.)]
    for x in (310, 334):
        old[202:205:2, x-1:x+1] = (5, 210, 245)
    now = old.copy()
    old[201, 309:311] = old[200:202, 334] = (85, 169, 255)
    now[205:207, 310] = (170, 255, 213)
    cores = [(310.5, 206.)]
    if horizontal:
        now[205, 334:336] = (175, 255, 216)
        cores.append((335., 205.5))
    else:
        now[205:207, 334] = (175, 255, 216)
        cores.append((334.5, 206.))
    if fault == "weak_red":
        old[201, 309] = 55
    elif fault == "old_green":
        old[205, 310] = (175, 255, 216)
    elif fault == "missing":
        now[205, 334] = 48
    elif fault == "opposite":
        now[201, 310] = (22, 44, 252)
    elif fault == "amber":
        now[203, 334] = (5, 205, 245)
    elif fault == "wrong_row":
        cores[0] = (310.5, 208.)
    elif fault == "glare":
        now[203, 310] = 231
    elif fault == "no_separator":
        now[202, 334] = 48
    elif fault == "drift":
        now = np.roll(now, 2, axis=1)
    if mirror:
        old, now = old[:, ::-1].copy(), now[:, ::-1].copy()
        previous, cores = ([(640-x, y) for x, y in group] for group in (previous, cores))
    faces = () if fault == "no_history" else _red_faces(old, previous)
    assert _narrow_phase_change(now, faces, cores) == (fault == "clear")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", ["clear", "core", "dim", "padding", "point", "disc", "central", "gap"])
def test_side_strip_cannot_hide_a_signal(mirror, fault):
    img = np.full((480, 640, 3), 105, np.uint8)
    left = 390 if not mirror else 235
    img[193:203, left+2] = (7, 198, 235)
    box = (left, 193, left+5, 203)
    lamp = TrafficLamp(box, .36, "red", "unknown", True, 1.)
    pair = [(307., 202.), (332., 202.)]
    if fault == "central":
        pair = [(279., 202.), (304., 202.)] if mirror else [(335., 202.), (360., 202.)]
    elif fault == "core":
        img[195, left+1] = (12, 25, 255)
    elif fault == "dim":
        img[195, left+1] = (19, 22, 106)
    elif fault == "padding":
        img[192, left-1] = (0, 0, 244)
    elif fault == "point":
        img[195, left+1] = 255
    elif fault == "disc":
        lamp.shape = "round"
    elif fault == "gap":
        img[198, left+2] = 105
    assert bool(side_paint_without_red(img, lamp, pair)) == (fault == "clear")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", ["clear", "red", "yellow", "white", "green", "round", "strong",
                                   "single", "merged", "wide", "tilted", "edge"])
def test_disconnected_rims_are_not_a_lamp_diameter(mirror, fault):
    image = np.full((480, 640, 3), 62, np.uint8)
    lamp = TrafficLamp((300, 200, 304, 207), .21, "yellow", "unknown", True, 6.)
    image[[201, 202, 204, 205], 301] = (21, 212, 243)
    image[[201, 204], 302] = (92, 209, 235)
    if fault in ("red", "yellow", "white", "green"):
        image[203, 301] = {"red": (23, 42, 241), "yellow": (4, 191, 246),
                           "white": (248,)*3, "green": (121, 246, 143)}[fault]
    elif fault == "round":
        lamp.shape = "round"
    elif fault == "strong":
        lamp.score = .42
    elif fault == "single":
        image[204:206] = 60
    elif fault == "merged":
        image[203, 302] = (13, 206, 237)
    elif fault == "wide":
        image[201, 300:304] = (5, 209, 239)
    elif fault == "tilted":
        image[204:] = np.roll(image[204:], 2, axis=1)
    elif fault == "edge":
        lamp.box = (0, 20, 4, 27)
    if mirror:
        image = image[:, ::-1].copy()
        x, y, u, v = lamp.box
        lamp.box = 640-u, y, 640-x, v
    assert separated_yellow_rims(image, lamp) == (fault == "clear")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("step", [4, 5])
@pytest.mark.parametrize("fault", ["ok", "off", "single", "missing_red", "previous_lower",
                                   "turn", "glare", "red", "amber", "drift", "base", "unpaired"])
def test_two_lower_apertures_after_braking(mirror, step, fault):
    from ruralav.perception.traffic_light import _staggered_apertures

    old = np.full((480, 640, 3), 60, np.uint8)
    now = old.copy()
    faces = [(305.5, 202.), (332., 202.)]
    y = 202+step
    cores = [(305.5, y), (333., y)]
    paint, red, green = (7, 210, 240), (84, 166, 253), (171, 255, 205)
    old[201:203, 305] = old[201, 331] = old[202, 332] = red
    old[203:206:2, 305] = old[203:206:2, 331:333] = paint
    for col in (305, 332):
        now[y-4, col-1] = now[y-2, col] = now[y+1, col] = paint
        now[y-1:y+1, col] = green
    now[y-1:y+1, 333] = green
    if fault == "off":
        now[y, 305] = 47
    elif fault == "single":
        now[y, 333] = 70
    elif fault == "missing_red":
        old[201, 331] = 70
    elif fault == "previous_lower":
        old[206, 332] = green
    elif fault == "turn":
        cores[1] = (333., y+1)
    elif fault == "glare":
        now[y-5, 332] = 240
    elif fault == "red":
        now[y-5, 306] = (40, 51, 197)
    elif fault == "amber":
        now[y-3, 333] = (10, 207, 248)
    elif fault == "drift":
        now = np.roll(now, 2, axis=1)
    elif fault == "base":
        now[y+1, 332] = 55
    elif fault == "unpaired":
        cores.pop()
    if mirror:
        old, now = old[:, ::-1].copy(), now[:, ::-1].copy()
        faces, cores = ([(640-x, y) for x, y in group] for group in (faces, cores))
    assert bool(_staggered_apertures(now, _red_faces(old, faces), cores)) == (fault == "ok")


@pytest.mark.parametrize("case", ["stroke", "light", "warm", "red", "isolated",
                                   "broad", "extra", "center", "unverified"])
def test_diagonal_pigment_requires_surrounding_ink(case):
    from ruralav.perception.lamp_surface import _dim_aperture

    hue, sat, value = (
        np.full((33, 13), level, np.uint8) for level in (10, 100, 181))
    rows, cols = [16, 17, 18], [6, 7, 7]
    sat[rows, cols], value[rows, cols] = 218, 175
    if case == "light":
        value[rows, cols] = 240
    elif case == "warm":
        hue[rows, cols] = 22
    elif case == "red":
        hue[rows, cols] = 1
    elif case == "isolated":
        value[14:20, 4:9] = 45
        value[rows, cols] = 175
    elif case == "broad":
        sat[16, 7] = 220
    elif case == "extra":
        value[13, 5] = 230
    elif case == "center":
        sat[17, 6], sat[16, 6] = 218, 100
        sat[19, 7] = 218
    assert bool(_dim_aperture(hue, sat, value, mixed=case != "unverified")) == (case != "stroke")


@pytest.mark.parametrize("fault", ["ok", "old", "weak", "lost", "glint", "shift",
                                   "amber", "green", "middle", "unpaired"])
@pytest.mark.parametrize("mirror", [False, True])
def test_shaded_housing_needs_both_upper_lenses_now(mirror, fault):
    from ruralav.perception.traffic_light import _red_cores_persist

    img = np.full((480, 640, 3), 52, np.uint8)
    img[201, 306:308] = img[201:203, 330] = (96, 170, 252)
    img[201:207, 329] = (0, 207, 242)
    previous = img.copy()
    heads = [(307., 201.5), (330.5, 202.)]
    if fault == 'old':
        previous[201, 307] = 50
    elif fault == 'weak':
        img[201, 307] = (98, 180, 230)
    elif fault == 'lost':
        img[202, 330] = 52
    elif fault == 'glint':
        img[201, 306] = (3, 170, 252)
    elif fault == 'shift':
        img = np.roll(img, 1, axis=0)
    elif fault == 'amber':
        img[203, 330] = (20, 215, 250)
    elif fault == 'green':
        img[205, 330] = (148, 253, 200)
    elif fault == 'middle':
        img[203, 306:308] = 155
    if mirror:
        img = img[:, ::-1].copy()
        previous = previous[:, ::-1].copy()
        heads = [(640-x, y) for x, y in heads]
    faces = _red_faces(previous, heads)
    assert _red_cores_persist(img, faces, heads[:1] if fault == 'unpaired' else heads) == (fault == 'ok')


@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("fault", ["ok", "green_missing", "upper", "middle", "extra", "red", "arrow",
                                   "round", "dim", "separate", "unseen", "moved", "stale", "previous_red",
                                   "interrupted", "weak", "no_border", "no_right"])
def test_enclosing_detection_needs_one_lens_and_two_current_heads(mirror, fault):
    from ruralav.perception.traffic_light import _associate_enclosing_box

    img = np.full((480, 640, 3), 60, np.uint8)
    paint = (12, 208, 245)
    img[201:208, 330] = img[202:205, 332] = paint
    img[205:208:2, 331:333] = paint
    img[206, 331:333] = (159, 255, 211)
    loose = TrafficLamp((329, 199, 335, 214), .21, "yellow", "unknown", True, 19.)
    left = TrafficLamp((304, 199, 308, 208), .33, "green", "round", True, 2.)
    right = TrafficLamp((330, 200, 334, 209), 0., "green", "round", True, 2.)
    paired = [(306., 206.5), (332., 206.5)]
    if fault == "green_missing":
        img[206, 331] = 60
    elif fault == "upper":
        img[201, 331] = (60, 118, 238)
    elif fault == "middle":
        img[203, 331] = (0, 191, 244)
    elif fault == "extra":
        img[211, 332] = (12, 207, 240)
    elif fault == "red":
        loose.color = "red"
    elif fault in ("arrow", "round"):
        loose.shape = fault
    elif fault == "dim":
        img[203, 331] = (5, 94, 139)
    elif fault == "separate":
        loose.box = (322, 199, 328, 214)
    elif fault == "weak":
        left.score = 0.
    elif fault == "no_border":
        img[204, 330] = 60
    elif fault == "no_right":
        right.score = .45
    lit = [loose, left, right]
    if mirror:
        img = img[:, ::-1].copy()
        paired = [(640-x, y) for x, y in paired]
        for l in lit:
            x, y, u, v = l.box
            l.box = (640-u, y, 640-x, v)
    old = [(x+3 if fault == "moved" else x, y) for x, y in paired]
    votes = [] if fault == "unseen" else [(1., "red" if fault == "previous_red" else "green", old)]
    _associate_enclosing_box(img, lit, paired, votes, 1.1 if fault == "interrupted" else 1.,
                             1.5 if fault == "stale" else 1.2)
    assert loose.relevant == (fault != "ok")
    assert left.relevant and right.relevant
    assert len(lit) == (2 if fault == "ok" else 3)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["ink", "dim", "red", "bright", "white", "rim", "strong",
                                  "off", "short", "slot", "central", "small", "monochrome"])
def test_side_print_excludes_only_dull_full_height_pigment(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import diffuse_side_print

    hsv = np.full((480, 640, 3), (0, 0, 120), np.uint8)
    x = 305 if case == "central" else 98
    lamp = TrafficLamp((x, 195, x+8, 212), .4, "red", "round", True, 21.)
    hsv[195:212, x:x+8] = (9, 106, 175)
    if case != "monochrome":
        hsv[195:212, x+4:x+8] = (15, 90, 170)
    if case in ("dim", "red", "white", "bright", "slot"):
        hsv[199, x+3] = {"dim": (0, 250, 110), "red": (0, 205, 244),
                         "white": (0, 0, 240), "bright": (12, 130, 225), "slot": (1, 0, 25)}[case]
    elif case == "rim":
        hsv[194, x+2] = (2, 238, 150)
    elif case == "strong":
        lamp.score = .81
    elif case == "off":
        lamp.color = "off"
    elif case == "short":
        lamp.box = (x, 195, x+8, 204)
    elif case == "small":
        lamp.size_px = 4.
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if mirror:
        image = image[:, ::-1].copy()
        left, top, right, bottom = lamp.box
        lamp.box = 640-right, top, 640-left, bottom
    assert diffuse_side_print(image, lamp) == (case == "ink")


@pytest.mark.parametrize("case", ["print", "dark", "light", "spot", "other", "bright",
                                  "strong", "single_band", "round", "forward"])
def test_cool_print_requires_both_warm_bands(case):
    import cv2
    from ruralav.perception.lamp_surface import diffuse_side_print

    hsv = np.full((480, 640, 3), (0, 0, 105), np.uint8)
    x = 319 if case == "forward" else 198
    lamp = TrafficLamp((x, 198, x+7, 219), .21, "yellow", "arrow_up", True, 15.)
    hsv[198:219, x:x+7] = (18, 105, 185)
    hsv[205:212, x:x+7] = (106, 31, 152)
    if case == "single_band":
        hsv[212:219] = (0, 0, 100)
    elif case == "strong":
        lamp.score = .54
    elif case == "round":
        lamp.shape = "round"
    elif case == "other":
        lamp.color = "green"
    elif case != "print" and case != "forward":
        hsv[209, x+3] = {"dark": (90, 0, 62), "light": (0, 0, 231),
                         "spot": (16, 190, 158), "bright": (18, 114, 244)}[case]
    assert diffuse_side_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp) == (case == "print")


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'no_neighbour', 'different_height', 'dim_lens',
                                  'bright_lens', 'round', 'high_confidence', 'other_lit'])
def test_paired_printed_amber_preserves_lamp_evidence(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import paired_printed_amber

    hsv = np.full((480, 640, 3), (0, 0, 110), np.uint8)
    x, y, w, h = 328, 180, 13, 32
    hsv[y:y+h, x:x+7] = (8, 138, 185)
    hsv[y:y+h, x+7:x+w] = (21, 105, 175)
    side_y = y+5 if case == 'different_height' else y
    other = TrafficLamp((x+18, side_y, x+29, side_y+h), .4, 'off', 'unknown', True, 0.)
    hsv[side_y:side_y+h, x+18:x+29] = (23, 130, 190)
    lamp = TrafficLamp((x, y, x+w, y+h), .42, 'yellow', 'unknown', True, 0.)
    if case == 'dim_lens':
        hsv[y+14:y+16, x+5:x+8] = (23, 235, 164)
    elif case == 'bright_lens':
        hsv[y+14:y+16, x+5:x+8] = (23, 170, 254)
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'high_confidence':
        lamp.score = .7
    elif case == 'other_lit':
        other.color = 'red'
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if mirror:
        img = img[:, ::-1].copy()
        for light in (lamp, other):
            a, b, c, d = light.box
            light.box = (640-c, b, 640-a, d)
    assert paired_printed_amber(img, lamp, [lamp] if case == 'no_neighbour' else [lamp, other]) == (case == 'print')


@pytest.mark.parametrize('case', ['print', 'border', 'spot', 'dark', 'white', 'compact',
                                  'break', 'round', 'green', 'strong', 'edge'])
def test_diffuse_turn_arrow_must_cover_a_pale_panel(case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((480, 640, 3), (0, 0, 120), np.uint8)
    lamp = TrafficLamp((301, 200, 307, 218), .285, 'red', 'arrow_left', True, 22.)
    hsv[200:217, 301:307] = (9, 107, 184)
    hsv[217, 301:307] = 0
    if case == 'border':
        hsv[205, 300] = (2, 192, 191)
    elif case == 'spot':
        hsv[202, 303] = (5, 220, 127)
    elif case == 'dark':
        hsv[212, 303] = (8, 95, 44)
    elif case == 'white':
        hsv[202, 304] = (0, 0, 250)
    elif case == 'break':
        hsv[209, 301:307] = (0, 0, 155)
    elif case == 'compact':
        lamp.size_px = 5.
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'green':
        lamp.color = 'green'
    elif case == 'strong':
        lamp.score = .6
    elif case == 'edge':
        lamp.box = (1, 200, 7, 218)
    assert red_vertical_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'print')


@pytest.mark.parametrize("case", ["print", "single", "off_axis", "lit", "strong", "other_dark",
                                  "lamp", "border", "slot", "white", "short", "round", "missing"])
def test_turn_vote_and_bright_adjacent_print_require_two_intact_surfaces(case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((96, 128, 3), (12, 32, 140), np.uint8)
    lamp = TrafficLamp((45, 28, 52, 46), .26, "red", "arrow_right", True, 22.)
    other = TrafficLamp((54, 28, 60, 46), .48, "off", "unknown", True, 0.)
    hsv[28:45, 45:52] = (10, 108, 182)
    hsv[28:45, 45:48] = (17, 102, 185)
    hsv[29, 46] = (6, 136, 189)
    hsv[40, 46] = (10, 190, 187)
    hsv[28:46, 54:60] = (18, 113, 192)
    if case == "off_axis":
        other.box = (54, 32, 60, 50)
    elif case == "lit":
        other.color = "green"
    elif case == "strong":
        lamp.score = .5
    elif case == "other_dark":
        hsv[28:46, 54:60] = (10, 40, 48)
    elif case == "border":
        hsv[29, 44] = (1, 158, 143)
    elif case == "round":
        lamp.shape = "round"
    elif case == "short":
        lamp.size_px = 6.
    elif case == "missing":
        hsv[34, 45:52] = (1, 0, 170)
    elif case not in ("print", "single"):
        hsv[31, 48] = dict(lamp=(1, 163, 159), slot=(5, 48, 64), white=(0, 0, 248))[case]
    lamps = [lamp] if case == "single" else [lamp, other]
    assert red_vertical_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2, lamps) == (case == "print")


@pytest.mark.parametrize('shape', ['arrow_left', 'unknown'])
@pytest.mark.parametrize('case', ['print', 'lens', 'dark_slot', 'yellow', 'margin', 'cool',
                                  'hot', 'glare', 'single_ink', 'break', 'compact', 'strong', 'center'])
def test_two_ink_panel_requires_full_height_and_no_point_source(shape, case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((240, 320, 3), (0, 0, 88), np.uint8)
    lamp = TrafficLamp((151, 86, 158, 104), .38, 'red', shape, True, 21.)
    hsv[86:103, 151:158] = (10, 105, 183)
    hsv[86:103, 151:154] = (16, 80, 191)
    hsv[86, 155, 2] = 110
    hsv[97, 152] = (10, 192, 190)
    if case == 'single_ink':
        hsv[86:103, 151:154, 0] = 10
    elif case == 'break':
        hsv[95, 151:158] = (0, 0, 185)
    elif case == 'compact':
        lamp.size_px = 4.
    elif case == 'strong':
        lamp.score = .72
    elif case == 'margin':
        hsv[87, 150] = (0, 165, 188)
    elif case != 'print':
        hsv[95, 154] = dict(lens=(0, 220, 233), dark_slot=(10, 85, 65),
                            yellow=(27, 174, 192), cool=(79, 150, 185),
                            hot=(11, 150, 223), glare=(0, 0, 255), center=(10, 190, 179))[case]
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert red_vertical_print(image, lamp, 2) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'compact', 'round', 'strong', 'no_top', 'uniform',
                                  'broken', 'peak', 'white', 'red', 'green', 'dim', 'side', 'cut'])
def test_extended_amber_print_requires_unbroken_illumination_beyond_box(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import extended_amber_print

    hsv = np.full((128, 160, 3), (0, 0, 105), np.uint8)
    hsv[29:64, 73:84] = (22, 168, 208)
    hsv[42:57, 81:83] = (20, 115, 67)
    hsv[50, 75] = (22, 217, 211)
    lamp = TrafficLamp((73, 40, 84, 64), .51, 'yellow', 'arrow', True, 28.)
    if case == 'compact':
        lamp.size_px = 8.
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'strong':
        lamp.score = .72
    elif case == 'no_top':
        hsv[29:40, 73:84] = (0, 0, 112)
    elif case == 'uniform':
        hsv[42:57, 81:83] = (22, 168, 208)
    elif case == 'broken':
        hsv[54, 73:84] = (20, 116, 120)
    elif case == 'side':
        hsv[51, 81] = (22, 219, 176)
    elif case == 'cut':
        lamp.box = (73, 5, 84, 29)
    elif case != 'print':
        hsv[52, 78] = dict(peak=(23, 176, 229), white=(0, 0, 222), red=(0, 201, 202),
                            green=(74, 215, 152), dim=(22, 221, 180))[case]
    if mirror:
        hsv = hsv[:, ::-1].copy()
        x, y, u, v = lamp.box
        lamp.box = (160-u, y, 160-x, v)
    assert extended_amber_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'no_top', 'no_base', 'broken', 'uniform', 'compact', 'strong',
                                  'round', 'peak', 'dim', 'white', 'red', 'green'])
def test_partial_arrow_box_needs_both_ends_of_the_graphic(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import extended_amber_print

    hsv = np.full((96, 112, 3), (0, 0, 105), np.uint8)
    hsv[22:30, 40:54] = hsv[32:54, 40:54] = (22, 185, 183)
    hsv[34:43, 40:43] = hsv[43:51, 50:54] = (18, 75, 55)
    lamp = TrafficLamp((40, 32, 54, 55), .22, 'yellow', 'arrow', True, 24.)
    if case == 'no_top':
        hsv[:32] = (0, 0, 108)
    elif case == 'no_base':
        hsv[51:54, 40:44] = (0, 0, 108)
    elif case == 'broken':
        hsv[41] = (0, 0, 108)
    elif case == 'uniform':
        hsv[32:54, 40:54] = (22, 185, 183)
    elif case == 'compact':
        lamp.size_px = 9.
    elif case == 'strong':
        lamp.score = .5
    elif case == 'round':
        lamp.shape = 'round'
    elif case != 'print':
        hsv[42:44, 46:48] = dict(peak=(23, 191, 211), dim=(22, 221, 180), white=(0, 0, 226),
                                  red=(0, 203, 185), green=(74, 215, 152))[case]
    if mirror:
        hsv = hsv[:, ::-1].copy()
        lamp.box = (58, 32, 72, 55)
    assert extended_amber_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'print')


@pytest.mark.parametrize("case", ["graphic", "peak", "core", "dim", "green", "red", "dark",
                                  "uniform", "partial", "resolved", "strong"])
def test_amber_arrow_full_face_uses_both_ends_and_preserves_local_lenses(case):
    import cv2
    from ruralav.perception.lamp_surface import extended_amber_print

    hsv = np.full((80, 120, 3), (8, 30, 55), np.uint8)
    hsv[29:48, 51:58] = (17, 155, 188)
    hsv[29:32, 52:57] = (21, 144, 218)
    hsv[36:42, 52:57] = (19, 170, 207)
    if case != "uniform":
        hsv[33:40, 51:53] = (22, 140, 79)
        hsv[42:46, 56:58] = (19, 151, 82)
    lamp = TrafficLamp((50, 29, 59, 49), .26, "yellow", "arrow", True, 22.)
    if case == "strong":
        lamp.score = .65
    elif case == "resolved":
        lamp.size_px = 5.
    elif case == "partial":
        lamp.box = (50, 0, 59, 20)
    elif case == "dark":
        hsv[42:49, 51:58] = (14, 55, 65)
    elif case not in ("graphic", "uniform"):
        hsv[37:40, 53:56] = dict(peak=(21, 155, 232), core=(20, 25, 218),
                                  dim=(18, 215, 125), green=(80, 144, 166), red=(0, 167, 175))[case]
    assert extended_amber_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == "graphic")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["print", "single", "strong", "short", "round", "dark", "cap",
                                  "point", "amber", "red", "green", "lit", "gap", "neighbour_lens"])
def test_tiny_adjacent_prints_preserve_a_possible_aperture(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import adjacent_ink_strips

    hsv = np.full((100, 160, 3), (15, 25, 147), np.uint8)
    hsv[40:42, 42:45] = (139, 50, 98)
    hsv[43:51, 42:45] = (17, 115, 142)
    hsv[40:52, 47:50] = (20, 165, 182)
    lamp = TrafficLamp((41, 40, 46, 52), .28, "yellow", "unknown", True, 14.)
    other = TrafficLamp((46, 40, 51, 52), .25, "off", "unknown", True, 0.)
    if case == "strong":
        lamp.score = .6
    elif case == "short":
        lamp.size_px = 5.
    elif case == "round":
        lamp.shape = "round"
    elif case == "lit":
        other.color = "red"
    elif case == "gap":
        other.box = (48, 40, 53, 52)
    elif case == "cap":
        hsv[40:42, 42:45] = (10, 6, 55)
    elif case == "neighbour_lens":
        hsv[46, 48] = (21, 209, 236)
    elif case == "dark":
        hsv[45, 42:45] = (21, 17, 42)
    elif case not in ("print", "single"):
        hsv[45, 43] = dict(point=(0, 0, 224), amber=(20, 210, 140),
                           red=(0, 150, 161), green=(72, 143, 116))[case]
    if mirror:
        hsv = hsv[:, ::-1].copy()
        for ob in (lamp, other):
            a, b, c, d = ob.box
            ob.box = (160-c, b, 160-a, d)
    lamps = [lamp] if case == "single" else [lamp, other]
    assert adjacent_ink_strips(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, lamps) == (case == "print")


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('clipped', [False, True])
@pytest.mark.parametrize('case', ['print', 'shadow', 'split', 'alone', 'cap', 'gap', 'uniform', 'weaker',
                                  'fractional', 'short_fractional',
                                  'side_lens', 'border_lens',
                                  'bright', 'vivid', 'red', 'green', 'strong', 'short', 'center', 'conflict'])
def test_single_box_needs_two_stripes_and_no_independent_lens(mirror, clipped, case):
    import cv2
    from ruralav.perception.lamp_surface import adjacent_ink_strips

    hsv = np.full((96, 160, 3), (14, 25, 144), np.uint8)
    x = 78 if case == 'center' else 41
    if case != 'cap':
        hsv[40, x+1:x+4] = (130, 55, 107)
    if case in ('shadow', 'split'):
        hsv[40, x+(1 if case == 'shadow' else 2)] = (0, 0, 95)
        hsv[45, x] = (16, 140, 55)
    hsv[42:50, x+1:x+4] = [(17, 165, 132), (18, 87, 150), (16, 107, 82)]
    if case != 'alone':
        hsv[40:51, x+6:x+8] = (20, 175, 159 if case == 'weaker' else 200)
    if case == 'uniform':
        hsv[42:50, x+1:x+4] = (17, 115, 143)
    elif case == 'gap':
        hsv[46, x+1:x+4] = (23, 15, 41)
    elif case == 'side_lens':
        hsv[45, x+7] = (20, 217, 235)
    elif case == 'border_lens':
        hsv[45, x] = (18, 175, 222)
    elif case in ('bright', 'vivid', 'red', 'green'):
        hsv[45, x+2] = dict(bright=(0, 0, 220), vivid=(20, 211, 137),
                             red=(0, 164, 153), green=(77, 149, 121))[case]
    if mirror:
        hsv = hsv[:, ::-1]
        x = 160-x-5
    left, right = x+int(clipped and not mirror), x+5-int(clipped and mirror)
    lamp = TrafficLamp((left, 40, right, 51), .42 if case == 'strong' else .38, 'yellow',
                       'unknown', True, 5. if case == 'short' else 13.)
    if case in ('fractional', 'short_fractional'):
        lamp.box = (left, 40.31, right, 50.62)
        lamp.size_px = 10. if case == 'fractional' else 9.
    lamps = [lamp]
    if case == 'conflict':
        lamps.append(TrafficLamp((76, 26, 84, 46), .8, 'green', 'round', True, 5.))
    assert adjacent_ink_strips(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, lamps) == (
        case in ('print', 'shadow', 'fractional'))


@pytest.mark.parametrize('case', ['print', 'single', 'slot', 'lens', 'point', 'strong', 'resolved',
                                  'cool', 'no_rust', 'different_height', 'other_lit'])
def test_small_fallback_panel_needs_matching_neighbour_and_pale_face(case):
    import cv2
    from ruralav.perception.lamp_surface import paired_printed_amber

    hsv = np.full((128, 160, 3), (0, 0, 105), np.uint8)
    hsv[40:57, 73:80] = (9, 95, 174)
    hsv[40:57, 73:75] = (16, 95, 167)
    hsv[40:57, 83:90] = (22, 105, 172)
    lamp = TrafficLamp((73, 40, 80, 57), .28, 'yellow', 'unknown', True, 0.)
    other = TrafficLamp((83, 40, 90, 57), .39, 'off', 'unknown', True, 0.)
    if case == 'strong':
        lamp.score = .45
    elif case == 'resolved':
        lamp.size_px = 4.
    elif case == 'different_height':
        other.box = (83, 46, 90, 63)
    elif case == 'other_lit':
        other.color = 'yellow'
    elif case == 'no_rust':
        hsv[40:57, 73:80] = (24, 157, 159)
    elif case not in ('print', 'single'):
        hsv[47, 76] = dict(slot=(8, 75, 60), lens=(20, 186, 146),
                            point=(0, 0, 233), cool=(81, 168, 183))[case]
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    lamps = [lamp] if case == 'single' else [lamp, other]
    assert paired_printed_amber(image, lamp, lamps) == (case == 'print')


@pytest.mark.parametrize('case', ['border', 'broken', 'small', 'high_score', 'bright', 'slot',
                                  'spot', 'colour', 'cut', 'compact', 'red', 'no_extension'])
def test_full_height_amber_border_requires_colour_support_beyond_box(case):
    import cv2
    from ruralav.perception.lamp_surface import unresolved_amber_border

    hsv = np.full((96, 120, 3), (17, 40, 157), np.uint8)
    hsv[45:66, 57] = (20, 140, 224)
    hsv[61:66, 57:67] = (18, 115, 210)
    lamp = TrafficLamp((57, 45, 67, 61), .21, 'yellow', 'round', True, 20.)
    if case == 'broken':
        hsv[52, 57] = (0, 0, 165)
    elif case == 'small':
        lamp.box = (57, 45, 64, 61)
    elif case == 'high_score':
        lamp.score = .4
    elif case == 'cut':
        hsv = hsv[:65]
    elif case == 'compact':
        lamp.size_px = 7.
    elif case == 'red':
        lamp.color = 'red'
    elif case == 'no_extension':
        hsv[61:] = (18, 35, 162)
    elif case != 'border':
        hsv[53, 62] = dict(bright=(20, 110, 231), slot=(0, 0, 45),
                            spot=(20, 155, 162), colour=(77, 133, 173))[case]
    assert unresolved_amber_border(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'border')


@pytest.mark.parametrize('interval', [.1, .32])
@pytest.mark.parametrize('case', ['clear', 'repeat', 'blocked', 'red', 'missing_frame'])
def test_border_still_stops_and_needs_independent_clear_frames(monkeypatch, case, interval):
    import cv2
    from ruralav.perception import traffic_light
    from ruralav.planning.advisory import AmberRecheck, pending_start_signal
    from ruralav.types import Obstacle

    hsv = np.full((480, 640, 3), (17, 40, 157), np.uint8)
    hsv[170:191, 337] = (20, 140, 224)
    hsv[186:191, 337:347] = (18, 115, 210)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    monkeypatch.setattr(traffic_light, 'classify_lamp', lambda *args: ('yellow', 'round', 20.))
    lamp = Obstacle(1, 'traffic light', .21, (337, 170, 347, 186))
    reader = traffic_light.TrafficLightRecognizer({'obstacles': {'traffic_lights': {}}}, 640, 480)
    signal = reader.update(image, [lamp], 0.)
    assert signal.raw_state == 'yellow' and signal.unresolved_amber
    assert signal.lamps[0].size_px == 20. and signal.lamps[0].shape == 'unknown'
    assert pending_start_signal(signal, False, stopped=True)
    check = AmberRecheck(3)
    for i in range(9):
        if i:
            signal = reader.update(image, [lamp] if case == 'repeat' else [], i*interval)
            if case == 'repeat' and i <= 3:
                assert signal.state == ('yellow' if i == 3 else 'none')
                assert not signal.unresolved_amber
            if case == 'red' and i == 4:
                signal.raw_state = 'red'
        release = check.observe(signal, i*interval, first=i == 0, stationary=True, allowed=True,
                                fresh=case != 'missing_frame' or i != 4, clear=case != 'blocked' or i != 4)
        assert release == (i == 8 and case == 'clear')
    if case == 'repeat':
        assert signal.state == 'yellow'


@pytest.mark.parametrize('case', ['graphic', 'compact', 'strong', 'center', 'independent', 'dim',
                                  'margin', 'red', 'white', 'dark_top', 'partial', 'saturated', 'no_band'])
def test_padded_amber_arrow_needs_equal_brightness_at_both_ends(case):
    import cv2
    from ruralav.perception.lamp_surface import extended_amber_print

    hsv = np.full((90, 180, 3), (8, 30, 55), np.uint8)
    x = 86 if case == 'center' else 113
    hsv[30:47, x+1:x+8] = (18, 178, 185)
    hsv[30:33, x+2:x+7] = (20, 165, 213)
    if case != 'no_band':
        hsv[34, x+1:x+6] = (16, 54, 153)
    hsv[36:41, x+2:x+7] = (22, 151, 202)
    hsv[44:46, x+1:x+7] = (21, 165, 206)
    hsv[33:37, x+6:x+8] = (18, 140, 75)
    hsv[41:44, x+1:x+2] = (19, 165, 84)
    lamp = TrafficLamp((x, 30, x+9, 47), .53, 'yellow', 'arrow', True, 21.)
    if case == 'compact':
        lamp.size_px = 4.
    elif case == 'partial':
        lamp.size_px = 18.
    elif case == 'strong':
        lamp.score = .7
    elif case == 'dark_top':
        hsv[30:36, x+1:x+8] = (18, 170, 150)
    elif case == 'margin':
        hsv[40, x-1] = (20, 160, 241)
    elif case not in ('graphic', 'center', 'no_band'):
        hsv[37:40, x+3:x+6] = dict(independent=(20, 155, 220), dim=(18, 215, 135),
                                   red=(0, 180, 160), white=(18, 20, 225), saturated=(18, 230, 180))[case]
    assert extended_amber_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'graphic')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'absent', 'unlit_dark', 'round', 'shift', 'lit', 'short',
                                  'core', 'edge', 'bright', 'dark', 'neutral', 'strong', 'broken'])
def test_arrow_over_full_height_print_and_seams(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((128, 160, 3), (15, 28, 135), np.uint8)
    hsv[40:60, 80:87] = (16, 12, 86)
    hsv[41:59, 80:84] = (10, 125, 182)
    hsv[41:59, 84:87] = (16, 102, 187)
    hsv[41:59, 88:94] = (18, 113, 192)
    lamp = TrafficLamp((80, 40, 87, 60), .35, 'red', 'arrow_left', True, 20.)
    other = TrafficLamp((88, 41, 94, 59), .25, 'off', 'unknown', True, 20.)
    if case == 'unlit_dark':
        hsv[41:59, 88:94] = 0
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'shift':
        other.box = (88, 47, 94, 65)
    elif case == 'lit':
        other.color = 'green'
    elif case == 'short':
        lamp.size_px = 6.
    elif case == 'strong':
        lamp.score = .7
    elif case == 'broken':
        hsv[45, 80:87] = (12, 25, 160)
    elif case == 'neutral':
        hsv[41:59, 84:87] = (10, 125, 182)
    elif case == 'edge':
        hsv[40, 83] = (1, 158, 188)
    elif case in ('core', 'bright', 'dark'):
        hsv[45, 83] = dict(core=(4, 157, 168), bright=(16, 70, 245), dark=(9, 87, 55))[case]
    if mirror:
        hsv = hsv[:, ::-1]
        for light in (lamp, other):
            a, b, c, d = light.box
            light.box = (160-c, b, 160-a, d)
    lamps = [lamp] if case == 'absent' else [lamp, other]
    assert red_vertical_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2, lamps) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'absent', 'misaligned', 'bright', 'spot', 'other_lit',
                                  'seam', 'green', 'short', 'dark', 'strong', 'broken'])
def test_unequal_width_strips_need_separate_aligned_box(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import adjacent_ink_strips

    hsv = np.full((100, 160, 3), (15, 25, 147), np.uint8)
    hsv[40:42, 42:45] = (139, 50, 98)
    hsv[43:51, 42:45] = [(17, 165, 132), (18, 87, 150), (16, 107, 82)]
    hsv[41:53, 47:50] = (20, 175, 192)
    # Saturation at one edge prevents the equal-width scan from
    # assuming a neutral border beyond the measured neighbour.
    hsv[48, 47] = (20, 208, 183)
    lamp = TrafficLamp((41, 40, 46, 52), .22, 'yellow', 'unknown', True, 14.)
    other = TrafficLamp((46, 41, 50, 53), .25, 'off', 'unknown', True, 14.)
    if case == 'misaligned':
        other.box = (46, 43, 50, 55)
    elif case == 'short':
        lamp.size_px = 4.
    elif case == 'strong':
        lamp.score = .55
    elif case == 'other_lit':
        other.color = 'red'
    elif case == 'bright':
        hsv[46, 48] = (20, 175, 236)
    elif case == 'seam':
        hsv[46, 46] = (19, 160, 160)
    elif case == 'green':
        hsv[45, 48] = (72, 145, 166)
    elif case == 'broken':
        hsv[45, 48] = (20, 25, 160)
    elif case == 'dark':
        hsv[45, 42:45] = 0
    elif case == 'spot':
        hsv[44, 43] = (15, 217, 146)
    if mirror:
        hsv = hsv[:, ::-1]
        for light in (lamp, other):
            a, b, c, d = light.box
            light.box = (160-c, b, 160-a, d)
    lamps = [lamp] if case == 'absent' else [lamp, other]
    assert adjacent_ink_strips(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, lamps) == (case == 'print')


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['print', 'red', 'margin', 'white', 'warm', 'saturated', 'dark', 'green',
                                  'broken', 'strong', 'compact', 'center', 'round', 'edge', 'edge_lens',
                                  'clipped'])
def test_short_turn_vote_needs_full_height_orange_ink_without_a_lens(side, case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((160, 240, 3), (15, 24, 138), np.uint8)
    x = 116 if case == 'center' else 116+side*65
    hsv[60:77, x:x+8] = (10, 110, 172)
    hsv[63:66, x+3:x+6] = (18, 60, 195)
    arrow = 'arrow_left' if side > 0 else 'arrow_right'
    lamp = TrafficLamp((x, 60, x+8, 77), .34, 'red', arrow, True, 21.)
    if case == 'strong':
        lamp.score = .65
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'compact':
        lamp.size_px = 5.
    elif case == 'edge':
        lamp.box = (1, 60, 9, 77)
    elif case == 'broken':
        hsv[73, x:x+8] = (16, 35, 167)
    elif case == 'margin':
        hsv[64, x-2] = (1, 152, 115)
    elif case == 'edge_lens':
        hsv[65:67, x:x+2] = (10, 200, 165)
    elif case == 'clipped':
        hsv[65, x-1] = (10, 20, 255)
    elif case not in ('print', 'center'):
        hsv[64, x+4] = dict(red=(0, 145, 118), white=(0, 0, 236), warm=(13, 136, 219),
                             saturated=(8, 199, 150), dark=(0, 0, 79), green=(75, 164, 170))[case]
    assert red_vertical_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'strong', 'bright', 'saturated', 'red', 'green', 'peak',
                                  'compact', 'center', 'no_base', 'no_side', 'cut', 'no_band'])
def test_side_graphic_requires_dull_ink_around_a_pale_band(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import bordered_amber_graphic

    hsv = np.zeros((96, 180, 3), np.uint8)
    x = 84 if case == 'center' else 40
    hsv[30:51, x:x+12] = (20, 128, 159)
    if case != 'no_band':
        hsv[35:40, x+3:x+9] = (18, 45, 156)
    if case == 'no_base':
        hsv[45:] = 0
    elif case == 'no_side':
        hsv[30:45, x:x+3] = 0
    elif case == 'cut':
        hsv = hsv[:48]
    elif case in ('bright', 'saturated', 'red', 'green', 'peak'):
        hsv[37, x+6] = dict(bright=(0, 0, 225), saturated=(22, 201, 158), red=(0, 140, 169),
                            green=(65, 164, 171), peak=(21, 72, 195))[case]
    if mirror:
        hsv = hsv[:, ::-1]
        x = hsv.shape[1]-x-12
    lamp = TrafficLamp((x, 30, x+12, 45), .42 if case == 'strong' else .23, 'yellow', 'round',
                       True, 6. if case == 'compact' else 18.)
    assert bordered_amber_graphic(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['pair', 'unboxed', 'off', 'red', 'green', 'strong', 'shifted',
                                  'compact', 'missing', 'cap', 'spot', 'dim', 'side_lens', 'conflict'])
def test_striped_pair_requires_both_complete_faces_and_preserves_lenses(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import striped_pair

    hsv = np.full((90, 180, 3), (8, 30, 55), np.uint8)
    hsv[30:48, 114:121] = (18, 178, 185)
    hsv[30:33, 115:120] = (20, 165, 213)
    hsv[34, 114:119] = (16, 54, 153)
    hsv[36:42, 115:120] = (22, 151, 202)
    hsv[44:46, 114:120] = (21, 165, 206)
    hsv[33:37, 119:121] = (18, 140, 75)
    hsv[42:45, 114] = (19, 165, 84)
    main = TrafficLamp((113, 30, 122, 48), .44, 'yellow', 'arrow_left', True, 22.)
    other = TrafficLamp((104, 30, 110, 45), .23, 'yellow', 'arrow_right', True, 13.)
    if case != 'cap':
        hsv[30:32, 104:110] = (134, 64, 101)
    if case != 'missing':
        hsv[35:43, 105:109] = (17, 149, 134)
    if case in ('red', 'green', 'off'):
        other.color = case
    elif case == 'strong':
        other.score = .6
    elif case == 'shifted':
        other.box = (104, 37, 110, 52)
    elif case == 'compact':
        other.size_px = 4.
    elif case == 'spot':
        hsv[39, 117] = (18, 190, 233)
    elif case == 'dim':
        hsv[38:40, 116:118] = (22, 219, 134)
    elif case == 'side_lens':
        hsv[37, 106] = (18, 195, 187)
    if mirror:
        hsv = hsv[:, ::-1]
        for ob in (main, other):
            a, b, c, d = ob.box
            ob.box = (180-c, b, 180-a, d)
    lamps = [main] if case == 'unboxed' else [other, main]
    if case == 'conflict':
        lamps.append(TrafficLamp((80, 30, 86, 45), .7, 'red', 'round', True, 6.))
    assert striped_pair(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamps, 2) == (case in ('pair', 'off', 'unboxed'))


@pytest.mark.parametrize('case', ['print', 'dim', 'no_band', 'red', 'bright', 'strong', 'forward', 'short'])
@pytest.mark.parametrize('shape', ['unknown', 'arrow_left'])
def test_narrow_cool_graphic_needs_muted_center_and_both_bands(case, shape):
    import cv2
    from ruralav.perception.lamp_surface import narrow_cool_print

    hsv = np.full((96, 200, 3), (18, 32, 113), np.uint8)
    x = 96 if case == 'forward' else 49
    hsv[27:46, x:x+7] = (15, 117, 204)
    hsv[31:42, x:x+7] = (117, 31, 152)
    if case == 'no_band':
        hsv[27:31, x:x+7] = (100, 26, 134)
    elif case in ('red', 'dim', 'bright'):
        hsv[36, x+3] = dict(red=(0, 158, 150), dim=(20, 197, 122), bright=(17, 16, 219))[case]
    size = 0. if shape == 'unknown' else 22.
    lamp = TrafficLamp((x, 27, x+7, 46), .55 if case == 'strong' else .27, 'yellow', shape,
                       True, 5. if case == 'short' else size)
    assert narrow_cool_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['edge', 'lens', 'red', 'bright', 'dark', 'no_pale', 'gap', 'center'])
def test_distant_border_checks_for_a_continuation_outside_the_box(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import bordered_amber_graphic

    hsv = np.full((96, 180, 3), (0, 0, 56), np.uint8)
    x = 88 if case == 'center' else 38
    hsv[28:45, x:x+6] = (16, 123, 162)
    if case != 'no_pale':
        hsv[30:43, x-2:x] = (0, 0, 202)
    if case == 'gap':
        hsv[33, x+4:x+6] = (0, 0, 78)
    elif case in ('lens', 'red', 'dark', 'bright'):
        hsv[36, x+2] = dict(lens=(17, 213, 133), red=(0, 176, 143), dark=(0, 0, 47),
                            bright=(19, 113, 218))[case]
    if mirror:
        hsv = hsv[:, ::-1]
        x = 180-x-4
    lamp = TrafficLamp((x, 30, x+4, 43), .22, 'yellow', 'unknown', True, 17.)
    assert bordered_amber_graphic(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp) == (case == 'edge')


@pytest.mark.parametrize('shape', ['arrow', 'arrow_up', 'arrow_right'])
@pytest.mark.parametrize('case', ['panel', 'edge', 'paired_edge', 'vivid', 'dim', 'lens', 'margin',
                                  'white', 'red', 'green', 'broken', 'one_tone', 'solid', 'center',
                                  'short', 'strong', 'conflict', 'pending'])
def test_two_tone_vertical_strokes_cannot_seed_a_stop_position(monkeypatch, shape, case):
    import cv2
    from ruralav.perception import traffic_light
    from ruralav.types import Obstacle

    hsv = np.full((480, 640, 3), (0, 15, 45), np.uint8)
    x = 316 if case == 'center' else 386
    hsv[190:210, x+1:x+5] = (22, 155, 199)
    hsv[197:202, x+2:x+4] = (22, 155, 206)
    if case != 'one_tone':
        hsv[197:202, x+2:x+4] = (14, 143, 206)
    if case in ('edge', 'paired_edge'):
        hsv[197:200, x] = (20, 244, 139)
    if case == 'paired_edge':
        hsv[190:192, x-9:x-3] = (140, 65, 112)
        hsv[195:205, x-8:x-4] = (17, 150, 137)
    elif case == 'solid':
        hsv[190:210, x+5:x+9] = (21, 150, 125)
    elif case == 'broken':
        hsv[203:210, x+1:x+5] = (22, 105, 134)
    elif case == 'margin':
        hsv[199, x-1] = (20, 175, 245)
    elif case == 'dim':
        hsv[199:201, x+3:x+5] = (22, 218, 135)
    elif case in ('vivid', 'lens', 'white', 'red', 'green'):
        hsv[199, x+4] = dict(vivid=(19, 245, 150), lens=(21, 180, 225), white=(0, 0, 226),
                            red=(1, 175, 112), green=(68, 150, 141))[case]
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    signs = [Obstacle(1, 'traffic light', .72 if case == 'strong' else .43, (x, 190, x+9, 210))]
    if case == 'conflict':
        signs.append(Obstacle(2, 'traffic light', .8, (292, 160, 303, 199)))
    reader = traffic_light.TrafficLightRecognizer({'obstacles': {'traffic_lights': {}}}, 640, 480)
    if case == 'pending':
        reader.stop_heads = [(370., 193.)]
    monkeypatch.setattr(traffic_light, 'classify_lamp',
                        lambda img, box, *_: ('yellow', shape, 6. if case == 'short' else 24.)
                        if box[0] == x else ('red', 'round', 5.))
    for i in range(3):
        signal = reader.update(image, signs, i*.2)
        lamp = next(l for l in signal.lamps if l.box[0] == x)
        if case == 'panel' or (case == 'paired_edge' and shape != 'arrow_up'):
            assert lamp.color == 'off' and signal.raw_state == 'none' and reader.stop_heads is None
        else:
            assert lamp.color == 'yellow' and signal.state != 'green'


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'peak', 'white', 'amber', 'red', 'green', 'no_base',
                                  'no_rim', 'gap', 'confidence', 'compact', 'no_band', 'bright_edge'])
def test_reflective_panel_requires_a_neutral_edge_and_two_unlit_sides(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import bordered_amber_graphic

    hsv = np.zeros((90, 170, 3), np.uint8)
    hsv[25:52, 36:49] = (18, 147, 151)
    if case != 'no_band':
        hsv[32:39, 39:46] = (14, 38, 145)
    if case != 'no_rim':
        hsv[25:46, 48] = (20, 113 if case == 'bright_edge' else 25, 218)
    if case == 'gap':
        hsv[34:39, 37] = 0
    if case == 'no_base':
        hsv[46:] = 0
    if case in ('peak', 'white', 'amber', 'red', 'green'):
        hsv[35, 42] = dict(peak=(19, 79, 183), white=(0, 0, 235), amber=(22, 180, 151),
                           red=(0, 136, 158), green=(61, 184, 156))[case]
    if mirror:
        hsv = hsv[:, ::-1]
    x = 121 if mirror else 36
    lamp = TrafficLamp((x, 25, x+13, 46), .43 if case == 'confidence' else .31, 'yellow', 'arrow',
                       True, 9. if case == 'compact' else 25.)
    assert bordered_amber_graphic(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp) == (case == 'print')


@pytest.mark.parametrize('case', ['isolated', 'another_head', 'established_stop'])
def test_side_graphic_cannot_cancel_a_stop_or_resolve_a_conflict(monkeypatch, case):
    from ruralav.perception import traffic_light
    from ruralav.types import Obstacle

    image = np.zeros((480, 640, 3), np.uint8)
    image[170:191, 190:202] = (72, 133, 159)
    image[175:180, 193:199] = (129, 144, 156)
    reader = traffic_light.TrafficLightRecognizer({'obstacles': {'traffic_lights': {}}}, 640, 480)
    signs = [Obstacle(1, 'traffic light', .23, (190, 170, 202, 185))]
    if case == 'another_head':
        signs.append(Obstacle(2, 'traffic light', .89, (307, 160, 321, 198)))
    if case == 'established_stop':
        reader.state = 'red'
    monkeypatch.setattr(traffic_light, 'classify_lamp',
                        lambda img, box, *_: ('yellow', 'round', 18.) if box[0] == 190 else ('red', 'round', 6.))
    signal = reader.update(image, signs, 0.)
    candidate = next(lamp for lamp in signal.lamps if lamp.box[0] == 190)
    if case == 'isolated':
        assert candidate.color == 'off' and signal.raw_state == 'none'
    else:
        assert candidate.color == 'yellow'
        assert signal.state != 'green'
