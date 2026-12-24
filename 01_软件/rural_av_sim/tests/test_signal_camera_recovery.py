"""Distinguish a single unresolved red pixel from evidence requiring a stop."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM, pending_start_signal
from ruralav.types import Obstacle
from test_camera_stop_stability import PROFILES, profile
from test_marked_lane import CAM, PAVEMENT
from test_traffic_light import light, ok_road


def unresolved_pixel(y=217, score=.27):
    image = np.full((480, 640, 3), 105, np.uint8)
    image[y:y+8, 301:305] = 20
    image[y+2:y+7, 302:304] = (15, 120, 155)
    image[y+2, 303] = (68, 175, 255)
    return image, light((301.15, y, 305., y+7.7), score)


def narrow_pair(color, mirrored=False):
    image = np.full((480, 640, 3), 105, np.uint8)
    # Each illuminated aperture is a single pixel. One face is in shade,
    # while the other still has a warm divider above and below the middle.
    image[217:221, 301:306] = image[224:227, 301:306] = 25
    image[221:224, 303] = 15
    image[223, 303] = (39, 43, 65)
    image[220:225, 319:321] = 18
    image[[221, 223], 320] = (18, 117, 155)
    image[220:225, 321] = (70, 109, 143)
    image[222, 321] = (110, 115, 126)
    row, colors = {'red': (220, [(68, 167, 255), (75, 170, 249)]),
                   'yellow': (222, [(160, 251, 255), (172, 255, 252)]),
                   'green': (224, [(177, 248, 222), (163, 255, 208)])}[color]
    image[row, [303, 320]] = colors
    if mirrored:
        return image[:, ::-1].copy(), light((335., 216., 339., 224.), .21)
    return image, light((301., 216., 305., 224.), .21)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirrored', [False, True])
def test_one_anchor_recovers_aligned_red_then_requires_the_same_two_lower_lenses(path, mirrored):
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    reader.update(narrow_pair('red', mirrored)[0], [], 0.)
    for i, color in enumerate(['red']*8 + ['green']*6 + ['yellow']*5 + ['red']*5, 1):
        image, lamp = narrow_pair(color, mirrored)
        if i == 6:
            image[220, 319 if mirrored else 320, 2] = 244
        t = i*.22
        signal = reader.update(image, [lamp] if i == 1 else [], t, 0., CAM.fx)
        reader.locate_stop(signal, image, CAM, [], t, offset_m=.84, road_mask=PAVEMENT)
        assert signal.raw_state == color and not signal.distant_stop_candidate
        assert len([l for l in signal.lamps if l.color == color]) == 2
        advice = fsm.update(ok_road(), [], t, True, signal, 0., corridor_verified=True)
        if 4 <= i <= 8 or 12 <= i <= 14 or 18 <= i <= 19 or 23 <= i:
            assert signal.state == color and signal.observation_age_s == 0.
        if i < 12 or i >= 15:
            assert advice.state == 'WAIT'
        else:
            assert signal.green_pair_frames >= 4 and advice.state == 'CRUISE'


@pytest.mark.parametrize('fault', ['no_anchor', 'missing_divider', 'no_rim', 'single', 'misaligned'])
def test_incomplete_narrow_heads_do_not_establish_a_pair(fault):
    image, lamp = narrow_pair('red')
    if fault == 'missing_divider':
        image[221, 320] = 16
    if fault == 'no_rim':
        image[220:225, 321] = 104
    if fault == 'single':
        image[220, 320] = 20
    if fault == 'misaligned':
        image[219:224, 319:322] = image[220:225, 319:322].copy()
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(6):
        reader.update(image, [lamp] if not i and fault != 'no_anchor' else [], .2*i)
        assert not reader.pair_votes and not reader.sim_red_pending


@pytest.mark.parametrize('fault', ['untracked', 'one', 'upper', 'amber', 'dim', 'white', 'divider',
                                   'shift', 'opposing', 'turn', 'stale'])
def test_narrow_pair_cannot_release_on_partial_or_unmatched_green(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    if fault != 'untracked':
        reader.state, reader.sim_red_pending = 'red', True
        reader.seen_t = reader.last_t = 0.
        reader.sim_red_heads = (0., ((303.5, 220.5), (320.5, 220.5)))
    image, lamp = narrow_pair('green')
    if fault == 'one':
        image[224, 320] = 22
    if fault == 'upper':
        image[220, 303] = (70, 162, 249)
    if fault in ('amber', 'dim', 'white'):
        image[222, 320] = {'amber': (20, 185, 255), 'dim': (0, 97, 135), 'white': (228,)*3}[fault]
    if fault == 'divider':
        image[223, 320] = 15
    if fault == 'shift':
        image = np.roll(image, 1, axis=1)
    boxes = [lamp] if fault == 'untracked' else []
    if fault == 'opposing':
        boxes = [light((308., 216., 313., 226.), .65)]
        image[220:223, 309:312] = (45, 188, 255)
    for i in range(1, 7):
        t = .2*i + (3. if fault == 'stale' else 0.)
        signal = reader.update(image, boxes, t, 20. if fault == 'turn' else 0.)
        assert signal.state != 'green'


def shaded_slots(red, mirror=False):
    image = np.full((480, 640, 3), 94, np.uint8)
    for x, n in ((296, 2), (321, 1)):
        image[211:218, x-1:x+1] = 20
        image[211:217:2, x-1] = (9, 121, 155)
        image[213, x] = (12, 118, 146)
        image[215, x] = (172, 210, 231)
        if red:
            image[212, x-n+1:x+1] = (77, 163, 254)
        else:
            image[216:218, x] = (171, 250, 206)
    if mirror:
        return image[:, ::-1].copy(), light((341., 210., 346., 219.), .48)
    return image, light((294., 210., 299., 219.), .48)


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('fault', ['none', 'middle', 'red', 'missing', 'dim', 'divider', 'shift',
                                   'other_head', 'repaint', 'unanchored', 'late'])
def test_vertical_green_under_a_single_row_red_requires_a_stationary_stack(fault, mirror):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, anchor = shaded_slots(True, mirror)
    for i in range(6):
        signal = reader.update(image, [] if fault == 'unanchored' else [anchor], i*.18)
    if fault != 'unanchored':
        assert signal.state == 'red' and reader.sim_red_pending
    image, _ = shaded_slots(False)
    boxes = []
    if fault == 'middle':
        image[214, 321] = (0, 97, 135)
    if fault == 'red':
        image[212, 295] = (77, 163, 254)
    if fault == 'missing':
        image[216:218, 321] = 20
    if fault == 'dim':
        image[217, 296] = (127, 230, 179)
    if fault == 'divider':
        image[213, 321] = 16
    if fault == 'shift':
        image = np.roll(image, 1, axis=1)
    if fault == 'other_head':
        image[213:216, 308:311] = (5, 35, 246)
        boxes = [light((307., 208., 312., 220.), .9)]
    if fault == 'repaint':
        image[216, 320] = 199
    if mirror:
        image = image[:, ::-1].copy()
        boxes = [light((328., 208., 333., 220.), .9)] if boxes else []
    for i in range(6, 12):
        signal = reader.update(image, boxes, i*.18 + (3. if fault == 'late' else 0.))
        assert (signal.state == 'green') == (fault == 'none' and i >= 9)


def sunlit_slots(red, mirror=False):
    """Two and one pixel wide apertures with a bright divider on every other row."""
    image = np.full((480, 640, 3), 58, np.uint8)
    for start, end in ((306, 308), (330, 331)):
        image[209:216:2, start:end] = (82, 207, 241)
        image[210 if red else 214, start:end] = (88, 170, 254) if red else (166, 252, 214)
    if mirror:
        return image[:, ::-1].copy(), light((331., 208., 335., 216.), .38)
    return image, light((305., 208., 309., 216.), .38)


@pytest.mark.parametrize('path, live_source', [(p, True) for p in PROFILES] + [
    (p, False) for p in (None, 'configs/cloud_ascend.yaml', 'configs/vehicle_ascend.yaml',
                         'configs/carla_cuda.yaml')])
@pytest.mark.parametrize('mirror', [False, True])
def test_single_scanline_lamps_need_a_full_red_to_green_transition(path, live_source, mirror):
    from ruralav.config import load_config

    reader = TrafficLightRecognizer(profile(path) if live_source else load_config(path), 640, 480)
    image, anchor = sunlit_slots(True, mirror)
    for i in range(6):
        signal = reader.update(image, [anchor], i*.2)
    assert signal.state == 'red' and reader.sim_red_pending
    image, _ = sunlit_slots(False, mirror)
    for i in range(1, 7):
        signal = reader.update(image, [], 1. + i*.2)
        assert signal.raw_state == 'green'
        assert (signal.state == 'green') == (i >= 4)
    assert signal.green_pair_frames >= 4 and not reader.sim_red_pending


@pytest.mark.parametrize('fault', ['dark', 'one', 'upper', 'middle', 'white', 'missing_divider',
                                   'old', 'moved', 'other_red', 'other_yellow', 'turn', 'dim', 'partial'])
def test_single_scanline_transition_vetoes(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, anchor = sunlit_slots(True)
    for i in range(6):
        reader.update(image, [anchor], i*.2)
    assert reader.sim_red_pending
    image, _ = sunlit_slots(False)
    boxes = []
    if fault == 'dark':
        image[214, :] = 58
    if fault == 'one':
        image[214, 330] = 58
    if fault == 'upper':
        image[210, 330] = (89, 171, 255)
    if fault == 'middle':
        image[212, 307] = (161, 249, 255)
    if fault == 'white':
        image[214, 330] = (250, 252, 245)
    if fault == 'missing_divider':
        image[211, 330] = 58
    if fault == 'dim':
        image[214, 330] = (117, 199, 180)
    if fault == 'partial':
        image[214, 307] = 58
    if fault == 'moved':
        image = np.roll(image, 1, axis=1)
    if fault in ('other_red', 'other_yellow'):
        boxes = [light((316., 207., 321., 217.), .91)]
        image[210:213, 317:320] = (12, 21 if fault == 'other_red' else 178, 251)
    for i in range(1, 7):
        t = 1. + i*.2 + (3. if fault == 'old' else 0.)
        signal = reader.update(image, boxes, t, 24. if fault == 'turn' else 0.)
        assert signal.state != 'green' and reader.sim_red_pending


@pytest.mark.parametrize('fault', ['none', 'other_digits', 'round', 'arrow', 'out_of_box',
                                   'remaining_red', 'weak', 'amber', 'shift', 'different', 'one', 'blank'])
def test_complete_pair_switch_is_distinct_from_a_separate_amber_countdown(fault):
    from ruralav.perception.traffic_light import _red_faces, _simulator_heads
    from ruralav.types import TrafficLamp

    heads = ((285., 207.), (315., 207.))
    image = np.full((480, 640, 3), 34, np.uint8)
    for x in (285, 315):
        image[205, x-1:x+1] = image[208, x-1:x+1] = (4, 121, 156)
        image[213, x] = (9, 118, 149)
    before = image.copy()
    for x in (285, 315):
        before[206:208, x-1:x+1] = (77, 166, 253)
        image[212, x-1:x+1] = (172, 252, 208)
    lamp = TrafficLamp((282., 204., 287., 215.), .58, 'yellow', 'digits', True)
    lamps = [lamp]
    if fault == 'other_digits':
        lamps.append(replace(lamp, box=(302., 204., 307., 215.)))
    if fault in ('round', 'arrow'):
        lamp.shape = fault
    if fault == 'out_of_box':
        lamp.box = (282., 204., 287., 211.)
    if fault == 'remaining_red':
        image[206, 284] = before[206, 284]
    if fault == 'weak':
        image[212, 285] = (118, 229, 180)
    if fault == 'amber':
        image[210, 315] = (0, 97, 135)
    if fault == 'shift':
        image = np.roll(image, 1, axis=1)
    if fault == 'different':
        image[208, 314] = 52
    if fault == 'one':
        image[212, 314:316] = 34
    if fault == 'blank':
        before[:] = 34
    paired = _simulator_heads(image, lamps, heads, allow_new_green=False, compact_pair_recheck=True,
                              red_faces=_red_faces(before, heads))
    assert bool(paired and all(l.color == 'green' for l in lamps if l.relevant)) == (fault == 'none')


def wider_pair(color):
    """Nearer heads have a two-row upper aperture and a three-row lower one."""
    image = np.full((480, 640, 3), 45, np.uint8)
    for x in (301, 342):
        image[184:196, x-2] = (0, 204, 242)
        image[191, x-1:x+1] = image[195, x-1:x+1] = (16, 205, 241)
        if color == 'red':
            image[185:187, x-1:x+1] = (74, 168, 254)
        if color == 'green':
            image[192:195, x-1:x+1] = (157, 252, 213)
    return image


@pytest.mark.parametrize('defect', ['none', 'moved', 'red', 'amber', 'glint',
                                    'paint', 'cut', 'one', 'other', 'expired'])
def test_tracked_wider_pair_needs_two_complete_transitions_and_no_conflict(defect):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    anchors = [light((x-2., 184., x+3., 197.), .5) for x in (301, 342)]
    for i in range(6):
        signal = reader.update(wider_pair('red'), anchors, i*.2)
    assert signal.state == 'red' and reader.sim_red_pending
    image = wider_pair('green')
    if defect == 'moved':
        image = np.roll(image, 1, axis=0)
    if defect == 'red':
        image[185, 301] = (74, 168, 254)
    if defect == 'amber':
        image[189, 301] = (45, 175, 250)
    if defect == 'glint':
        image[194, 301] = 245
    if defect == 'paint':
        image[191, 342] = 45
    if defect == 'cut':
        image[192, 342] = 45
    if defect == 'one':
        image[192:195, 341:343] = 60
    if defect == 'other':
        image[187:190, 320:323] = (2, 37, 255)
        anchors.append(light((319., 183., 324., 196.), .8))
    for i in range(1, 7):
        signal = reader.update(image, anchors, 1.+i*.2+(3. if defect == 'expired' else 0.))
        assert (signal.state == 'green') == (defect == 'none' and i >= 4)


def bright_rim_pair(color, mirror=False):
    image = np.full((480, 640, 3), 50, np.uint8)
    for x in (317, 338):
        image[216:222:2, x-1] = (0, 213, 244)
        image[217:222:2, x-1] = (72, 208, 248)
        image[216:222:2, x] = (32, 51, 71)
        image[217:222:2, x] = (108, 125, 134)
        if color == 'red':
            image[216:218, x] = (78, 177, 252)
        if color == 'yellow':
            image[218:220, x] = (179, 252, 255)
        if color == 'green':
            image[220:222, x] = [(169, 255, 208), (185, 251, 215)]
    image[216, 338] = (106, 121, 148)
    if mirror:
        return image[:, ::-1].copy(), light((322., 216., 325., 223.), .28)
    return image, light((315., 216., 318., 223.), .28)


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('defect', ['clear', 'upper_red', 'amber', 'white', 'one', 'half', 'strip', 'other', 'gap'])
def test_two_lower_lenses_with_bright_side_strips_must_match_the_previous_red_pair(defect, mirror):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    reader.state, reader.sim_red_pending = 'red', True
    reader.seen_t = reader.last_t = 0.
    heads = ((317.5, 217.), (338.5, 217.5))
    reader.sim_red_heads = (0., tuple((640-x if mirror else x, y) for x, y in heads))
    for i in range(1, 10):
        image, lamp = bright_rim_pair('green' if i <= 5 else 'yellow', mirror)
        x = 301 if mirror else 338
        if defect == 'upper_red':
            image[216, x] = (0, 30, 140)
        if defect in ('amber', 'white'):
            image[219, x] = (0, 97, 135) if defect == 'amber' else (222,)*3
        if defect == 'one':
            image[220:222, x] = 50
        if defect == 'half':
            image[220, x] = 50
        if defect == 'strip':
            image[218, x + (1 if mirror else -1)] = (0, 30, 245)
        if defect == 'other':
            image[217:221, 327:330] = (5, 46, 244)
        boxes = [lamp] if i != 2 else []
        if defect == 'other':
            boxes.append(light((326., 214., 331., 223.), .8))
        if defect == 'gap' and i == 3:
            image[:] = 60
        signal = reader.update(image, boxes, .2*i)
        if defect == 'clear':
            assert signal.raw_state == ('green' if i <= 5 else 'yellow')
            if i == 9:
                assert signal.state == 'yellow'
        assert (signal.state == 'green') == (defect == 'clear' and i in (4, 5))


def divided_heads(color, mirrored=False):
    image = np.full((480, 640, 3), 102, np.uint8)
    image[216:228, 301:305] = 24
    image[219:224, 302] = [(1, 129, 151), (33, 116, 149), (101, 93, 116),
                          (1, 118, 158), (56, 124, 167)]
    image[219:224, 303] = [(63, 55, 88), (44, 117, 145), (16, 12, 24),
                          (15, 122, 149), (16, 19, 21)]
    image[219:224, 321] = [(0, 4, 1), (124, 180, 213), (19, 23, 29),
                          (6, 119, 158), (3, 4, 8)]
    if color == 'red':
        image[219, 321] = (68, 163, 250)
    if color == 'yellow':
        image[221, [303, 321]] = [(163, 251, 248), (168, 249, 242)]
    if color == 'green':
        image[223, [303, 321]] = [(162, 254, 215), (159, 249, 222)]
    if mirrored:
        return image[:, ::-1].copy(), light((335., 217.6, 339., 228.), .23)
    return image, light((301., 217.6, 305., 228.), .23)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirrored', [False, True])
def test_one_occluded_upper_lens_cannot_create_two_red_votes_but_keeps_both_housings(path, mirrored):
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i, color in enumerate(['red']*12+['green']*7+['yellow']*6+['red']*5):
        image, lamp = divided_heads(color, mirrored)
        boxes = [lamp] if i in (0, 3, 8, 13, 14, 16, 17, 19, 28) else []
        signal = reader.update(image, boxes, .2*i, 0., CAM.fx)
        reader.locate_stop(signal, image, CAM, [], .2*i, offset_m=.84, road_mask=PAVEMENT)
        assert signal.raw_state == color and not signal.distant_stop_candidate
        assert len([l for l in signal.lamps if l.color == color]) == (1 if color == 'red' else 2)
        if 3 <= i < 12 or 15 <= i < 19 or 22 <= i < 25 or 28 <= i:
            assert signal.state == color and signal.observation_age_s == 0.
        if color == 'red':
            assert not reader.pair_votes
            if i < 12:
                assert not np.isfinite(signal.light_distance_m)
        advice = fsm.update(ok_road(), [], .2*i, True, signal, 0., corridor_verified=True)
        assert advice.state == ('CRUISE' if 15 <= i < 19 else 'WAIT')


@pytest.mark.parametrize('fault', ['no_anchor', 'stale', 'unconfirmed', 'missing', 'one', 'red', 'amber',
                                   'white', 'outer', 'no_rim', 'no_divider', 'shift', 'different', 'turn', 'gap'])
def test_divided_housings_need_fresh_red_positions_then_every_slot_on_both_faces(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, lamp = divided_heads('red')
    if fault == 'stale':
        lamp.observation_age_s = .1
    for i in range(4 if fault != 'unconfirmed' else 1):
        reader.update(image, [lamp] if fault != 'no_anchor' else [], .2*i)
    image, lamp = divided_heads('green')
    boxes = [lamp]
    if fault == 'missing':
        image[219:224, 321] = 20
    if fault == 'one':
        image[223, 303] = 20
    if fault == 'red':
        image[219, 321] = (42, 135, 250)
    if fault == 'amber':
        image[221, 303] = (0, 97, 135)
    if fault == 'white':
        image[219, 303] = 240
    if fault == 'outer':
        image[217, 302] = (4, 24, 250)
    if fault == 'no_rim':
        image[219:224, 302] = 30
    if fault == 'no_divider':
        image[220, 321] = 45
    if fault == 'shift':
        image = np.roll(image, 1, axis=0)
    if fault == 'different':
        image[217:221, 310:313] = (5, 46, 244)
        boxes.append(light((309., 216., 314., 224.), .8))
    for i in range(4, 10):
        current = np.zeros_like(image) if fault == 'gap' and i == 6 else image
        signal = reader.update(current, boxes, .2*i, 20. if fault == 'turn' else 0.)
        assert signal.state != 'green'


@pytest.mark.parametrize('path', PROFILES)
def test_one_horizon_pixel_is_retained_but_cannot_latch_a_new_stop_on_verified_clear_road(path):
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    image, lamp = unresolved_pixel()
    reader.update(image, [], 0.)
    for i in range(1, 4):
        signal = reader.update(image, [lamp], .2*i, fx=CAM.fx)
        assert signal.raw_state == 'red'
        assert pending_start_signal(signal, False, stopped=True)  # before road inspection
        reader.locate_stop(signal, image, CAM, [], .2*i, offset_m=.84, road_mask=PAVEMENT)
        assert pending_start_signal(signal, True, stopped=True)  # never cancel an earlier veto
        assert pending_start_signal(signal, False, stopped=True) == (i >= 2)
        assert (signal.state == 'red') == (i >= 3)
        advice = fsm.update(ok_road(), [], .2*i, True, signal, 0., corridor_verified=True)
        assert advice.state == ('CRUISE' if i == 1 else 'WAIT')


@pytest.mark.parametrize('case', ['line', 'stripes', 'queue', 'high', 'strong', 'uncalibrated',
                                   'missing_road', 'obscured', 'stale', 'repeated_after_miss'])
def test_a_stop_or_poor_view_cannot_be_dismissed_as_one_unresolved_pixel(case):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, lamp = unresolved_pixel(156 if case == 'high' else 217, .7 if case == 'strong' else .27)
    if case in ('line', 'stripes'):
        image[312:317] = 225
        if case == 'stripes':
            image[292:295] = 225
    if case == 'stale':
        lamp.observation_age_s = .2
    obstacles = [Obstacle(2, 'car', .93, (290., 221., 358., 479.), zone='truncated')] if case == 'queue' else []
    road = None if case == 'missing_road' else np.zeros_like(PAVEMENT) if case == 'obscured' else PAVEMENT
    cam = replace(CAM, calibrated=case != 'uncalibrated')
    reader.update(image, [], 0.)
    if case == 'repeated_after_miss':
        first = reader.update(image, [lamp], .12)
        reader.locate_stop(first, image, cam, [], .12, offset_m=.84, road_mask=road)
        reader.update(image, [], .24)
    signal = reader.update(image, [lamp], .36)
    reader.locate_stop(signal, image, cam, obstacles, .36, offset_m=.84, road_mask=road)
    assert signal.raw_state == 'red' and pending_start_signal(signal, False, stopped=True)


@pytest.mark.parametrize('case', ['same_time', 'missing_lamp', 'other_lamp', 'reversed_time'])
def test_horizon_candidate_requires_the_original_detection_once(case):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, lamp = unresolved_pixel()
    reader.update(image, [], 0.)
    signal = reader.update(image, [lamp], .2)
    t = .2
    if case in ('same_time', 'reversed_time'):
        reader.locate_stop(signal, image, CAM, [], t, offset_m=.84, road_mask=PAVEMENT)
        assert signal.distant_stop_candidate
        if case == 'reversed_time':
            reader.update(image, [], .1)
        signal = reader.update(image, [lamp], t)
    else:
        signal.lamps = [] if case == 'missing_lamp' else [replace(signal.lamps[0])]
    reader.locate_stop(signal, image, CAM, [], t, offset_m=.84, road_mask=PAVEMENT)
    assert not signal.distant_stop_candidate and pending_start_signal(signal, False, stopped=True)


@pytest.mark.parametrize('case', ['gap', 'other_head', 'no_inspection', 'stale'])
def test_a_deferred_pixel_does_not_extend_single_head_votes_to_another_sequence(case):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, lamp = unresolved_pixel()
    reader.update(image, [], 0.)
    signal = reader.update(image, [lamp], .1)
    if case != 'no_inspection':
        reader.locate_stop(signal, image, CAM, [], .1, offset_m=.84, road_mask=PAVEMENT)
        assert signal.distant_stop_candidate
    if case == 'gap':
        reader.update(image, [], .15)
    if case == 'other_head':
        image, lamp = unresolved_pixel(y=225)
    if case == 'stale':
        lamp.observation_age_s = .1
    for i in range(2, 7):
        signal = reader.update(image, [lamp], i*.1)
        assert signal.raw_state == 'red' and signal.state != 'red'
        assert pending_start_signal(signal, False, stopped=True)


@pytest.mark.parametrize('kind', ['bright', 'shadow', 'cropped', 'up'])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (0, 170, 225), (225,)*3])
def test_full_height_print_with_a_reflective_border_is_distinct_from_a_lit_aperture(kind, lens):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image = np.full((480, 640, 3), 90, np.uint8)
    if kind in ('bright', 'cropped'):
        chip = image[208:227, 370:379]
        chip[:] = 120
        chip[:, 1:8] = (52, 144, 159)
        chip[:, 3:5] = (52, 144, 190)
        chip[1:3, 2:8] = (71, 180, 223)
        chip[9:12, 4:8] = (55, 165, 214)
        chip[4:8, 6:] = chip[13:16, 6:8] = 30
        box = light((370, 208, 379, 227), .31)
        if kind == 'cropped':
            chip[[0, -1]] = 100
            box.score = .52
    else:
        chip = image[185:216, 378:391]
        chip[:] = 105
        chip[:, 1:4] = chip[:, 8:11] = (45, 87, 115)
        chip[:10, 12] = 224
        if kind == 'up':
            chip[4:9, 1:12] = chip[9:18, 5:8] = (50, 93, 133)
        else:
            chip[12:19, 1:4] = (50, 93, 133)
        box = light((378, 185, 391, 216), .55)
    if lens:
        chip[len(chip)//2, chip.shape[1]//2] = lens
    signal = reader.update(image, [box], .2)
    assert signal.raw_state == ('yellow' if lens else 'none')


@pytest.mark.parametrize('fault', ['none', 'new_amber', 'partial', 'changed', 'upper', 'middle', 'shifted'])
def test_same_fixed_rim_pixel_cannot_be_counted_as_a_green_lens(fault):
    from ruralav.perception.traffic_light import _red_faces, _stationary_change

    before = np.full((480, 640, 3), 48, np.uint8)
    after = before.copy()
    for x in (306, 341):
        before[199:201, x-1:x+1] = (70, 165, 255)
        after[206:208, x-1:x+1] = (170, 254, 211)
    before[207, 340] = (100, 206, 238)
    after[207, 340] = (102, 210, 244)
    if fault == 'new_amber':
        before[207, 340] = 48
    if fault == 'partial':
        after[207, 341] = 48
    if fault == 'changed':
        after[207, 340] = (30, 188, 238)
    if fault == 'upper':
        after[199, 340] = before[199, 340]
    if fault == 'middle':
        after[203, 341] = (0, 180, 230)
    if fault == 'shifted':
        after = np.roll(after, 1, axis=1)
    faces = _red_faces(before, [(306., 200.), (341., 200.)])
    assert _stationary_change(after, faces, [(306., 207.), (341., 207.)]) == (fault == 'none')


@pytest.mark.parametrize('background,accepted', [
    ((112, 138, 154), True), ((40, 95, 154), False),
    ((155, 155, 155), False), ((124, 145, 157), False)])
def test_bright_background_needs_all_four_fresh_green_pixels(background, accepted):
    from ruralav.perception.traffic_light import _red_faces, _stationary_change
    before = np.full((480, 640, 3), 48, np.uint8)
    after = before.copy()
    for x in (306, 341):
        before[199:201, x-1:x+1] = (70, 165, 255)
        after[206:208, x-1:x+1] = (170, 243, 211)
    before[207, 340] = background
    faces = _red_faces(before, [(306., 200.), (341., 200.)])
    assert _stationary_change(after, faces, [(306., 207.), (341., 207.)]) == accepted
