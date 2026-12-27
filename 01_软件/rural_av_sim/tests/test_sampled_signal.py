"""Two unresolved columns per signal head must change together on fresh exposures."""
import numpy as np
import pytest

from ruralav.perception import traffic_light as tl
from ruralav.types import Obstacle


HEADS = ((295, 176.5), (315, 176.5))


@pytest.mark.parametrize('case', ['clear', 'shift', 'red', 'side_red', 'middle', 'dim', 'missing',
                                  'white', 'edge', 'stale', 'moving', 'divider', 'untracked', 'conflict'])
def test_level_red_housings_need_two_current_lower_discs_and_no_competing_head(case):
    from ruralav.types import TrafficLamp

    heads = ((304.5, 169.5), (335., 169.5))
    lower = [(304.5, 175.), (335., 174.5)]
    old = np.full((360, 640, 3), 62, np.uint8)
    for col in (304, 335):
        old[170:174:3, col-1:col+1] = (21, 185, 212)
        old[169, col-1:col+1] = (96, 161, 252)
    now = old.copy()
    now[169, 303:305] = now[169, 334:336] = 89
    now[174:176, 304] = now[174, 334:336] = (151, 252, 203)
    if case == 'shift':
        lower[0] = (305.5, 175.)
    elif case == 'red':
        now[169, 304] = old[169, 304]
    elif case == 'side_red':
        now[174, 336] = (57, 80, 252)
    elif case == 'middle':
        now[171, 335] = (15, 211, 252)
    elif case == 'dim':
        now[174, 335] = (113, 201, 158)
    elif case == 'missing':
        now[175, 304] = 65
    elif case == 'white':
        now[174, 334:336] = 255
    elif case == 'edge':
        now = now[:, :336]
    elif case == 'stale':
        old[174:176, 304] = now[174:176, 304]
    elif case == 'moving':
        now[168:176, 302] = 135
    elif case == 'divider':
        now[173, 334:336] = old[173, 334:336] = 45
    faces = tl._red_faces(old, heads) if case != 'untracked' else ()
    if case != 'conflict':
        assert tl._level_disc_change(now, faces, lower) == (case == 'clear')
    if case in ('clear', 'conflict'):
        lamps = [TrafficLamp((302, 167, 307, 177), .57, 'green', 'unknown', True, 2.)]
        if case == 'conflict':
            lamps.append(TrafficLamp((318, 167, 323, 177), .60, 'red', 'round', True, 2.))
        pair = tl._simulator_heads(now, lamps, heads, allow_new_green=False,
                                   compact_pair_recheck=True, red_faces=faces)
        assert bool(pair) == (case == 'clear')


@pytest.mark.parametrize('fault', ['clear', 'amber', 'red', 'strong', 'above', 'offset', 'single',
                                   'extra', 'dim', 'unpainted', 'no_upper', 'turn'])
def test_yellow_casing_requires_both_lower_green_peaks_and_no_lit_upper_slot(fault):
    from ruralav.types import TrafficLamp

    image = np.full((360, 640, 3), 72, np.uint8)
    lamp = TrafficLamp((306, 150, 309, 157), .46 if fault == 'strong' else .24,
                       'yellow', 'arrow_left' if fault == 'turn' else 'unknown', True, 5.)
    for x in (307, 324):
        image[152:156, x] = (31, 149, 168)
        image[154, x] = (141, 250, 210)
    if fault == 'amber':
        image[153, 307] = (10, 232, 245)
    elif fault == 'red':
        image[151, 324] = (52, 123, 246)
    elif fault == 'above':
        image[151, 307] = image[154, 307]
        image[154, 307] = 65
    elif fault == 'offset':
        image[153, 324] = image[154, 324]
        image[154, 324] = 65
    elif fault == 'single':
        image[154, 324] = 72
    elif fault == 'extra':
        image[154, 312] = image[154, 307]
    elif fault == 'dim':
        image[154, 307] = (130, 219, 172)
    elif fault == 'unpainted':
        image[155, 324] = 80
    elif fault == 'no_upper':
        image[151, 307] = 146
    assert tl._paired_lower_flecks(image, lamp) == (fault == 'clear')


@pytest.mark.parametrize('fault', ['clear', 'edge', 'shift', 'red', 'amber', 'missing', 'dim', 'stale',
                                   'background', 'divider', 'reflection', 'no_red', 'mask', 'one_head'])
def test_fixed_column_switch_requires_both_lenses_extinguishing_and_both_lower_lenses_lit(fault):
    upper = ((290.5, 165.5), (311.5, 165.5))
    old = np.full((360, 640, 3), 45, np.uint8)
    for x in (290, 311):
        old[164:169:2, x] = (33, 156, 183)
        old[165, x] = (78, 171, 252)
    now = old.copy()
    for x in (290, 311):
        now[165, x] = (22, 40, 65)
        now[169, x] = (165, 253, 201)
        now[170, x] = (95, 150, 114)
    lower = [(x, y+4.) for x, y in upper]
    if fault == 'shift':
        lower[0] = (291.5, 169.5)
    elif fault == 'one_head':
        lower.pop()
    elif fault == 'edge':
        now = now[:, :312]
    elif fault == 'missing':
        now[169, 311] = 60
    elif fault == 'stale':
        now[165, 290] = old[165, 290]
    elif fault == 'background':
        now[167, 289] = 135
    elif fault == 'red':
        now[166, 289] = (73, 137, 250)
    elif fault == 'amber':
        now[167, 290] = (35, 209, 239)
    elif fault == 'divider':
        now[168, 311] = 80
    elif fault == 'reflection':
        now[170, 311] = old[170, 311]
    elif fault == 'dim':
        now[169, 290] = (152, 211, 190)
    elif fault == 'no_red':
        old[165, 290] = 70
    elif fault == 'mask':
        now[169, 312] = (140, 245, 158)
    faces = tl._red_faces(old, upper)
    assert tl._fixed_column_change(now, faces, lower) == (fault == 'clear')


@pytest.mark.parametrize('shift', [0, 1])
@pytest.mark.parametrize('fault', ['clear', 'weak', 'absent', 'middle', 'lower', 'side', 'green',
                                   'unpainted', 'one_rim', 'untracked', 'conflict', 'edge'])
def test_single_column_red_recheck_needs_two_complete_current_stacks(shift, fault):
    frame = np.full((480, 640, 3), 47, np.uint8)
    upper = ((301.5, 171.5), (323.5, 171.5))
    top = 171-shift
    for x, _ in upper:
        col = int(x)
        frame[170:172, col] = (42, 196, 242)
        frame[top, col] = (94, 187, 248)
        frame[top+1:top+5:2, col] = (18, 145, 169)
    frame[top, 323] = (98, 201, 246)
    if fault == 'weak':
        frame[top, 301] = (95, 197, 242)
    elif fault == 'absent':
        frame[top, 323] = 50
    elif fault == 'middle':
        frame[top+2, 301] = (18, 180, 201)
    elif fault == 'lower':
        frame[top+4, 323] = (80, 180, 155)
    elif fault == 'side':
        frame[top, 300] = (82, 140, 243)
    elif fault == 'green':
        frame[top+4, 324] = (130, 244, 164)
    elif fault == 'unpainted':
        frame[top+3, 323] = 115
    elif fault == 'one_rim':
        frame[170+shift, 301] = 80
    elif fault == 'edge':
        frame = frame[:, :324]
    from ruralav.types import TrafficLamp
    lights = [TrafficLamp((299, 169, 304, 178), .26, 'yellow', 'unknown', True, 9.)]
    faces = tl._red_faces(frame, upper) if fault != 'untracked' else ()
    if fault == 'conflict':
        lights.append(TrafficLamp((343, 167, 348, 176), .65, 'green', 'round', True, 3.))
    if fault not in ('untracked', 'conflict'):
        assert bool(tl._split_upper_columns(frame, upper)) == (fault == 'clear')
    if fault in ('clear', 'untracked', 'conflict'):
        observed = tl._simulator_heads(frame, lights, upper, allow_new_green=False,
                                       compact_pair_recheck=True, red_faces=faces)
        if fault == 'clear':
            assert observed == tuple((x, y-shift) for x, y in upper)
            assert [lamp.color for lamp in lights] == ['red', 'red']
        else:
            assert not observed
            assert lights[0].color == 'yellow'


def picture(phase):
    frame = np.full((480, 640, 3), 47, np.uint8)
    for x, y in HEADS:
        face = frame[int(y)-1:int(y)+6, x-1:x+1]
        face[::2] = (42, 181, 213)
        face[1::2] = (30, 90, 110)
        if phase == 'red':
            face[1] = (55, 173, 243)
            face[2] = (40, 206, 247)
        if phase == 'green':
            face[5] = (94, 200, 192)
            face[6] = (55, 225, 232)
        if phase == 'yellow':
            face[3] = (93, 187, 205)
            face[4] = (42, 224, 245)
    return frame


def detections():
    return [Obstacle(i, 'traffic light', .27, (x-1.8, y-1.5, x+1.8, y+6.5))
            for i, (x, y) in enumerate(HEADS)]


@pytest.mark.parametrize('mirror', (False, True))
@pytest.mark.parametrize('fault', ('clear', 'no_red', 'unlit', 'missing', 'shift', 'white', 'amber',
                                   'one_red', 'core', 'edge', 'no_band', 'old_lower', 'duplicate'))
def test_distant_pair_needs_two_matching_housings(mirror, fault):
    red, now = picture('red'), picture('green')
    if fault == 'missing':
        now[180, 294] = 50
    elif fault == 'shift':
        now = np.roll(now, 1, axis=0)
    elif fault == 'white':
        now[180, 315] = 240
    elif fault == 'amber':
        now[178, 314] = (60, 195, 225)
    elif fault == 'one_red':
        now[176, 294] = (20, 100, 255)
    elif fault == 'core':
        now[176, 316] = (30, 60, 235)
    elif fault == 'edge':
        now[177, 293] = 98
    elif fault == 'no_band':
        now[179, 295] = 40
    elif fault == 'old_lower':
        red[180, 315] = (80, 190, 110)
    elif fault == 'unlit':
        red = picture('off')
    elif fault == 'duplicate':
        now = red.copy()
    heads = HEADS
    if mirror:
        heads = tuple((640-x, y) for x, y in heads)
        red, now = red[:, ::-1], now[:, ::-1]
    faces = () if fault == 'no_red' else tl._red_faces(red, heads)
    assert (tl._sampled_pair_phase(now, heads, faces) == 'green') == (fault == 'clear')


@pytest.mark.parametrize('case', ('green', 'yellow', 'unseen', 'conflict', 'missing', 'replay',
                                  'turn', 'delay', 'stale_box', 'single', 'occluded', 'disabled'))
def test_pair_cannot_vote_without_fresh_red_then_four_matching_exposures(monkeypatch, case):
    monkeypatch.setattr(tl, 'classify_lamp', lambda *a: ('yellow', 'unknown', 8.))
    cfg = {'obstacles': {'traffic_lights': {'compact_pair_recheck': case != 'disabled'}}}
    reader = tl.TrafficLightRecognizer(cfg, 640, 480)
    lights = detections()
    if case == 'stale_box':
        lights[1].observation_age_s = .1
    if case == 'occluded':
        lights[0].wiper_overlap = .1
    if case == 'single':
        lights.pop()
    for i in range(4):
        s = reader.update(picture('red'), lights, .25*i)
    if case in ('single', 'occluded', 'stale_box', 'disabled'):
        assert not reader.sim_red_pending and s.state != 'red'
        return
    assert reader.sim_red_pending and s.state == 'red'
    if case == 'unseen':
        reader.reset()
    for i in range(4):
        now = picture('yellow' if case == 'yellow' else 'green')
        t = 1. + .25*i
        observed = lights[:1] if i % 2 else []
        if case == 'conflict' and i == 2:
            observed.append(Obstacle(3, 'traffic light', .75, (329, 174, 335, 188)))
        if case == 'missing' and i == 2:
            now[180, 294] = 0
        if case == 'replay' and i == 2:
            t -= .25
        if case == 'delay' and i >= 2:
            t += .36
        yaw = 18. if case == 'turn' and i == 2 else 0.
        s = reader.update(now, observed, t, yaw)
        assert (s.state == 'green') == (case == 'green' and i == 3)
    if case == 'yellow':
        assert s.state == 'yellow'
    if case == 'green':
        assert s.green_pair_frames == 4 and s.observation_age_s == 0.
    elif case != 'unseen':
        assert reader.sim_red_pending


def _distant_pair():
    heads = ((303., 190.5), (329.5, 190.5))
    before = np.full((480, 640, 3), 65, np.uint8)
    for x in (303, 329):
        before[189:194:2, x-1:x+1] = (23, 162, 195)
        before[190, x-1:x+1] = (91, 171, 253)
        before[194, x-1:x+1] = (35, 110, 130)
        before[195, x-1:x+1] = (45, 91, 110)
    before[190, 328] = (58, 131, 173)
    now = before.copy()
    for x in (303, 329):
        now[190, x-1:x+1] = (60, 83, 110)
        now[194, x-1:x+1] = (81, 184, 186)
        now[195, x-1:x+1] = ((116, 198, 181), (142, 248, 209))
    return heads, before, now


@pytest.mark.parametrize('fault', ['clear', 'one', 'shift', 'unchanged', 'old_green', 'lost_red',
                                   'middle', 'upper', 'other_red', 'rim', 'glare', 'neighbour',
                                   'no_halo', 'background', 'wrong_row', 'cropped'])
def test_one_saturated_pixel_requires_two_independent_aperture_changes(fault):
    upper, red, now = _distant_pair()
    lower = [(303.5, 195.5), (329.5, 195.5)]
    if fault == 'one':
        now[195, 329] = 50
    elif fault == 'shift':
        now = np.roll(now, 1, axis=1)
    elif fault == 'unchanged':
        now = red.copy()
    elif fault == 'old_green':
        red[195, 303] = now[195, 303]
    elif fault == 'lost_red':
        red[190, 329] = 50
    elif fault == 'middle':
        now[192, 302] = (60, 205, 245)
    elif fault == 'upper':
        now[190, 329] = red[190, 329]
    elif fault == 'other_red':
        now[189, 304] = red[189, 304] = (50, 92, 245)
    elif fault == 'rim':
        now[191, 329] = red[191, 329] = 62
    elif fault == 'glare':
        now[195, 303] = 250
    elif fault == 'neighbour':
        now[195, 328] = red[195, 328]
    elif fault == 'no_halo':
        now[194, 303] = red[194, 303]
    elif fault == 'background':
        now[192, 330] = 105
    elif fault == 'wrong_row':
        lower[0] = (303.5, 194.5)
    elif fault == 'cropped':
        now = now[:195]
    assert tl._single_pixel_switch(now, tl._red_faces(red, upper), lower) == (fault == 'clear')


@pytest.mark.parametrize('case', ['clear', 'duplicate', 'conflict', 'turn', 'missing', 'gap', 'reset'])
def test_single_pixel_change_uses_normal_four_frame_vote(monkeypatch, case):
    _, red, now = _distant_pair()
    monkeypatch.setattr(tl, 'classify_lamp', lambda *a: ('yellow', 'unknown', 8.))
    lights = [Obstacle(i, 'traffic light', .32, (x-2, 188, x+2, 197)) for i, x in enumerate((303, 329))]
    reader = tl.TrafficLightRecognizer({'obstacles': {'traffic_lights': {}}}, 640, 480)
    for i in range(4):
        stop = reader.update(red, lights, .25*i)
    assert stop.state == 'red' and reader.sim_red_pending
    if case == 'reset':
        reader.reset()
    for i in range(9):
        t = 1.+.25*i
        view, boxes, yaw = now.copy(), [], 0.
        if case == 'gap' and i >= 2:
            t += .42
        if i == 2:
            if case == 'duplicate':
                t -= .25
            elif case == 'conflict':
                boxes.append(Obstacle(5, 'traffic light', .8, (311, 188, 318, 201)))
            elif case == 'turn':
                yaw = 20.
            elif case == 'missing':
                view[195, 303] = 35
        signal = reader.update(view, boxes, t, yaw)
        if case == 'clear':
            assert (signal.state == 'green') == (i >= 3)
            if i >= 3:
                assert signal.raw_state == 'green' and signal.observation_age_s == 0.
        elif i <= 3:
            assert signal.state != 'green'


@pytest.mark.parametrize('case', ['valid', 'only_one', 'occluded', 'missing_slot', 'lost_core',
                                  'glare', 'ambiguous', 'stale', 'no_reference', 'dark_prior', 'green'])
def test_split_upper_lenses_need_two_independent_boxes_and_current_dark_slots(case):
    heads = ((300, 181.5), (325, 181.5))
    before = np.full((480, 640, 3), 66, np.uint8)
    now = before.copy()
    lamps, detections = [], []
    for index, (x, _) in enumerate(heads):
        before[181, x-1:x+1] = (80, 181, 252)
        u = x+index
        now[180:182, u-1:u+1] = (85, 161, 218) if index else (87, 180, 251)
        now[180, u] = (79, 180, 239) if index else (82, 172, 253)
        now[182:187:2, u-1:u+1] = (26, 169, 193)
        box = (x-2., 179.5, x+2., 188.)
        lamps.append(tl.TrafficLamp(box, .32, 'yellow', 'unknown', True, 8.))
        detections.append(Obstacle(index, 'traffic light', .32, box))
    if case == 'only_one':
        detections.pop()
    elif case == 'stale':
        detections[0].observation_age_s = .1
    elif case == 'occluded':
        detections[1].wiper_overlap = .5
    elif case == 'missing_slot':
        now[183, 326] = (74, 174, 226)
    elif case == 'lost_core':
        now[181, 300] = 40
    elif case == 'glare':
        now[180, 326] = 245
    elif case == 'ambiguous':
        now[180:182, 324] = (88, 177, 250)
    elif case == 'dark_prior':
        before[181, 299] = 40
    elif case == 'green':
        now[185, 326] = (160, 253, 198)
    faces = () if case == 'no_reference' else tl._red_faces(before, heads)
    found = tl._split_upper_pair(now, faces, lamps, detections)
    assert bool(found) == (case == 'valid')
    assert all(l.color == ('red' if found else 'yellow') for l in lamps)
    if found:
        assert found == ((300, 181.), (326, 181.))


@pytest.mark.parametrize('mirror', (False, True))
@pytest.mark.parametrize('fault', ('clear', 'one', 'middle', 'red', 'glare', 'old_green',
                                   'off', 'shift', 'divider', 'weak', 'single', 'moved'))
def test_level_lower_discs_need_independent_changes_on_offset_upper_rows(mirror, fault):
    heads = ((299.5, 178.), (339., 179.))
    lower = ((300., 186.), (339., 186.))
    red = np.full((480, 640, 3), 65, np.uint8)
    for x, y in ((300, 178), (339, 179)):
        red[y-1:y+1, x-1:x+1] = (89, 170, 252)
        red[180:184:3, x-1:x+1] = (17, 173, 194)
    now = red.copy()
    for x, y in ((300, 178), (339, 179)):
        now[y-1:y+1, x-1:x+1] = 65
        now[185:187, x-1:x+1] = (160, 252, 211)
    now[185, 299] = (190, 244, 227)
    now[186, 300] = (110, 220, 225)
    if fault == 'one':
        now[185:187, 338:340] = 65
    elif fault == 'middle':
        now[183, 338] = (84, 198, 245)
    elif fault == 'red':
        now[178, 299] = red[178, 299]
    elif fault == 'glare':
        now[186, 300] = 250
    elif fault == 'old_green':
        red[185, 299] = now[185, 299]
    elif fault == 'off':
        red[178, 338:340] = 75
    elif fault == 'shift':
        now = np.roll(now, 1, axis=0)
    elif fault == 'divider':
        red[180, 300] = now[180, 300] = 45
    elif fault == 'weak':
        now[185, 300] = (187, 249, 230)
    elif fault == 'single':
        lower = lower[:1]
    elif fault == 'moved':
        lower = ((301., 186.), lower[1])
    if mirror:
        heads, lower = (tuple((640-x, y) for x, y in pair) for pair in (heads, lower))
        red, now = red[:, ::-1], now[:, ::-1]
    assert tl._offset_apertures(now, tl._red_faces(red, heads), lower) == (fault == 'clear')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('fault', ['clear', 'two_rows', 'unlit', 'missing', 'unchanged',
                                  'shift', 'cap', 'conflict', 'glare', 'weak', 'middle',
                                  'old_green', 'divider', 'single', 'cropped', 'wrong_column'])
def test_mixed_centroids_preserve_both_stationary_discs(mirror, fault):
    heads = [(300., 182.), (335., 181.5)]
    lower = [(300., 188.5), (335., 188.)]
    red = np.full((480, 640, 3), 62, np.uint8)
    for x in (300, 335):
        red[181:183, x-1:x+1] = (93, 171, 251)
        red[183:187:3, x-1:x+1] = (24, 164, 192)
    red[182, 334:336] = (78, 142, 207)
    now = red.copy()
    for x in (300, 335):
        now[181:183, x-1:x+1] = 62
        now[187:189, x-1:x+1] = (132, 249, 212)
    now[187, 300] = (107, 191, 183)
    if fault == 'two_rows':
        lower[0] = (300., 188.)
        now[187, 300] = (123, 244, 206)
    elif fault == 'unlit':
        red[181, 300] = 62
    elif fault == 'missing':
        now[188, 334] = 62
    elif fault == 'unchanged':
        now[181, 334] = red[181, 334]
    elif fault == 'shift':
        now = np.roll(now, 1, axis=1)
    elif fault == 'cap':
        red[182, 335] = 62
    elif fault == 'conflict':
        now[184, 336] = (31, 51, 205)
    elif fault == 'glare':
        now[188, 299] = 250
    elif fault == 'weak':
        now[188, 299] = (145, 232, 211)
    elif fault == 'middle':
        red[184, 334] = now[184, 334] = (35, 150, 163)
    elif fault == 'old_green':
        red[187, 335] = now[187, 335]
    elif fault == 'divider':
        now[183, 299] = 62
    elif fault == 'single':
        lower.pop()
    elif fault == 'cropped':
        now = now[:188]
    elif fault == 'wrong_column':
        lower[1] = (334., 188.)
    if mirror:
        heads, lower = ([(640-x, y) for x, y in pair] for pair in (heads, lower))
        red, now = red[:, ::-1], now[:, ::-1]
    found = tl._offset_apertures(now, tl._red_faces(red, heads), lower)
    assert found == (fault in ('clear', 'two_rows'))


@pytest.mark.parametrize("mirror", (False, True))
@pytest.mark.parametrize("case", ("clear", "adjacent", "rim", "white", "shift", "crop", "ambiguous",
                                  "red", "dark", "off", "glow", "middle", "divider", "miss"))
def test_narrow_discs_register_on_the_unchanged_middle_slot(mirror, case):
    upper = [(304.5, 180.), (332.5, 179.5)]
    cores = [(304.5, 185.), (331.5, 185.)]
    red = np.full((480, 640, 3), 65, np.uint8)
    red[179, [304, 332]] = (80, 177, 250)
    red[179, 331] = (90, 145, 220)
    red[181, [304, 331]] = (22, 137, 165)
    red[183, [304, 331]] = (35, 191, 218)
    now = red.copy()
    now[179, [304, 331, 332]] = 63
    now[184:186, [304, 331]] = (143, 239, 210)
    if case == "adjacent":
        red[179, 331] = 65
    elif case == "rim":
        now[181, 331] = 135
    elif case == "white":
        now[184, 304] = 248
    elif case == "shift":
        now = np.roll(now, 1, axis=0)
    elif case == "crop":
        now = now[:185]
    elif case == "ambiguous":
        now[184:186, 332] = now[184:186, 331]
    elif case == "red":
        now[179, 332] = red[179, 332]
    elif case == "dark":
        red[179, 304] = 75
    elif case == "off":
        now[184:186, 331] = 65
    elif case == "glow":
        red[185, 331] = now[185, 331]
    elif case == "middle":
        red[182, 304] = now[182, 304] = (11, 220, 247)
    elif case == "divider":
        red[181, 304] = now[181, 304] = 65
    elif case == "miss":
        now[185, 304] = 65
    if mirror:
        upper, cores = ([(640-x, y) for x, y in pair] for pair in (upper, cores))
        red, now = red[:, ::-1], now[:, ::-1]
    received = tl._vertical_disc_cores(now, tl._red_faces(red, upper))
    assert received == (tuple(sorted(cores)) if case == 'clear' else ())


@pytest.mark.parametrize('fault', ('valid', 'one', 'missing', 'rim', 'yellow', 'green', 'dark',
                                   'shift', 'flare', 'crop', 'span', 'offset'))
def test_soft_upper_pair_requires_both_current_stop_stacks(fault):
    im = np.full((480, 640, 3), 63, np.uint8)
    heads = [(302., 189.5), (328.5, 190.)]
    for x in (302, 328):
        im[189, x-1:x+1] = (81, 166, 237)
        im[191:194:2, x] = (18, 152, 194)
    if fault == 'one':
        im[189, 301:303] = 65
    elif fault == 'missing':
        im[189, 327] = 65
    elif fault == 'rim':
        im[191, 328] = 65
    elif fault == 'yellow':
        im[192, 302] = (50, 217, 253)
    elif fault == 'green':
        im[194, 328] = (145, 255, 201)
    elif fault == 'dark':
        im[189, 327:329] = (38, 115, 201)
    elif fault == 'shift':
        im = np.roll(im, -1, axis=0)
    elif fault == 'flare':
        im[192, 327] = 245
    elif fault == 'crop':
        im = im[:194]
    elif fault == 'span':
        heads[1] = (337., 190.)
    elif fault == 'offset':
        heads[0] = (302., 187.5)
    assert bool(tl._soft_upper_pair(im, heads)) == (fault == 'valid')


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", ["clear", "missing", "stale", "red", "middle", "rim", "glare",
                                   "jitter", "dark", "neighbour", "cropped", "unpaired"])
def test_registered_columns_require_the_same_three_apertures(mirror, fault):
    heads = [(301.5, 180.5), (328., 180.)]
    cores = [(301.5, 185.5), (327.5, 185.5)]
    red = np.full((480, 640, 3), 63, np.uint8)
    now = red.copy()
    for x, side in ((301, -1), (327, 1)):
        red[179:181, [x, x+side]] = (91, 175, 250)
        now[179:181, [x, x+side]] = (58, 96, 112)
        red[181:184:2, x] = now[181:184:2, x] = (37, 166, 185)
        now[184:186, x+side] = (78, 172, 192)
        now[184, x] = (115, 194, 177)
        now[185, x] = (154, 249, 204)
    if fault == "missing":
        now[185, 327] = 63
    elif fault == "stale":
        red[184, 301] = now[184, 301]
    elif fault == "red":
        now[180, 327] = red[180, 327]
    elif fault == "middle":
        now[182, 301] = (25, 200, 245)
    elif fault == "rim":
        red[181, 301] = now[181, 301] = 63
    elif fault == "glare":
        now[185, 327] = 250
    elif fault == "jitter":
        now = np.roll(now, 1, axis=0)
    elif fault == "dark":
        red[180, 327] = 63
    elif fault == "neighbour":
        now[179, 328] = red[179, 328]
    elif fault == "cropped":
        now = now[:185]
    elif fault == "unpaired":
        cores.pop()
    if mirror:
        heads, cores = ([(640-x, y) for x, y in pair] for pair in (heads, cores))
        red, now = red[:, ::-1], now[:, ::-1]
    assert tl._registered_column_switch(now, tl._red_faces(red, heads), cores) == (fault == "clear")


@pytest.mark.parametrize('fault', ('valid', 'tall', 'no_halo', 'lone', 'weak', 'amber', 'shift',
                                   'upper', 'stale', 'no_rim', 'old_green', 'white'))
def test_blended_lower_pixel_requires_extinction_in_both_columns(fault):
    heads = [(306.5, 180.5), (333.5, 180.5)]
    lower = [(306., 185. if fault == 'tall' else 185.5), (333.5, 185.5)]
    red = np.full((480, 640, 3), 71, np.uint8)
    for x in (306, 333):
        red[179, x-1:x+1] = (50, 185, 223)
        red[180, x-1:x+1] = (79, 155, 231)
        red[180, x] = (87, 169, 252)
        red[181:184:2, x-1:x+1] = (23, 148, 170)
        red[184, x-1:x+1] = (36, 114, 146)
    now = red.copy()
    for x in (306, 333):
        now[179, x-1:x+1] = (33, 131, 171)
        now[180, x-1:x+1] = (57, 89, 104)
        now[184, x-1:x+1] = (108, 230, 211)
        now[185, x] = (172, 254, 211)
        now[185, x-1] = (117, 226, 199) if x == 306 else (116, 163, 157)
    if fault == 'no_halo':
        now[179, 333] = red[179, 333]
    elif fault == 'lone':
        now[185, 305] = 65
    elif fault == 'weak':
        now[185, 333] = (121, 230, 204)
    elif fault == 'amber':
        now[182, 332] = (27, 210, 250)
    elif fault == 'shift':
        now = np.roll(now, 1, axis=1)
    elif fault == 'upper':
        now[180, 333] = red[180, 333]
    elif fault == 'stale':
        red[180, 332] = now[180, 332]
    elif fault == 'no_rim':
        now[183, 306] = red[183, 306] = 64
    elif fault == 'old_green':
        red[185, 333] = now[185, 333]
    elif fault == 'white':
        now[185, 306] = 255
    assert tl._single_pixel_switch(now, tl._red_faces(red, heads), lower) == (fault in ('valid', 'tall'))
