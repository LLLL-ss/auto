"""Camera-only evidence for stopping and releasing a signal wait."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, classify_lamp
from ruralav.planning.advisory import AdvisoryFSM
from test_clipped_queue import dim_pair
from test_compact_signal_pair import camera_profiles
from test_traffic_light import YELLOW, camera, housing, light, ok_road, road_image


def sunlit_pair(green, widths=(2, 1), fault=None):
    # Downsampling leaves two red rows but just one green row. The
    # one-column head has a half-pixel centre, the other an integer centre.
    image = np.full((480, 640, 3), 48, np.uint8)
    for x, width in zip((305, 330), widths):
        face = image[202:209, x:x+width]
        image[202:209, x-1] = (5, 211, 241)
        face[[2, 4, 6]] = (20, 208, 244)
        face[3] = (52, 71, 89)
        face[:2] = (68, 95, 124) if green else (82, 169, 255)
        face[5] = (166, 255, 205) if green else (67, 88, 93)
    boxes = [light((303, 201, 308, 210), .52)]
    if green:
        if fault == 'missing':
            image[207, 330:332] = 48
        if fault == 'partial':
            image[207, 306] = 48
        if fault == 'shift':
            image[:, 327:335] = np.roll(image[:, 327:335], 1, axis=1)
        if fault == 'edge':
            image[206, 329] = 26
        if fault in ('red', 'faint_red'):
            image[202, 330] = (5, 23, 133) if fault == 'faint_red' else (82, 169, 255)
        if fault in ('amber', 'faint_amber', 'glare'):
            image[205, 305] = {'amber': (5, 166, 225), 'faint_amber': (0, 97, 135),
                               'glare': (225,)*3}[fault]
        if fault == 'conflict':
            image[204:207, 316:319] = YELLOW
            boxes.append(light((315, 201, 320, 210), .9))
    return image, boxes


@pytest.mark.parametrize('widths', [(1, 2), (2, 1)])
def test_two_stationary_housings_can_change_phase_with_one_row_of_lower_light(widths):
    for cfg in camera_profiles():
        reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
        for i in range(12):
            image, boxes = sunlit_pair(i >= 5, widths)
            t = i*.28
            signal = reader.update(image, boxes, t)
            if i == 4:
                assert signal.state == signal.raw_state == 'red'
            if i >= 8:
                assert signal.state == signal.raw_state == 'green'
                assert signal.observation_age_s == 0.
            advice = fsm.update(ok_road(), [], t, True, signal, 0.)
            assert advice.state == ('CRUISE' if i >= 8 else 'WAIT')


@pytest.mark.parametrize('fault', ['missing', 'partial', 'shift', 'edge', 'red', 'faint_red', 'amber',
                                   'faint_amber', 'glare', 'conflict', 'turn', 'gap', 'occluded', 'two_points'])
def test_incomplete_or_conflicting_phase_changes_keep_the_wait(fault):
    cfg = next(camera_profiles())
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(10):
        image, boxes = sunlit_pair(i >= 5, (1, 1) if fault == 'two_points' else (2, 1), fault)
        if i == 7 and fault == 'occluded':
            image.fill(48)
        t = i*.23 + (.6 if fault == 'gap' and i >= 5 else 0.)
        signal = reader.update(image, boxes, t, 18. if fault == 'turn' and i == 7 else 0.)
        if i == 4:
            assert signal.state == 'red'
        assert signal.state != 'green'
        assert fsm.update(ok_road(), [], t, True, signal, 0.).state == 'WAIT'


@pytest.mark.parametrize('interval', [.18, .34])
def test_first_confirmed_yellow_keeps_the_current_measured_bar(interval):
    cam = camera()
    lamp, box = housing(YELLOW)
    for cfg in camera_profiles():
        reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
        for i in range(5):
            t = i*interval
            image = road_image(cam, stop_line_m=14.-2.*t)
            image[:300] = lamp[:300]
            signal = reader.update(image, [light(box)], t, 0., cam.fx)
            reader.locate_stop(signal, image, cam, [], t, offset_m=.8)
            advice = fsm.update(ok_road(), [], t, True, signal, 2., corridor_verified=True)
            if i < 3:
                assert signal.state == 'none' and signal.stop is None and not signal.stop_measured
                assert advice.state == 'CRUISE'
            else:
                assert signal.state == signal.raw_state == 'yellow'
                assert signal.stop_measured and signal.stop.kind == 'stop_line'
                assert signal.stop.distance_m == pytest.approx(13.2-2.*t, abs=.2)
                assert advice.state == 'SLOW'


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (75, 112, 134), (15, 180, 230), (222,)*3])
def test_reflected_corner_of_dark_cabinet_cannot_replace_lamp_diameter(mirror, lens):
    reader = TrafficLightRecognizer(next(camera_profiles()), 640, 480)
    image = dim_pair('red')
    chip = image[182:208, 347:359]
    chip[:3, 1] = (114, 161, 169)
    chip[0, 2] = (154, 207, 210)
    chip[5:10, 0] = chip[7:11, 1] = (125, 173, 179)
    chip[16::2, -1] = (95, 107, 125)
    chip[17, 5] = (182, 190, 190)
    if lens:
        chip[13, 5] = lens
    if mirror:
        chip[:] = chip[:, ::-1].copy()
    anchor = light((286, 207, 290, 217), .84)
    corner = light((347, 182, 359, 208), .42)
    for i in range(5):
        signal = reader.update(image, [anchor, corner], .18*i, fx=268.5)
    assert signal.state == 'red'
    assert signal.light_distance_m < 15. if lens else signal.light_distance_m > 30.
    assert signal.lamps[1].color == ('yellow' if lens else 'off')


@pytest.mark.parametrize('fault', [None, 'single', 'red', 'amber', 'no_rim', 'shift', 'expired', 'pending'])
def test_both_lit_stacks_can_rise_together_after_a_confirmed_departure(fault):
    reader = TrafficLightRecognizer(next(camera_profiles()), 640, 480)
    anchor = light((286., 207., 290., 217.), .84)
    for i in range(5):
        signal = reader.update(dim_pair('red'), [anchor], .17*i)
    assert signal.state == 'red'
    if fault != 'pending':
        for i in range(5, 10):
            signal = reader.update(dim_pair('green'), [], .17*i)
        assert signal.state == 'green'
    image = np.roll(dim_pair('green'), -3, axis=0)
    if fault == 'single':
        image[210:212, 316:318] = 45
    if fault in ('red', 'amber'):
        image[207, 317] = (15, 20, 252) if fault == 'red' else YELLOW
    if fault == 'no_rim':
        image[204:210, 316:318] = 45
    if fault == 'shift':
        image = np.roll(image, -3, axis=0)
    t = (i+1)*.17 + (.6 if fault == 'expired' else 0.)
    signal = reader.update(image, [], t)
    assert (signal.raw_state == 'green') == (fault is None)
    if not fault:
        assert signal.observation_age_s == 0. and signal.green_pair_frames == 4


@pytest.mark.parametrize('fault', [None, 'missing', 'side', 'red', 'amber', 'faint', 'glare'])
def test_distant_lower_pixels_explain_a_dull_rim_without_granting_green(fault):
    image = np.full((480, 640, 3), 25, np.uint8)
    for x, side in ((304, -1), (322, 1)):
        image[220:225, x+side] = (20, 120, 153)
        image[221, x] = (0, 121, 155)
        image[223, x] = (165, 254, 207)
        image[224, x] = (27, 115, 144)
    if fault == 'missing':
        image[223, 322] = 25
    if fault == 'side':
        image[222, 323] = 25
    if fault in ('red', 'amber', 'faint', 'glare'):
        image[222, 304] = {'red': (10, 10, 255), 'amber': YELLOW, 'faint': (0, 97, 135),
                           'glare': (225,)*3}[fault]
    reader = TrafficLightRecognizer({}, 640, 480)
    for i in range(5):
        signal = reader.update(image, [light((302, 220, 306, 227), .23)], i*.18)
        assert signal.raw_state == ('yellow' if fault else 'none')
        assert signal.state != 'green'


@pytest.mark.parametrize('width,height', [(6, 10), (7, 11), (8, 13)])
@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (75, 112, 134), (10, 183, 240), (225,)*3])
def test_colour_on_the_padded_edge_of_a_dark_sign_vs_a_real_start_veto(width, height, mirror, lens):
    image = np.full((480, 640, 3), 95, np.uint8)
    x, y = 289, 164
    patch = image[y-2:y+height+2, x-2:x+width+2]
    patch[2:-2, 2:-2] = 24
    patch[4:height+2, 1] = (120, 167, 175)
    patch[:3, 5] = (99, 150, 160)
    patch[[5, 7], 2] = (105, 160, 163)
    patch[2+height//2+1, 2] = (178, 217, 219)
    patch[height+1, 2] = (111, 176, 174)
    if lens is not None:
        patch[2+height//2, 2+width//2] = lens
    if mirror:
        patch[:] = patch[:, ::-1].copy()
    lamp = light((x, y, x+width, y+height), .23)
    cfg = next(camera_profiles())
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(6):
        signal = reader.update(image, [lamp] if i == 0 else [], i*.18)
        assert signal.raw_state == ('yellow' if i == 0 and lens else 'none')
        advice = fsm.update(ok_road(), [], i*.18, True, signal, 0.)
        assert advice.state == ('WAIT' if lens else 'CRUISE')


def reflected_post(width, mirror=False, lens=None):
    image = np.full((480, 640, 3), 95, np.uint8)
    x, y, height = 276, 180, 19
    patch = image[y-2:y+height+2, x-2:x+width+2]
    post = patch[2:-2, 2:-2]
    post[:] = 25
    post[:, 1] = post[:, -1] = 100
    post[0, 4:6] = (102, 148, 160)
    post[:4, -1] = 230
    post[1, 1] = 214
    post[9:14, 0] = 199
    post[-1, 2:4] = (85, 105, 127)
    patch[:2, :8] = (108, 154, 155)
    patch[2:10, 0] = (88, 155, 164)
    if lens is not None:
        post[9, width//2] = lens
    if mirror:
        patch[:] = patch[:, ::-1].copy()
    return image, light((x, y, x+width, y+height), .28)


@pytest.mark.parametrize('width', [6, 7])
@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (75, 112, 134), (10, 183, 240), (225,)*3, (10, 10, 215)])
def test_padded_reflection_forming_a_false_arrow_cannot_latch_a_start(width, mirror, lens):
    image, box = reflected_post(width, mirror, lens)
    if not lens and width == 7:
        assert classify_lamp(image, box.box)[:2] == ('yellow', 'arrow_up')
    cfg = next(camera_profiles())
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(6):
        signal = reader.update(image, [box] if i == 0 else [], i*.18)
        assert signal.raw_state == ('yellow' if i == 0 and lens else 'none')
        assert fsm.update(ok_road(), [], i*.18, True, signal, 0.).state == ('WAIT' if lens else 'CRUISE')


@pytest.mark.parametrize('edge', [0, -1])
@pytest.mark.parametrize('lens', [(75, 112, 134), (225,)*3, (10, 10, 215)])
@pytest.mark.parametrize('height', [11, 19])
def test_a_clipped_stop_core_at_the_edge_of_the_middle_slot_still_vetoes_go(height, lens, edge):
    if height == 19:
        image, box = reflected_post(7)
    else:
        image = np.full((480, 640, 3), 95, np.uint8)
        box = light((271, 180, 278, 191), .23)
        image[180:191, 271:278] = 24
        image[180:191, 270] = (120, 167, 175)
        image[178:180, 272:275] = (99, 150, 160)
        image[[182, 185], 271] = (105, 160, 163)
    x, y, right, bottom = map(round, box.box)
    image[y:bottom, x:right][height//2, edge] = lens
    signal = TrafficLightRecognizer({}, 640, 480).update(image, [box], 0.)
    assert signal.raw_state in ('red', 'yellow')
