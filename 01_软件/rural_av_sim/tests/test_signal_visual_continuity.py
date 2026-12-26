"""Shared camera regressions for distant stop lamps and fresh phase changes."""
import cv2
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, _simulator_heads
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach, front_pair
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import dim_pair
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import light, ok_road


def printed_surface(kind):
    image = np.full((480, 640, 3), 28, np.uint8)
    x, y = 305, 181
    if kind in ('red', 'yellow'):
        patch = image[y:y+28, x:x+13]
        patch[:] = (47, 55, 100)
        patch[0, 5:8] = 230
        if kind == 'yellow':
            patch[13:] = (38, 76, 105)
            patch[16:19, 3:8] = (75, 108, 134)
        else:
            patch[5:11, 2:4] = (85, 98, 132)
    elif kind == 'pale':
        patch = image[y:y+15, x:x+7]
        patch[:] = (85, 126, 165)
        patch[:, :2] = 222
        patch[10, 2:5] = 127
        patch[:4, 2:4] = (60, 67, 165)
    else:
        # A narrow stripe and a bottom border merge into an apparent arrow.
        patch = image[y:y+23, x:x+11]
        patch[:] = 142
        patch[:, 0] = (65, 82, 111)
        patch[-5:, :] = (91, 126, 143)
        patch[:6, 2:7] = (65, 92, 113)
        patch[6:18, 1:5] = (75, 95, 115)
        patch[-11:, 0] = (86, 109, 129)
        patch[-3:, -1] = 224
    h, w = patch.shape[:2]
    return image, light((x, y, x+w, y+h), .29)


@pytest.mark.parametrize('size', [(3, 7), (4, 6), (4, 7), (6, 10)])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (75, 112, 134), (20, 175, 225), (225,)*3])
def test_amber_in_padding_and_pale_borders_cannot_veto_a_start_without_a_lens(size, lens):
    image = np.full((480, 640, 3), 95, np.uint8)
    w, h = size
    box = light((258, 220, 258+w, 220+h), .23)
    image[218:222+h, 256:260+w] = (87, 129, 164)
    patch = image[220:220+h, 258:258+w]
    patch[:] = (154, 178, 190)
    patch[:, -1] = (149, 182, 198)
    patch[1:3, 1:-1] = 85
    patch[-2, 1:-1] = (61, 65, 159)
    if lens:
        patch[h//2, w//2] = lens
    cfg = profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(5):
        signal = reader.update(image, [box], i*.18)
        advice = fsm.update(ok_road(), [], i*.18, True, signal, 0., corridor_verified=True)
        assert signal.raw_state == ('yellow' if lens else 'none')
        assert advice.state == ('WAIT' if lens else 'CRUISE')


@pytest.mark.parametrize('kind', ['red', 'yellow', 'pale', 'border'])
@pytest.mark.parametrize('lens', [None, 'dim', 'bright', 'white'])
def test_full_height_print_does_not_start_a_wait_but_an_aperture_still_does(kind, lens):
    cfg = profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    image, box = printed_surface(kind)
    if lens:
        x, y, u, v = map(int, box.box)
        red = kind == 'red'
        color = {'dim': (0, 40, 135) if red else (0, 97, 135), 'white': (225,)*3,
                 'bright': (20, 50, 245) if red else (25, 180, 225)}[lens]
        cv2.circle(image, ((x+u)//2, (y+v)//2), 1, color, -1)
    for i in range(5):
        signal = reader.update(image, [box], .18*i)
        advice = fsm.update(ok_road(), [], .18*i, True, signal, 0., corridor_verified=True)
        assert signal.raw_state == (('red' if kind == 'red' else 'yellow') if lens else 'none')
        assert advice.state == ('WAIT' if lens else 'CRUISE')


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('variant', ['strip', 'gap', 'two_tone', 'lens', 'dim', 'white'])
def test_a_thin_vertical_reflection_is_not_the_diameter_of_a_confirmed_red_pair(path, variant):
    cfg = profile(path)
    reader, tracker = TrafficLightRecognizer(cfg, 640, 480), VisualApproach()
    _, lane, _ = _approach_fixture()
    image = dim_pair('red')
    anchor = light((286., 207., 290., 217.), .84)
    # A single ochre column spans most of a small adjacent housing. Closing
    # the mask bridges a pale interruption and yields a six-pixel long blob.
    x, y = 274, 216
    box = light((x, y, x+4, y+9), .29)
    image[y+2:y+8, x:x+4] = 105
    image[y+2:y+8, x+1] = (21, 118, 156)
    if variant == 'gap':
        image[y+3, x+1] = 125
        image[y+2:y+4, x-2] = (49, 130, 175)
    if variant == 'two_tone':
        image[y:y+9, x:x+4] = 25
        image[y:y+5, x+1] = (124, 188, 229)
        image[y:y+5, x+2] = (2, 127, 158)
        image[y+1, x+1:x+3] = 90
    if variant in ('lens', 'dim', 'white'):
        image[y+4, x+2] = {'lens': (25, 180, 225), 'dim': (0, 97, 135), 'white': (222,)*3}[variant]
    for i in range(4):
        signal = reader.update(image, [anchor, box], i*.16, fx=CAM.fx)
        tracker.update(image, CAM, lane, signal, i*.16, 2.7, True, False)
    assert signal.state == signal.raw_state == 'red'
    assert signal.lamps[1].color == 'yellow'
    signal.stop = tracker.current
    advice = AdvisoryFSM(cfg).update(ok_road(), [], .48, True, signal, 2.7, corridor_verified=True)
    if variant in ('strip', 'gap', 'two_tone'):
        assert signal.light_distance_m > 25.
        assert front_pair(signal, CAM, 'red', image)
        assert advice.state == 'SLOW'
    else:
        assert signal.light_distance_m < 15.
        assert not front_pair(signal, CAM, 'red', image)
        assert advice.state == 'WAIT'


def lower_lenses(mirror=False):
    image = np.full((480, 640, 3), 24, np.uint8)
    for x in (293, 319):
        # Two-row green with a wider upper row. The divider lies above
        # the short leg and the lower rim is in sunlight.
        image[212, x+1] = (0, 117, 155)
        image[214, x:x+2] = (0, 119, 151)
        image[215, x:x+2] = (166, 253, 203)
        image[216, x] = (155, 255, 206)
        image[217, x] = (109, 171, 219)
        if mirror:
            image[210:218, x:x+2] = image[210:218, x:x+2][:, ::-1].copy()
    return image


@pytest.mark.parametrize('variant', ['clear', 'shadow', 'level', 'bright', 'dim', 'white', 'single', 'turn'])
@pytest.mark.parametrize('mirror', [False, True])
def test_only_a_lower_two_tone_edge_can_be_separated_from_the_tracked_group(variant, mirror):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    reader.state, reader.sim_red_pending = 'red', True
    reader.seen_t = reader.last_t = 0.
    reader.sim_red_heads = (0., ((294., 211.), (320., 211.)))
    image = lower_lenses()
    y = 210 if variant == 'level' else 217
    chip = image[y:y+9, 279:284]
    chip[1:7, 2] = (0, 123, 161)
    chip[1:6, 1] = (117, 188, 213)
    chip[2, 1] = 124
    if variant == 'shadow':
        chip[4, 1] = (103, 180, 199)
    if variant in ('bright', 'dim', 'white'):
        chip[4, 2] = {'bright': (15, 200, 245), 'dim': (0, 97, 135), 'white': (225,)*3}[variant]
    if variant == 'single':
        image[215:217, 319:321] = 15
    if mirror:
        chip[:] = chip[:, ::-1].copy()
    for i in range(1, 6):
        signal = reader.update(image, [light((279, y, 284, y+9), .3)], i*.18, 18. if variant == 'turn' else 0.)
        assert (signal.state == 'green') == (variant in ('clear', 'shadow') and i >= 4)


@pytest.mark.parametrize('defect', ['clear', 'lower_rim', 'top', 'divider', 'amber', 'lower', 'shift', 'untracked'])
def test_a_tracked_top_lamp_can_lose_its_cap_but_not_its_stack(defect):
    image = np.full((480, 640, 3), 100, np.uint8)
    prior = ((296., 212.5), (321., 212.5))
    for x in (295, 320):
        image[212, x:x+2] = (76, 162, 254)
        image[213, x] = (0, 120, 150)
        image[214:218, x:x+2] = 20
    if defect in ('top', 'divider'):
        image[212 if defect == 'top' else 213, 320:322] = 20
    if defect == 'lower_rim':
        image[213, 320:322] = 20
        image[216, 320:322] = (0, 120, 150)
    if defect == 'amber':
        image[214, 320] = (0, 180, 240)
    if defect == 'lower':
        image[217, 320] = (176, 255, 205)
    if defect == 'shift':
        image = np.roll(image, 7, axis=1)
    lamps = []
    pair = _simulator_heads(image, lamps, None if defect == 'untracked' else prior,
                            compact_pair_recheck=True)
    assert bool(pair) == (defect in ('clear', 'lower_rim'))
    assert all(lamp.color == 'red' for lamp in lamps)


def test_green_transition_uses_tracked_cores_when_a_warm_rim_and_side_glint_are_present():
    image = lower_lenses()
    # The upper slot contains alternating warm rim pixels from the rendered
    # housing. They are not a compact lit red lens.
    image[211, 319] = (7, 215, 237)
    image[213, 319] = (47, 210, 242)
    image[215, 319] = (33, 211, 234)
    # An unrelated green glint must not make the tracked pair ambiguous.
    image[215:217, 350:352] = (169, 255, 205)
    pair = _simulator_heads(image, [], ((294., 211.), (319., 211.)),
                            compact_pair_recheck=True)
    assert pair


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('sample', [(82, 105, 151), (94, 100, 135), (0, 97, 135), (5, 158, 221), (225,)*3])
def test_a_desaturated_sample_beside_a_continuous_reflection_vs_an_actual_lens(mirror, sample):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    reader.state, reader.sim_red_pending = 'red', True
    reader.seen_t = reader.last_t = 0.
    reader.sim_red_heads = (0., ((294., 211.), (320., 211.)))
    image = lower_lenses()
    chip = image[217:225, 280:284]
    chip[:6, 2] = (3, 120, 161)
    chip[1:6, 1] = (109, 190, 223)
    chip[4, 2] = sample
    if mirror:
        chip[:] = chip[:, ::-1].copy()
    for i in range(1, 6):
        signal = reader.update(image, [light((280, 217, 284, 225), .31)], i*.18)
        assert (signal.state == 'green') == (sample in ((82, 105, 151), (94, 100, 135)) and i >= 4)


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('defect', ['clear', 'upper', 'amber', 'dim', 'partial', 'divider', 'base', 'shift', 'miss'])
def test_both_tracked_heads_need_current_lower_lenses_with_dark_upper_slots(mirror, defect):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    reader.state, reader.sim_red_pending = 'red', True
    reader.seen_t = reader.last_t = 0.
    reader.sim_red_heads = (0., ((294., 211.), (320., 211.)))
    image = lower_lenses(mirror)
    column = 319+int(mirror)
    if defect in ('upper', 'amber', 'dim'):
        image[211 if defect == 'upper' else 213, column] = {
            'upper': (40, 40, 255), 'amber': (15, 220, 254), 'dim': (0, 97, 135)}[defect]
    if defect in ('partial', 'divider', 'base'):
        image[{'partial': 216, 'divider': 212, 'base': 217}[defect], 319:321] = 24
    if defect == 'shift':
        image = np.roll(image, 8, axis=1)
    for i in range(1, 6):
        current = np.zeros_like(image) if defect == 'miss' and i == 3 else image
        signal = reader.update(current, [], .18*i)
        assert (signal.state == 'green') == (defect == 'clear' and i >= 4)


@pytest.mark.parametrize("lens", [None, (0, 100, 145), (15, 175, 235), (225, 225, 225)])
def test_padded_post_needs_an_amber_aperture(lens):
    from ruralav.perception.traffic_light import _oversized_amber_glare
    from ruralav.types import TrafficLamp

    image = np.full((480, 640, 3), 20, np.uint8)
    lamp = TrafficLamp((301, 211, 308, 225), .26, 'yellow', 'unknown', True, 13.)
    image[217, 305] = (116, 136, 151)
    image[224, 307] = (114, 138, 155)
    if lens:
        image[218, 304] = lens
    assert _oversized_amber_glare(image, lamp) == (lens is None)
    lamp.size_px = 3.
    assert not _oversized_amber_glare(image, lamp)


@pytest.mark.parametrize('width,height,face', [(4, 15, 191), (7, 12, 65)])
@pytest.mark.parametrize('defect', ['rim', 'lit', 'hot', 'short', 'strong', 'resolved'])
def test_vertical_amber_rim_requires_a_separate_lens(width, height, face, defect):
    from ruralav.perception.traffic_light import _oversized_amber_glare
    from ruralav.types import TrafficLamp

    image = np.full((480, 640, 3), 55, np.uint8)
    box = (218, 210, 218+width, 210+height)
    post = image[210:210+height, 218:218+width]
    post[:] = face
    post[:, -1] = (66, 135, 175)
    lamp = TrafficLamp(box, .23, 'yellow', 'unknown', True, height+1.)
    if defect == 'lit':
        post[height//2, width//2] = (0, 97, 135)
    elif defect == 'hot':
        post[height//2, width//2] = 235
    elif defect == 'short':
        lamp.size_px = 3.
    elif defect == 'strong':
        lamp.score = .83
    elif defect == 'resolved':
        lamp.shape = 'round'
    assert _oversized_amber_glare(image, lamp) == (defect == 'rim')
