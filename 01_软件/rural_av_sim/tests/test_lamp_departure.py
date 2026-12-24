"""Confirm one physical amber head, and keep paint from becoming a range measurement."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle
from test_clipped_queue import dim_pair


def _box(x, y, w, h, score=.3):
    return Obstacle(None, 'traffic light', score, (x, y, x+w, y+h))


@pytest.mark.parametrize('change', ['none', 'aperture', 'bright_edge', 'arrow', 'strong'])
def test_dull_padding_cannot_supply_the_red_vote(change):
    from ruralav.perception.traffic_light import _sim_red_texture
    image = np.full((40, 40, 3), 40, np.uint8)
    image[11:18, 7] = (70, 80, 135)
    if change == 'aperture':
        image[10, 13] = (5, 35, 180)
    if change == 'bright_edge':
        image[13, 7] = (10, 20, 220)
    shape = 'arrow_up' if change == 'arrow' else 'unknown'
    score = .9 if change == 'strong' else .4
    assert _sim_red_texture(image, (8, 6, 19, 32), shape, score) is (change == 'none')


@pytest.mark.parametrize('change', ['none', 'upper', 'bright', 'round', 'second_row', 'separate'])
def test_horizontal_facade_line_cannot_measure_a_paired_lamp(change):
    from ruralav.perception.traffic_light import _horizontal_red_trim
    from ruralav.types import TrafficLamp
    lamp = TrafficLamp((0, 0, 16, 37), .23, 'red', size_px=8.)
    patch = np.full((37, 16, 3), 45, np.uint8)
    patch[16, 6:15] = (64, 60, 135)
    if change == 'upper':
        patch[5, 7] = (15, 25, 115)
    if change == 'bright':
        patch[16, 8] = (30, 35, 185)
    if change == 'round':
        lamp.shape = 'round'
    if change == 'second_row':
        patch[17, 6] = (45, 48, 130)
    if change == 'separate':
        patch[16, 10] = 45
    assert _horizontal_red_trim(patch, lamp) is (change == 'none')


@pytest.mark.parametrize('change', ['none', 'lens', 'core', 'wide', 'round', 'edge', 'short'])
def test_a_vertical_strip_is_not_a_diameter(change):
    from ruralav.perception.traffic_light import _vertical_amber_strip
    from ruralav.types import TrafficLamp
    patch = np.full((8, 4, 3), 30, np.uint8)
    patch[:7, 1] = (42, 110, 155)
    patch[1:6, 2] = (0, 120, 164)
    lamp = TrafficLamp((0, 0, 4, 8), .54, 'yellow', size_px=7.)
    if change == 'lens':
        patch[4, 0] = (0, 120, 160)
    if change == 'core':
        patch[3, 2] = (20, 185, 235)
    if change == 'wide':
        patch[:6, 3] = patch[:6, 2]
    if change == 'edge':
        patch = np.roll(patch, 1, axis=1)
    if change == 'round':
        lamp.shape = 'round'
    if change == 'short':
        patch[:3] = 30
    assert _vertical_amber_strip(patch, lamp) is (change == 'none')


@pytest.mark.parametrize('defect', ['none', 'lens', 'strong', 'resolved'])
def test_ochre_columns_require_an_unresolved_box_without_a_red_core(defect):
    from ruralav.perception.traffic_light import _sim_red_texture
    image = np.full((25, 20, 3), 42, np.uint8)
    image[4:15, 9:11] = (55, 185, 219)
    if defect == 'lens':
        image[5:7, 8:10] = (5, 42, 213)
    shape = 'round' if defect == 'resolved' else 'unknown'
    score = .8 if defect == 'strong' else .35
    assert bool(_sim_red_texture(image, (8, 4, 12, 15), shape, score)) == (defect == 'none')


@pytest.mark.parametrize('defect', ['none', 'core', 'side', 'strong'])
def test_dull_amber_columns_require_both_flanks_to_be_clear(defect):
    from ruralav.perception.traffic_light import _unlit_amber_box
    image = np.full((25, 20, 3), 42, np.uint8)
    image[4:9, 9:11] = (33, 125, 161)
    if defect == 'core':
        image[6, 10] = (0, 183, 255)
    if defect == 'side':
        image[6, 11] = (0, 183, 255)
    score = .8 if defect == 'strong' else .22
    assert bool(_unlit_amber_box(image, (9, 4, 11, 9), score)) == (defect == 'none')


@pytest.mark.parametrize('case', ['upper_glint', 'lit', 'dim', 'clipped', 'strong', 'red'])
def test_top_reflection_and_dark_middle_on_a_weak_vertical_box(case):
    from ruralav.perception.traffic_light import _unlit_amber_box
    image = np.full((18, 11, 3), 45, np.uint8)
    patch = image[2:16, 2:9]
    patch[:3, 3:6] = (97, 143, 151)
    patch[3, 5] = (52, 113, 115)
    patch[9:11, 0] = (192, 209, 218)
    patch[9, -1] = (105, 121, 134)
    patch[5, 5] = (32, 84, 84)
    patch[8, 2] = (71, 85, 97)
    patch[11, 3:5] = (195, 208, 210)
    if case in ('lit', 'dim', 'clipped', 'red'):
        patch[6, 3] = {'lit': (15, 180, 242), 'dim': (5, 87, 111),
                       'clipped': (240,)*3, 'red': (10, 20, 184)}[case]
    score = .65 if case == 'strong' else .23
    assert bool(_unlit_amber_box(image, (2, 2, 9, 16), score)) == (case == 'upper_glint')


def _amber_frame(reader, frame, positions):
    image = np.full((480, 640, 3), 30, np.uint8)
    boxes = []
    for x, y in positions:
        image[y+4:y+7, x+1:x+4] = (10, 180, 245)
        boxes.append(_box(x, y, 5, 11))
    return reader.update(image, boxes, frame*.19, fx=268.)


@pytest.mark.parametrize('positions', [
    [[(298, 215)], [(287, 220), (201, 210)], [(198, 210)], [(177, 212)]],
    [[(295, 212)], [(296, 212)], [(264, 219)], [(183, 206), (293, 210), (196, 209)]],
    [[(302, 190)], [(302, 190)], [(302, 218)], [(302, 218)]],
])
def test_amber_votes_cannot_be_pooled_across_unrelated_heads(positions):
    reader = TrafficLightRecognizer({}, 640, 480)
    signals = [_amber_frame(reader, i, heads) for i, heads in enumerate(positions)]
    assert all(s.raw_state == 'yellow' for s in signals)
    assert all(s.state == 'none' for s in signals)


def test_one_moving_amber_head_still_confirms_amid_other_votes():
    reader = TrafficLightRecognizer({}, 640, 480)
    signals = [_amber_frame(reader, i, [(298-i, 210-i), (180+20*i, 217)]) for i in range(4)]
    assert [s.state for s in signals] == ['none']*3 + ['yellow']
    assert all(s.raw_state == 'yellow' for s in signals)


@pytest.mark.parametrize('width, height, start', [(3, 6, 0), (3, 7, 0), (4, 7, 1)])
@pytest.mark.parametrize('mirror', [True, False])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (10, 181, 225), (225,)*3])
def test_short_reflected_rim_below_a_pair_must_not_replace_its_range(width, height, start, mirror, lens):
    reader = TrafficLightRecognizer({}, 640, 480)
    anchor = _box(286, 207, 4, 10, .84)
    side = _box(276, 218, width, height, .23)
    for i in range(9):
        image = dim_pair('red' if i < 5 else 'green')
        edge = image[218:218+height, 276:276+width]
        image[216:218, 276:276+width] = (129, 185, 220)
        edge[start:start+3, 0] = (129, 185, 220)
        edge[start:start+3, 1] = (3, 120, 165)
        edge[start+1, 1] = (90, 116, 133)
        edge[start+3:, 0] = 120
        if lens is not None:
            edge[start+3, 1] = lens
        if mirror:
            edge[:] = edge[:, ::-1].copy()
        signal = reader.update(image, [anchor, side], .17*i, fx=268.)
        if i == 4:
            assert signal.state == 'red'
            assert signal.light_distance_m > 30. if lens is None else signal.light_distance_m < 20.
        if i >= 5:
            assert (signal.state == 'green') == (lens is None and i == 8)


@pytest.mark.parametrize('kind', ['glints', 'edge', 'saturated', 'white', 'dim', 'strong', 'red', 'compact'])
def test_scattered_pale_highlights_on_dark_sign_do_not_latch_a_start(kind):
    # Sparse flecks merge into one large component only after morphological closing.
    img = np.full((160, 240, 3), 32, np.uint8)
    face = img[42:61, 116:129]
    for y, x in [(0, 0), (0, 2), (0, 6), (1, 4), (2, 1), (2, 6),
                 (4, 2), (5, 1), (6, 0), (12, 12), (14, 11), (17, 12)]:
        face[y, x] = (115, 170, 176)
    if kind == 'edge':
        face[7:9, 8] = (97, 146, 149)
        face[12, 1:4] = (12, 144, 134)
        face[6, :2] = (24, 110, 95)
        face[7, 0] = (28, 115, 101)
    if kind == 'saturated':
        face[9, 4] = (15, 145, 161)
    if kind == 'white':
        face[9, 6] = 248
    if kind == 'dim':
        face[8:10, 6:8] = (65, 95, 113)
    if kind == 'red':
        face[3, 5] = (40, 55, 196)
    if kind == 'compact':
        face[8:10, 6:8] = (95, 140, 145)
    lamp = _box(116, 42, 13, 19, .82 if kind == 'strong' else .31)
    signal = TrafficLightRecognizer({}, 240, 160).update(img, [lamp], .2)
    assert signal.raw_state == ('none' if kind in ('glints', 'edge') else 'yellow')



@pytest.mark.parametrize('change', ['print', 'ink', 'white', 'lens', 'dark', 'strong'])
def test_mixed_pigment_banner_cannot_be_relit_by_fallback(change):
    cfg = {'obstacles': {'traffic_lights': {'color_backend': 'autoware_hsv_fallback'}}}
    image = np.full((180, 320, 3), 42, np.uint8)
    panel = image[50:88, 150:164]
    # Red and amber inks separately fail the dominance test. The fallback
    # puts both inks in its amber bin and also sees the pale highlights.
    panel[:] = (113, 141, 192)
    panel[:, 9:] = (105, 167, 191)
    panel[::6, 1:12] = (188, 206, 224)
    panel[19, 8] = (190, 206, 226)
    if change == 'ink':
        panel[19, 11] = (35, 90, 192)
        panel[18, 6] = (85, 184, 221)
    if change == 'white':
        panel[18:21, 6:9] = 252
    elif change == 'lens':
        panel[18:21, 6:9] = (5, 169, 222)
    elif change == 'dark':
        panel[:12] = 30
    lamp = _box(150, 50, 14, 38, .91 if change == 'strong' else .45)
    signal = TrafficLightRecognizer(cfg, 320, 180).update(image, [lamp], .2)
    assert signal.raw_state == ('none' if change in ('print', 'ink') else 'yellow')



@pytest.mark.parametrize('change', ['print', 'bright', 'lens', 'white', 'strong'])
def test_full_height_amber_reflection_has_no_separate_arrow(change):
    img = np.full((160, 240, 3), 42, np.uint8)
    panel = img[50:70, 110:119]
    panel[:] = (66, 145, 192)
    panel[:, :3] = 100
    panel[0] = 108
    panel[-2:] = 75
    panel[1:3, 4:7] = (87, 180, 231)
    panel[10:12, 4:7] = (85, 180, 225)
    if change == 'bright':
        panel[10:12, 5:8] = (66, 185, 253)
    if change == 'lens':
        panel[9:11, 3:6] = (12, 177, 219)
    if change == 'white':
        panel[9:11, 3:6] = 255
    lamp = _box(110, 50, 9, 20, .89 if change == 'strong' else .51)
    signal = TrafficLightRecognizer({}, 240, 160).update(img, [lamp], .2)
    assert signal.raw_state == ('none' if change == 'print' else 'yellow')
