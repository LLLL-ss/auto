"""End-to-end votes for an independently detected pair against a bright casing."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle


def exposure(phase, offset=0):
    frame = np.full((480, 640, 3), 90, np.uint8)
    paint = (25, 170, 202)
    boxes = []
    for x in (294+offset, 324+offset):
        frame[185:194, x-1:x+2] = paint
        frame[[186, 188, 189, 191, 192], x] = 30
        if phase == 'red':
            frame[186, x] = (95, 120, 251)
        elif phase == 'green':
            frame[191, x] = (153, 255, 190)
        else:
            frame[188, x] = (122, 240, 255)
        boxes.append(Obstacle(None, 'traffic light', .63, (x-2., 185., x+2., 194.)))
    frame[183:196, 404:406] = paint
    boxes.append(Obstacle(None, 'traffic light', .31, (403., 185., 407., 194.)))
    return frame, boxes


def stopped_reader(offset=0):
    reader = TrafficLightRecognizer({}, 640, 480)
    for i in range(4):
        signal = reader.update(*exposure('red', offset), i*.22)
        assert (reader._signal_reference is not None) == (i == 3)
    assert signal.state == 'red'
    return reader


@pytest.mark.parametrize('offset', [-11, 0, 8])
def test_current_pair_votes_and_restrictive_change(offset):
    reader = stopped_reader(offset)
    for i in range(4, 11):
        signal = reader.update(*exposure('green', offset), i*.22)
        assert (signal.state == 'green') == (i >= 7)
        assert signal.green_pair_frames == (4 if i >= 7 else 0)
    signal = reader.update(*exposure('yellow', offset), 11*.22)
    assert signal.raw_state == 'yellow' and signal.green_pair_frames == 0
    assert reader._signal_reference is None


@pytest.mark.parametrize('case', ['missing', 'blank', 'occluded', 'stale', 'propagated', 'red', 'middle',
                                  'unlit', 'other_red', 'other_amber', 'duplicate', 'turn'])
def test_spatial_search_cannot_replace_current_evidence(case):
    reader = stopped_reader()
    for i in range(4, 19):
        image, boxes = exposure('green')
        if case == 'missing':
            boxes.pop(0)
        elif case == 'blank':
            boxes.clear()
        elif case == 'occluded':
            boxes[0].wiper_overlap = .1
        elif case == 'stale':
            boxes[1].observation_age_s = .15
        elif case == 'propagated':
            boxes[1].detection_source = 'flow'
        elif case == 'red':
            image[186, 294] = (10, 33, 245)
        elif case == 'middle':
            image[188, 324] = (154, 245, 251)
        elif case == 'unlit':
            image[191, 324] = 30
        elif case == 'other_red':
            image[187, 404] = (30, 75, 254)
        elif case == 'other_amber':
            image[187, 406] = (128, 232, 246)
        t = .66 if case == 'duplicate' else i*.22
        signal = reader.update(image, boxes, t, 18. if case == 'turn' else 0.)
        assert signal.state != 'green' and not signal.green_pair_frames


def test_interrupted_vote_starts_over_and_reset_discards_reference():
    reader = stopped_reader()
    for i in range(4, 7):
        reader.update(*exposure('green'), i*.15+.2)
    image, boxes = exposure('green')
    bad = reader.update(image, boxes[:1], 1.25)
    assert not bad.green_pair_frames
    for i in range(4):
        signal = reader.update(image.copy(), boxes, 1.4+.15*i)
        assert (signal.state == 'green') == (i == 3)
    reader.reset()
    assert reader._signal_reference is None


@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('fault', ['none', 'blank', 'one_pixel', 'divider', 'green', 'middle', 'shift',
                                   'missing', 'duplicate', 'arrow', 'other', 'stale', 'colour', 'dim'])
def test_dropped_housing_needs_both_current_discs(half, fault):
    from ruralav.perception.signal_reference import reobserve_red_pair
    from ruralav.perception.traffic_light import _red_faces
    from ruralav.types import TrafficLamp

    frame = np.full((110, 160, 3), 50, np.uint8)
    centres = tuple((x+.5*half, 42.5) for x in (54, 79))
    for x, _ in centres:
        left = int(x)-int(not half)
        frame[42, left:left+2] = (90, 158, 246)
        frame[43:46:2, left:left+2] = (24, 164, 201)
    faces = _red_faces(frame, centres)
    box = (52., 41., 56., 49.)
    lamps = [TrafficLamp(box, .6, 'yellow', 'unknown', True)]
    boxes = {box}
    if fault == 'blank':
        frame[42, 77:81] = 90
    if fault == 'one_pixel':
        frame[42, 79] = 90
    if fault == 'divider':
        frame[43, 79] = 40
    if fault == 'green':
        frame[46, 79] = (70, 230, 100)
    if fault == 'middle':
        frame[44, 79] = (27, 175, 245)
    if fault == 'shift':
        frame = np.roll(frame, 1, axis=1)
    if fault == 'missing':
        lamps.clear()
    if fault == 'duplicate':
        lamps.append(TrafficLamp(box, .6, 'yellow', 'unknown', True))
    if fault == 'arrow':
        lamps[0].shape = 'arrow_left'
    if fault == 'other':
        lamps.append(TrafficLamp((110., 41., 118., 54.), .7, 'red', 'round', True))
    if fault == 'stale':
        boxes.clear()
    if fault == 'colour':
        lamps[0].color = 'green'
    if fault == 'dim':
        frame[42, 52:56] = (50, 112, 213)
    before = [vars(lamp).copy() for lamp in lamps]
    result = reobserve_red_pair(frame, faces, lamps, boxes)
    if fault == 'none':
        assert result == centres and len(lamps) == 2
        assert all(l.color == 'red' and l.shape == 'round' for l in lamps)
        assert lamps[-1].score == 0.
    else:
        assert not result and before == [vars(lamp) for lamp in lamps]


@pytest.mark.parametrize("shift", [-12, 0, 15])
@pytest.mark.parametrize("fault", ["none", "red", "middle", "rim", "single", "occluded", "move", "flat",
                                   "other", "missing", "stale", "off", "weak", "edge", "yellow", "glare"])
def test_two_column_change_needs_independent_switches_in_the_same_apertures(shift, fault):
    from ruralav.perception.signal_reference import compact_socket_change
    from ruralav.perception.traffic_light import _red_faces
    from ruralav.types import TrafficLamp

    image = np.full((160, 220, 3), 70, np.uint8)
    heads = [(x+shift+.5, 52.5) for x in (81, 105)]
    for x, _ in heads:
        a = int(x)
        image[52, a:a+2] = (85, 160, 245)
        image[53:56:2, a:a+2] = (28, 155, 192)
        image[56:58, a:a+2] = (27, 115, 135)
    old = _red_faces(image, heads)
    for x, _ in heads:
        a = int(x)
        image[52, a:a+2] = (60, 100, 118)
        image[56, a:a+2] = [(43, 195, 191), (137, 241, 213)]
        image[57, a:a+2] = [(46, 221, 227), (100, 178, 180)]
    a = int(heads[1][0])
    box = (80.+shift, 51., 84.+shift, 59.)
    lamps = [TrafficLamp(box, .3, 'yellow', 'unknown', True)]
    boxes = {box}
    if fault == "red":
        image[52, a] = (59, 155, 240)
    if fault == "middle":
        image[54, a+1] = (58, 227, 244)
    if fault == "rim":
        image[55, a:a+2] = 115
    if fault == "single":
        image[56, a] = (27, 115, 135)
    if fault == "occluded":
        image[51:58, a-1:a+2] = 85
    if fault == "move":
        image = np.roll(image, 1, axis=0)
    if fault == "flat":
        image[51:58, a-2:a] += 55
    if fault == "other":
        lamps.append(TrafficLamp((96., 50., 99., 58.), .6, 'red', 'round', True))
    if fault == "missing":
        lamps.clear()
    if fault == "stale":
        boxes.clear()
    if fault == "off":
        image[56:, a:a+2] = 80
    if fault == "weak":
        image[56, a+1] = (120, 185, 140)
    if fault == "edge":
        image[52, a+2] = (80, 75, 250)
    if fault == "yellow":
        image[56, a+1] = (105, 235, 247)
    if fault == "glare":
        image[57, a:a+2] = (27, 115, 135)
    assert compact_socket_change(image, old, heads, lamps, boxes) == (fault == "none")
