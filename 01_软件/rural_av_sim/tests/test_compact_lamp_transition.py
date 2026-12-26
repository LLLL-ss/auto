"""Both distant heads must visibly switch in the same, unchanged housing."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import RoadGeometry
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import light


def pair(green, fault='', mirror=False):
    image = np.full((480, 640, 3), 52, np.uint8)
    for x in (304, 327):
        face = image[209:216, x-1:x+1]
        face[1] = (85, 170, 255) if not green else (33, 44, 71)
        face[2, 0] = (75, 212, 244)
        face[3] = (37, 52, 68)
        face[4, 0] = (65, 208, 238)
        face[4, 1] = (118, 224, 245) if x == 304 else (12, 37, 53)
        face[6, 1] = (99, 124, 129)
        if green:
            face[5:, 1] = (170, 252, 212)
            if x == 327:
                face[5, 0] = (158, 250, 207)
    if green:
        if fault == 'one':
            image[214:216, 303:305] = 50
        if fault == 'incomplete':
            image[215, 304] = 55
        if fault == 'red':
            image[210, 304] = (80, 167, 255)
        if fault == 'amber':
            image[212, 303] = (0, 183, 255)
        if fault == 'new_rim':
            image[211, 304] = (13, 205, 254)
        if fault == 'shift':
            image = np.roll(image, 1, axis=1)
    if mirror:
        image = image[:, ::-1].copy()
    x = 640-304 if mirror else 304
    return image, [light((x-2, 209, x+2, 217), .46)] if not green else []


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirror', [True, False])
def test_oncoming_pair_changes_from_wide_red_to_asymmetric_green(path, mirror):
    cfg = profile(path)
    reader, planner = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(33):
        image, boxes = pair(i >= 5, mirror=mirror)
        signal = reader.update(image, boxes, .18*i)
        advice = planner.update(RoadGeometry(status='ok', confidence=.95), [], .18*i, True, signal, 0.)
        if i == 4:
            assert signal.state == 'red'
        if 4 <= i < 8:
            assert advice.state == 'WAIT'
        if i >= 8:
            assert signal.state == signal.raw_state == 'green'
            assert signal.observation_age_s == 0.
            assert advice.state == 'CRUISE'


@pytest.mark.parametrize('fault', ['red', 'amber', 'one', 'incomplete', 'shift', 'new_rim',
                                   'gap', 'turn', 'no_prior'])
def test_compact_transition_rejects_partial_or_conflicting_evidence(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(12):
        image, boxes = pair(i >= 5 or fault == 'no_prior', fault)
        t = .2*i + (.7 if fault == 'gap' and i >= 5 else 0.)
        signal = reader.update(image, boxes, t, 20. if fault == 'turn' and i >= 5 else 0.)
        if i == 4 and fault != 'no_prior':
            assert signal.state == 'red'
        assert signal.state != 'green'


def _released_pair(path=None, mirror=False):
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    for i in range(11):
        image, boxes = pair(i >= 5, mirror=mirror)
        signal = reader.update(image, boxes, .15*i)
    assert signal.state == 'green'
    return reader


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirror', [False, True])
def test_reacquire_both_red_cores_after_green_and_an_unresolved_phase(path, mirror):
    reader = _released_pair(path, mirror)
    image, _ = pair(False, mirror=mirror)
    blank = np.full_like(image, 52)
    for i in range(11, 31):
        signal = reader.update(blank, [], .15*i)
        assert signal.raw_state == 'none'
    assert signal.state != 'green'
    for i in range(31, 35):
        signal = reader.update(image, [], .15*i)
        assert signal.raw_state == 'red'
        assert (signal.state == 'red') == (i == 34)
    assert signal.observation_age_s == 0.


@pytest.mark.parametrize('fault', ['one', 'moved', 'stale', 'turn', 'gap', 'green'])
def test_reacquisition_needs_current_red_pair_on_same_approach(fault):
    reader = _released_pair()
    image, _ = pair(fault == 'green')
    if fault == 'one':
        image[:, 320:] = 52
    if fault == 'moved':
        image = np.roll(image, 10, axis=1)
    end = 61 if fault == 'stale' else 31
    for i in range(11, end+6):
        t = .15*i + (1. if i >= 21 and fault == 'gap' else 0.)
        current = image if i >= end else np.full_like(image, 52)
        signal = reader.update(current, [], t, 20. if fault == 'turn' and i == 15 else 0.)
        if i >= end:
            assert signal.raw_state == 'none'
            assert signal.state not in ('red', 'green')



@pytest.mark.parametrize('fault', ['clear', 'one', 'upper', 'amber', 'shift', 'rim', 'blank', 'gap'])
@pytest.mark.parametrize('mirror', [False, True])
def test_single_scanline_transition_uses_both_dividers_and_the_base(fault, mirror):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(21):
        image = np.full((480, 640, 3), 50, np.uint8)
        for x, w in ((308, 2), (330, 1)):
            face = image[207:214, x:x+w]
            face[1] = (88, 174, 251) if i < 5 else (37, 57, 79)
            face[[2, 4, 6]] = (90, 208, 242)
            face[3] = (44, 62, 78)
            face[5] = (41, 62, 68) if i < 5 else (162, 252, 211)
        if i >= 5:
            if fault == 'one':
                image[212, 330] = 52
            if fault == 'upper':
                image[208, 309] = (90, 180, 255)
            if fault == 'amber':
                image[210, 330] = (0, 102, 151)
            if fault == 'shift':
                image = np.roll(image, 1, axis=1)
            if fault == 'rim':
                image[211, 330] = 46
            if fault == 'blank':
                image[207:214, 330] = 48
        if mirror:
            image = image[:, ::-1].copy()
        center = 640-309 if mirror else 309
        boxes = [light((center-2, 207, center+2, 214), .41)] if i < 5 else []
        stamp = i*.18 + (.7 if i >= 5 and fault == 'gap' else 0.)
        signal = reader.update(image, boxes, stamp)
        if i == 4:
            assert signal.state == signal.raw_state == 'red'
        if fault == 'clear' and i >= 8:
            assert signal.state == signal.raw_state == 'green'
            assert signal.observation_age_s == 0.
        else:
            assert signal.state != 'green'
