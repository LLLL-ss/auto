"""A one-row lower lens remains distinct from an illuminated middle lens."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import light, ok_road


def thin_lamps(green, mirror=False, fault=None):
    sample = np.full((480, 640, 3), 48, np.uint8)
    for x, width in ((304, 1), (328, 2)):
        body = sample[202:209, x-width+1:x+1]
        body[4] = (7, 210, 243)
        body[6] = (85, 207, 240)
        body[2:4, -1] = (39, 55, 65) if width == 1 else (99, 119, 132)
        if green:
            body[1, -1] = (109, 122, 142)
            body[5] = (162, 255, 208)
        else:
            body[0:2, -1] = (73, 166, 254)
            if fault == 'old_light':
                body[5] = (165, 251, 208)
    if green:
        if fault == 'one':
            sample[207, 304] = 48
        elif fault == 'second':
            sample[207, 327] = 48
        elif fault == 'red':
            sample[203, 328] = (67, 158, 254)
        elif fault == 'nearby':
            sample[202, 327] = (60, 123, 248)
        elif fault == 'white':
            sample[207, 327] = 252
        elif fault == 'amber':
            sample[205, 304] = (7, 169, 249)
        elif fault == 'glint':
            sample[204, 328] = (79, 110, 162)
        elif fault == 'base':
            sample[208, 327] = 28
        elif fault == 'divider':
            sample[206, 304] = 24
        elif fault == 'motion':
            sample = np.roll(sample, 1, axis=1)
    if mirror:
        sample = sample[:, ::-1].copy()
    x = 639-304 if mirror else 304
    boxes = [light((x-2, 201, x+2, 209), .44)] if not green else []
    return sample, boxes


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirror', [False, True])
def test_asymmetric_lower_row_requires_current_paired_evidence(path, mirror):
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(16):
        img, boxes = thin_lamps(i >= 6, mirror)
        sig = reader.update(img, boxes, .18*i)
        advice = fsm.update(ok_road(), [], .18*i, True, sig, 0., corridor_verified=True)
        if i == 5:
            assert sig.state == "red"
        if 5 <= i < 9:
            assert advice.state == "WAIT"
        if i >= 9:
            assert sig.state == sig.raw_state == "green"
            assert advice.state == "CRUISE"


@pytest.mark.parametrize('fault', ['one', 'second', 'red', 'white', 'amber', 'glint', 'base',
                                   'divider', 'motion', 'nearby', 'old_light', 'stale', 'duplicate', 'turn'])
def test_missing_or_unrelated_sample_cannot_release(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(13):
        image, boxes = thin_lamps(i >= 6, fault=fault)
        t = i*.18
        if i >= 6 and fault == 'stale':
            t += 2.1
        if i >= 6 and fault == 'duplicate':
            t = 1.08
        sig = reader.update(image, boxes, t, 26. if fault == 'turn' and i >= 6 else 0.)
        assert sig.state != "green"


def separated_rows(green, mirror=False, fault=None):
    image = np.full((480, 640, 3), 42, np.uint8)
    for x in (304, 331):
        face = image[198:205, x-1:x+1]
        face[0, 0] = (5, 212, 241)
        face[2] = (0, 211, 245)
        face[3, 0] = (152, 208, 241)
        if x == 304:
            face[3, 0] = (96, 104, 108) if green else (204, 178, 208)
        face[4] = [(62, 124, 161), (109, 123, 145)]
        face[5] = [(4, 212, 245), (67, 84, 110)]
        if green:
            face[6] = (172, 251, 210)
        else:
            face[1] = (87, 174, 255)
            if fault == "lit_before":
                face[6, 0] = (166, 251, 208)
    if green:
        if fault == 'single':
            image[204, 303] = 42
        elif fault == 'left':
            image[201, 303] = (8, 162, 240)
        elif fault == 'right':
            image[201, 331] = (8, 162, 240)
        elif fault == 'second_row':
            image[202, 330] = (55, 167, 223)
        elif fault == 'white':
            image[202, 331] = 235
        elif fault == 'red':
            image[199, 331] = (87, 174, 255)
        elif fault == 'shift':
            image = np.roll(image, 1, axis=1)
        elif fault == 'edge':
            image[201, 305] = (0, 162, 240)
        elif fault == 'divider':
            image[203, 303] = 38
    if mirror:
        image = image[:, ::-1].copy()
    x = 640-304 if mirror else 304
    return image, [] if green else [light((x-2, 197, x+2, 206), .34)]


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", [None, "single", "left", "right", "second_row", "white",
                                    "red", "shift", "edge", "divider", "lit_before", "delay", "yaw"])
def test_single_scanlines_five_rows_apart(mirror, fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(12):
        green = i >= 5
        image, boxes = separated_rows(green, mirror, fault)
        t = i*.19 + (2. if green and fault == 'delay' else 0.)
        result = reader.update(image, boxes, t, 25. if green and fault == 'yaw' else 0.)
        if i == 4:
            assert result.state == "red"
        assert (result.state == "green") == (i >= 8 and fault is None)


def unequal_lower_pair(green, mirror, fault=None):
    image = np.full((480, 640, 3), 54, np.uint8)
    for x in (304, 331):
        face = image[198:205, x-1:x+1]
        face[[0, 2, 4, 5], 0] = face[2, 1] = (12, 210, 243)
        face[4, 1] = (115, 129, 137)
        if green:
            face[6] = (166, 251, 208)
            if x == 331:
                face[5, 1] = (168, 253, 211)
        else:
            face[1] = [(86, 168, 255), (74, 171, 244)]
    if green and fault == 'motion':
        image = np.roll(image, 1, axis=1)
    if green and fault == 'residual':
        image[199, 330] = (55, 111, 240)
    if green and fault == 'one':
        image[204, 303:305] = 54
    if green and fault == 'edge':
        image[202, 332] = 184
    if fault == 'amber':
        image[201, 331] = (12, 169, 242)
    if fault == 'divider':
        image[202, 330] = 54
    if fault == 'already':
        image[203, 331] = (168, 253, 211)
    if fault == 'conflict' and green:
        image[199:203, 316:319] = (4, 17, 255)
    if mirror:
        image = image[:, ::-1].copy()
    x = 640-304 if mirror else 304
    boxes = [] if green else [light((x-2, 197, x+2, 206), .48)]
    if fault == 'conflict' and green:
        boxes.append(light((314, 197, 326, 211), .88))
    return image, boxes


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('path', PROFILES)
def test_one_row_upper_needs_four_current_lower_pairs(mirror, path):
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(9):
        image, boxes = unequal_lower_pair(i >= 5, mirror)
        result = reader.update(image, boxes, i*.2)
        advice = fsm.update(ok_road(), [], i*.2, True, result, 0., corridor_verified=True)
        if i == 4:
            assert result.state == 'red'
        if 4 <= i < 8:
            assert advice.state == 'WAIT'
        if i == 8:
            assert result.state == result.raw_state == 'green'
            assert advice.state == 'CRUISE'


@pytest.mark.parametrize('fault', ['already', 'amber', 'residual', 'motion', 'one', 'edge',
                                   'divider', 'conflict', 'expired', 'duplicate', 'yaw'])
def test_unresolved_unequal_pair_never_grants_green(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(10):
        green = i >= 5
        image, boxes = unequal_lower_pair(green, False, fault)
        t = 1. if green and fault == 'duplicate' else i*.2
        result = reader.update(image, boxes, t+(2.5 if green and fault == 'expired' else 0.),
                               25. if green and fault == 'yaw' else 0.)
        assert result.state != 'green'
