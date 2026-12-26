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
