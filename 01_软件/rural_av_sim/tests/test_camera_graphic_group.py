"""Independent surface observations must never remove a real phase from a group."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import stable_graphic
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle, TrafficLamp


def graphics():
    hsv = np.full((180, 280, 3), (0, 0, 135), np.uint8)
    hsv[56:76, 120:127] = (9, 112, 185)
    hsv[56:76, 120:122] = (16, 90, 180)
    hsv[56:76, 129:135] = (19, 110, 175)
    hsv[56:68, 166:171] = (18, 121, 122)
    hsv[56:58, 166:171] = (121, 55, 98)
    hsv[56:68, 172:176] = (20, 141, 184)
    return hsv, [TrafficLamp((120, 56, 127, 76), .34, 'red', 'arrow', True, 21.),
                 TrafficLamp((166, 56, 171, 68), .33, 'yellow', 'unknown', True, 13.)]


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('fault', ['ok', 'white', 'dim', 'red', 'green', 'prior', 'margin', 'small',
                                   'round', 'strong', 'gap', 'other', 'moved', 'chroma', 'arrow_up'])
def test_two_exposures_must_support_each_full_height_vote(mirror, index, fault):
    hsv, lamps = graphics()
    before = hsv.copy()
    lamp = lamps[index]
    x, y, r, b = lamp.box
    changes = {'white': (0, 0, 246), 'dim': (20, 224, 115), 'red': (0, 140, 128),
               'green': (55, 155, 166), 'chroma': (10, 25, 185)}
    if fault in changes:
        hsv[y+5, x+2] = changes[fault]
    elif fault == 'margin':
        hsv[y-2, x+1] = (0, 240, 158)
    elif fault == 'prior':
        before[y+4, x+1] = (19, 240, 196)
    elif fault == 'gap':
        hsv[y:b, r:r+2] = (22, 145, 180)
    elif fault == 'other':
        hsv[y+6, r+3] = (24, 230, 251)
    elif fault == 'moved':
        before = np.roll(before, 14, axis=1)
    elif fault == 'small':
        lamp.size_px = 3.
    elif fault in ('round', 'arrow_up'):
        lamp.shape = fault
    elif fault == 'strong':
        lamp.score = .8
    if mirror:
        before, hsv = before[:, ::-1], hsv[:, ::-1]
        lamp.box = (280-r, y, 280-x, b)
    assert stable_graphic(cv2.cvtColor(before, cv2.COLOR_HSV2BGR),
                          cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (fault == 'ok')


@pytest.mark.parametrize('fault', ['ok', 'green', 'stale', 'missing', 'late', 'repeat', 'confirmed',
                                   'weak', 'duplicate', 'wiper', 'changing', 'reset'])
def test_group_review_is_atomic_and_cannot_clear_a_stop(monkeypatch, fault):
    from ruralav.perception import traffic_light
    from ruralav.config import load_config
    hsv, lamps = graphics()
    hsv[60:62, 123:125] = (12, 90, 212)
    hsv[56:68, 166] = (14, 20, 184)
    hsv[56:68, 170] = (14, 15, 178)
    hsv[58:68, 169] = (10, 99, 71)
    hsv[58:68, 168] = (10, 95, 136)
    hsv[60:63, 167] = (21, 167, 146)
    hsv[56, 120:127] = (15, 66, 92)
    hsv[58:61, 126] = (10, 166, 180)
    if fault == 'green':
        lamps[1] = replace(lamps[1], color='green')
    obs = [Obstacle(None, 'traffic light', a.score, a.box) for a in lamps]
    if fault == 'stale':
        obs[0].observation_age_s = .2
    if fault == 'wiper':
        obs[1].wiper_overlap = .2
    if fault == 'weak':
        hsv[56:63, 87:91] = (0, 220, 250)
        obs.append(Obstacle(None, 'traffic light', .12, (87, 56, 91, 63)))
    if fault == 'duplicate':
        obs.append(obs[1])
    original = traffic_light.classify_lamp

    def classify(image, box, *args):
        for lamp in lamps:
            if box == lamp.box:
                return lamp.color, lamp.shape, lamp.size_px
        return original(image, box, *args)

    monkeypatch.setattr(traffic_light, 'classify_lamp', classify)
    r = TrafficLightRecognizer(load_config(), 280, 180)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if fault != 'missing':
        r.update(image, [], 1.)
    if fault == 'confirmed':
        r.state, r.seen_t = 'red', 1.
    if fault == 'reset':
        r.reset()
    if fault == 'changing':
        image[60, 122] = (0, 0, 255)
    sig = r.update(image, obs, {'late': 1.65, 'repeat': 1.}.get(fault, 1.15))
    assert [l.color for l in sig.lamps[:2]] == (['off', 'off'] if fault == 'ok' else [a.color for a in lamps])
    assert sig.state != 'green'
