"""Replay Town10HD detector boxes and place illuminated lenses beside printed banners."""
from itertools import islice
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle


BASE = Path(__file__).resolve().parents[1] / 'outputs' / 'carla_check'
LOCAL = {'vehicle': {'carla_local_lane': True}, 'live': {'active': True}}


def recording(run, frame):
    path = BASE / 'rgb' / f'live-lane{run}' / f'{frame:010d}.jpg'
    if not path.is_file():
        pytest.skip(f'Local CARLA recording unavailable: {path}')
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (480, 640, 3)
    return image


@pytest.mark.parametrize('run,first,frames', [
    (25, 340, [9076, 9097, 9117, 9137, 9158]),
    (26, 117, [16872, 16888, 16903, 16915, 16926]),
])
def test_recorded_banners_do_not_confirm_yellow(run, first, frames):
    log = BASE / f'guilane{run}' / 'frames.jsonl'
    if not log.is_file():
        pytest.skip(f'Local CARLA detector log unavailable: {log}')
    with log.open(encoding='utf-8-sig') as stream:
        rows = [json.loads(line) for line in islice(stream, first, first + len(frames))]
    assert [row['frame'] for row in rows] == list(range(first, first + len(frames)))
    local = TrafficLightRecognizer(LOCAL, 640, 480)
    ordinary = TrafficLightRecognizer({}, 640, 480)
    ordinary_states = []
    for row, frame in zip(rows, frames):
        image = recording(run, frame)
        lights = [Obstacle(None, 'traffic light', lamp['score'], tuple(lamp['box']))
                  for lamp in row['signal']['lamps']]
        ordinary_states.append(ordinary.update(image, lights, row['video_s']).state)
        signal = local.update(image, lights, row['video_s'])
        assert len(signal.lamps) == len(lights)
        assert all(lamp.relevant and lamp.color == 'off' for lamp in signal.lamps), frame
        assert signal.raw_state == signal.state == 'none', frame
    assert ordinary_states == ['none', 'none', 'none', 'yellow', 'yellow']


def printed_panel():
    panel = np.full((28, 12, 3), 45, np.uint8)
    panel[:8] = (120, 65, 65)
    panel[8:, 4:11] = (0, 75, 105)
    panel[9:17, 4:10] = (0, 135, 180)
    return panel


@pytest.mark.parametrize('cfg', [{}, LOCAL, {'live': {'active': True}},
                                 {'vehicle': {'enabled': True, 'live_camera': True}}])
@pytest.mark.parametrize('core', [None, (0, 98, 146), (15, 180, 255)])
def test_short_ochre_banner_and_actual_center_lens(cfg, core):
    image = np.full((480, 640, 3), 45, np.uint8)
    image[175:195, 368:381] = (36, 82, 116)
    image[175:177, 368:381] = (38, 92, 129)
    image[181:190, 371:378] = 48
    if core:
        cv2.circle(image, (374, 185), 3, core, -1)
    box = Obstacle(None, 'traffic light', .27, (368., 175., 381., 195.))
    reader = TrafficLightRecognizer(cfg, 640, 480)
    signal = reader.update(image, [box], .1)
    assert signal.raw_state == ('yellow' if core else 'none')


def test_short_recorded_ochre_panel_cannot_set_the_start_veto():
    path = BASE / 'rgb' / 'live-c21b_light_optd8_moving'
    reader = TrafficLightRecognizer({}, 640, 480)
    lamp = Obstacle(None, 'traffic light', .25, (374., 187., 387., 207.))
    for i, frame in enumerate((3040, 3050, 3062, 3084)):
        file = path / f'{frame:010d}.jpg'
        if not file.exists():
            pytest.skip('Local panel recording unavailable')
        image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
        assert reader.update(image, [lamp], .15*i).raw_state == 'none'


@pytest.fixture(params=[None, (25, 9076, 326, 196, 334, 217), (25, 9076, 395, 136, 414, 194),
                        (26, 16915, 231, 192, 243, 220)], ids=['synthetic', 'lane25-small', 'lane25-tall', 'lane26'])
def banner(request):
    if request.param is None:
        return printed_panel()
    run, frame, left, top, right, bottom = request.param
    return recording(run, frame)[top:bottom, left:right]


@pytest.mark.parametrize('expected,color,width,height,radius,core,offset', [
    pytest.param('yellow', (0, 190, 255), 16, 44, 6, 3, 0, id='white-core'),
    pytest.param('yellow', (0, 97, 135), 6, 16, 2, 0, 2, id='dim-shifted'),
    pytest.param('red', (0, 0, 255), 16, 44, 6, 0, 0, id='red'),
])
def test_lit_lens_touching_banner_is_confirmed(banner, expected, color, width, height, radius, core, offset):
    image = np.full((480, 640, 3), 45, np.uint8)
    left, top = 300, 115
    center = left + width // 2, top + height // 2
    cv2.circle(image, center, radius, color, -1)
    if core:
        cv2.circle(image, center, core, (255, 255, 255), -1)
    right = left + width
    panel_height, panel_width = banner.shape[:2]
    image[top:top + panel_height, right:right + panel_width] = banner
    lights = [Obstacle(None, 'traffic light', .9, (left + offset, top, right + offset, top + height)),
              Obstacle(None, 'traffic light', .8, (right, top, right + panel_width, top + panel_height))]
    recognizer = TrafficLightRecognizer(LOCAL, 640, 480)
    signals = [recognizer.update(image, lights, step * .1) for step in range(5)]
    for signal in signals:
        assert [lamp.color for lamp in signal.lamps] == [expected, 'off']
        assert signal.raw_state == expected
    assert [signal.state for signal in signals] == ['none', 'none', 'none', expected, expected]
    assert recognizer.update(image, [], .5).state == expected


@pytest.mark.parametrize('config,width,height,expected', [
    ({}, 640, 480, 'none'),
    ({'live': {'active': True}}, 640, 480, 'none'),
    ({'vehicle': {'carla_local_lane': True}}, 640, 480, 'none'),
    (LOCAL, 800, 600, 'none'),
    ({'vehicle': {'live_camera': True}, 'live': {'active': True}}, 800, 600, 'none'),
    (LOCAL, 640, 480, 'none'),
])
def test_diffuse_banner_filter_is_shared_by_cameras_and_replay(config, width, height, expected):
    image = np.full((height, width, 3), 45, np.uint8)
    image[115:143, 300:312] = printed_panel()
    lights = [Obstacle(None, 'traffic light', .8, (300, 115, 312, 143))]
    recognizer = TrafficLightRecognizer(config, width, height)
    signals = [recognizer.update(image, lights, step * .1) for step in range(5)]
    assert all(signal.raw_state == expected for signal in signals)
    assert [signal.state for signal in signals] == ['none', 'none', 'none', expected, expected]
