"""Check observed failure images against the saved Town10HD_Opt references."""
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acceptance import BASE, CLIENT

sys.path.insert(0, str(CLIENT))
from ruralav.perception.local_lane import LaneCamera
from ruralav.planning.local_cruise import LocalCruise
from ruralav.types import FrameResult, PredictionOutput


def read_frame(run, frame):
    path = BASE / 'rgb' / f'live-{run}' / f'{frame:010d}.jpg'
    if not path.is_file():
        pytest.skip(f'Local CARLA recording unavailable: {path.name}')
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (480, 640, 3)
    return image


@pytest.mark.parametrize('run,frame,expected,tolerance', [
    ('06', 1066252, 1.144, .5), ('09', 1374406, .886, .15), ('09', 1426348, 1.199, .5),
    ('13', 85204, 0., .1), ('13', 85929, 0., .1), ('13', 23037, 0., .1),
])
def test_single_and_double_dividers(run, frame, expected, tolerance):
    lane = LaneCamera().estimate(read_frame(run, frame))
    assert lane.valid, lane
    assert abs(lane.center(7.) - expected) < tolerance


def test_lane_change_frame_must_not_offer_steering():
    lane = LaneCamera().estimate(read_frame('13', 138565))
    assert not lane.valid


def test_left_curve_requires_visible_dashes_beside_the_divider():
    camera = LaneCamera()
    image = read_frame('lane15', 26024)
    lane = camera.estimate(image)
    assert lane.valid and lane.right_rows >= 5 and lane.left_rows >= 16
    assert -1.55 < lane.center(7.) < -1.15
    image[277:296, 299:354] = 120
    masked = camera.estimate(image)
    assert not masked.valid and masked.reason == 'one_side'


def test_outer_curve_needs_both_the_near_anchor_and_paired_dashes():
    camera = LaneCamera()
    image = read_frame('lane24', 66207)
    lane = camera.estimate(image)
    assert lane.valid and lane.left_rows >= 5 and lane.right_rows >= 16
    assert 1.70 < lane.center(7.) < 1.98
    hidden = image.copy()
    hidden[280:302, 299:345] = 120
    assert not camera.estimate(hidden).valid
    image[310:] = 120
    assert not camera.estimate(image).valid


@pytest.mark.parametrize('frame', [24394, 24856, 25328])
def test_lane27_near_dash_supports_outer_curve(frame):
    lane = LaneCamera().estimate(read_frame('lane27', frame))
    assert lane.valid and min(lane.left_rows, lane.right_rows) >= 7, lane
    assert lane.extent_m >= 8.5
    assert .6 < lane.center(3.) <= .85
    assert 1.65 < lane.center(7.) <= 1.85


@pytest.mark.parametrize('top,bottom,left,right', [
    pytest.param(299, 370, 200, 330, id='near-dash'),
    pytest.param(260, 430, 420, 640, id='solid-edge'),
    pytest.param(310, 480, 0, 640, id='near-field'),
    pytest.param(240, 300, 0, 640, id='far-field'),
    pytest.param(0, 480, 0, 640, id='blank'),
])
def test_lane27_occlusion_clears_steering_and_requires_reconfirmation(top, bottom, left, right):
    check_occlusion(read_frame('lane27', 25328), top, bottom, left, right)


def test_outer_curve_with_a_gap_before_the_next_dash():
    lane = LaneCamera().estimate(read_frame('lane33', 39361))
    assert lane.valid and min(lane.left_rows, lane.right_rows) >= 7, lane
    assert lane.extent_m >= 8.5
    assert .55 < lane.center(3.) <= .85
    assert 1.5 < lane.center(7.) <= 1.85


@pytest.mark.parametrize('top,bottom,left,right', [
    pytest.param(281, 312, 243, 368, id='far-dash'),
    pytest.param(264, 435, 400, 640, id='solid-edge'),
    pytest.param(310, 480, 0, 640, id='near-field'),
    pytest.param(240, 310, 0, 640, id='far-field'),
    pytest.param(320, 339, 411, 640, id='interrupted-solid-edge'),
    pytest.param(0, 480, 0, 640, id='blank'),
])
def test_lane33_occlusion_clears_steering_and_requires_reconfirmation(top, bottom, left, right):
    check_occlusion(read_frame('lane33', 39361), top, bottom, left, right)


def check_occlusion(image, top, bottom, left, right):
    hidden = image.copy()
    hidden[top:bottom, left:right] = 120
    follower = LocalCruise()
    assert not follower.camera.estimate(hidden).valid

    def update(index, pixels):
        speed = PredictionOutput(raw_speed_mps=1., speed_source='carla_telemetry')
        frame = FrameResult(index, index * .2, road=None, steer=None, prediction=speed)
        return follower.update(pixels, frame, age_ms=100., playing=True)

    for start in (0, 4):
        if start == 4:
            lost = update(3, hidden)
            assert lost.advisory.state == 'WAIT'
            assert not lost.steering_wheel_turn.valid and not lost.road_guidance.valid
            assert lost.lane_capture_time is None
        visible = [update(index, image) for index in range(start, start + 3)]
        assert [result.advisory.state for result in visible] == ['WAIT', 'WAIT', 'SLOW']
        assert visible[-1].steering_wheel_turn.valid
