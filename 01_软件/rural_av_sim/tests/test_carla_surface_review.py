"""Regression tests for the CARLA-only road surface review."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from ruralav.carla_road_cover import review_road_covers
from ruralav.carla_surface import CarlaSurfaceFilter
from ruralav.geometry.camera import CameraModel
from ruralav.perception.local_lane import LaneEstimate
from ruralav.planning.local_cruise import blocking_obstacle
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput, VehicleTurn


def _plate(size=1.21, shape='round'):
    camera = CameraModel(640, 480, 268.511, 268.511, 320, 240, 0., 0., 1.35, True)
    plate = np.full((201, 201), 220, np.uint8)
    if shape == 'rotated_box':
        corners = cv2.boxPoints(((100, 100), (112, 112), 15.))
        cv2.fillConvexPoly(plate, np.rint(corners).astype(np.int32), 175)
    elif shape in ('square', 'compact_square'):
        start = 40 if shape == 'square' else 50
        plate[start:201-start, start:201-start] = 175
    else:
        cv2.circle(plate, (100, 100), 46 if shape == 'small_dot' else 64, 175, -1)
    if shape == 'grooves':
        # The larger Town10HD cover has dark fasteners outside its circular rim.
        for x, y in ((156, 158), (42, 156), (44, 42), (158, 44)):
            cv2.circle(plate, (x, y), 7, 140, -1)
    if shape in ('hole', 'patch'):
        cv2.circle(plate, (100, 100), 21, 12 if shape == 'hole' else 250, -1)
    if shape == 'glint':
        cv2.circle(plate, (68, 100), 4, 235, -1)
    corners = np.float32([[0, 0], [200, 0], [200, 200], [0, 200]])
    fwd, left = (size * (.5 - corners / 200)).T
    pixels = np.column_stack(camera.ground_to_image(fwd+3.3, left)).astype(np.float32)
    transform = cv2.getPerspectiveTransform(corners, pixels)
    gray = cv2.warpPerspective(plate, transform, (640, 480), borderValue=125)
    x, y, w, h = cv2.boundingRect(pixels)
    target = Obstacle(1, 'object', .75, (x, y, x+w, y+h), in_corridor=True, clear_kind='blocked')
    return camera, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), target


@pytest.mark.parametrize('size', [1.21, 1.29])
def test_outer_fasteners_do_not_hide_a_distinct_circular_rim(size):
    cam, image, target = _plate(size, 'grooves')
    review_road_covers(image, [target], cam)
    assert target.carla_road_cover and target.clear_kind == 'low'


def test_isolated_glint_on_closed_lid_still_allows_slow_advice():
    cam, image, target = _plate(1.1, 'glint')
    review_road_covers(image, [target], cam)
    assert target.carla_road_cover and target.clear_kind == 'low'


@pytest.mark.parametrize('shape', ['hole', 'patch', 'small_dot', 'square', 'compact_square', 'rotated_box'])
@pytest.mark.parametrize('size', [1.1, 1.29])
def test_open_or_misshapen_lids_cannot_pass_cover_review(size, shape):
    cam, image, target = _plate(size, shape)
    review_road_covers(image, [target], cam)
    assert not target.carla_road_cover and target.clear_kind == 'blocked'


@pytest.mark.parametrize('original', ['person', 'rock', 'pothole', 'debris'])
def test_held_generic_class_never_overrides_current_hazard_detection(original):
    cam, image, target = _plate(1.1)
    target.original_cls = original
    target.classification_source = 'track_hold'
    review_road_covers(image, [target], cam, local_lane=True)
    assert not target.carla_road_cover and target.clear_kind == 'blocked'


@pytest.mark.parametrize('run, frame, box, closed_lid', [
    (21, 37280, (276.75, 330.5, 368.75, 372.5), True),
    (21, 37788, (276.5, 335.5, 364.5, 376.), True),
    (34, 47955, (276.5, 332.5, 353.5, 369.5), True),
    (31, 9448, (321., 358.5, 346., 372.5), False),
    (37, 9611, (323.5, 362.5, 349.5, 378.), False),
    (40, 39105, (249.375, 329.5, 277.5, 354.5), False),
])
def test_recorded_road_cover_or_unidentified_white_object(run, frame, box, closed_lid):
    # Detector boxes from guilane*/frames.jsonl and the closest camera exposure.
    path = (Path(__file__).resolve().parents[1] / 'outputs' / 'carla_check' / 'rgb'
            / f'live-lane{run}' / f'{frame:010d}.jpg')
    if not path.is_file():
        pytest.skip(f'Local CARLA recording unavailable at {path}')
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    camera = CameraModel(640, 480, 268.511, 268.511, 320, 240, 0., 0., 1.35, True)
    target = Obstacle(1, 'object', .75, box, in_corridor=True)
    review_road_covers(image, [target], camera, local_lane=True)
    result = FrameResult(1, 0., RoadGeometry(status='ok'), SteeringOutput(), obstacles=[target])
    blocker = blocking_obstacle(result, LaneEstimate(valid=True, extent_m=10.), 2., image)
    assert target.carla_road_cover == closed_lid
    assert (blocker is None) == closed_lid


def _parked_scene():
    image = np.full((120, 160, 3), 125, np.uint8)
    mask = np.zeros((60, 80), np.uint8)
    mask[30:, 10:70] = 1
    result = FrameResult(1, 0., RoadGeometry(status='ok'), SteeringOutput(), road_mask=mask,
                         steering_wheel_turn=VehicleTurn(speed_mps=0.))
    noisy = mask.copy()
    noisy[30:, 10:16] = 0
    return image, result, noisy


def test_static_road_survives_jittery_analysis_cadence_and_excludes_current_person():
    image, start, noisy = _parked_scene()
    filt = CarlaSurfaceFilter()
    filt.update(image, start)
    # Recorded stationary analysis cadence, neighborLeadC frames 51 through 55.
    for i, t in enumerate((.499, .988, 1.389, 1.679), 2):
        mask = noisy if i % 2 == 0 else start.road_mask
        frame = replace(start, frame_idx=i, t_s=t, road_mask=mask,
                        obstacles=[Obstacle(2, 'person', .9, (70, 70, 90, 110))])
        shown = filt.update(image, frame)
        assert shown.road_mask[40, 11] and not shown.road_mask[40, 40]
        assert frame.road_mask[40, 40]


def test_parked_two_frame_segmentation_bursts_stay_stable_but_a_real_change_persists():
    image, start, noisy = _parked_scene()
    filt = CarlaSurfaceFilter()
    for i in range(24):
        mask = start.road_mask if i % 4 < 2 else noisy
        shown = filt.update(image, replace(start, frame_idx=i+1, t_s=i*.3, road_mask=mask))
        assert shown.road_mask[40, 11]
    for i in range(24, 30):
        shown = filt.update(image, replace(start, frame_idx=i+1, t_s=i*.3, road_mask=noisy))
    assert not shown.road_mask[40, 11]


@pytest.mark.parametrize('change', ['moving', 'new_foreground', 'stale'])
def test_delayed_exposure_never_carries_over_a_moving_or_changed_scene(change):
    image, start, noisy = _parked_scene()
    filt = CarlaSurfaceFilter()
    filt.update(image, start)
    if change == 'new_foreground':
        image[65:90, 20:32] = 5
    turn = VehicleTurn(speed_mps=1. if change == 'moving' else 0.)
    current = replace(start, t_s=.9 if change == 'stale' else .5, road_mask=noisy,
                      steering_wheel_turn=turn)
    assert not filt.update(image, current).road_mask[40, 11]

