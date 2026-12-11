"""Road preview, recent measured yaw and event yaw keep distinct definitions."""
import csv
import math

import pytest

from ruralav.export import FrameCSV, SteeringCSV
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput, VisualMotion


def result(motion):
    return FrameResult(256, 16., RoadGeometry(status='ok', confidence=.99),
                       SteeringOutput(road_heading_deg=32., preview_bearing_deg=-8., front_wheel_deg=6.),
                       motion=motion)


@pytest.mark.parametrize('angle,direction', [(-4.5, 'right'), (9., 'left')])
def test_vehicle_angle_uses_recent_measured_yaw_even_when_road_disagrees(angle, direction):
    r = result(VisualMotion(valid=True, direction=direction, turn_angle_deg=angle*10,
                           local_turn_angle_deg=angle, local_turn_window_s=1., confidence=.85))
    assert r.vehicle_turn.valid
    assert r.vehicle_turn.angle_deg == angle
    assert r.vehicle_turn.direction == direction
    r.road.status = 'fail'
    assert r.vehicle_turn.angle_deg == angle


def test_straight_resets_old_turn_angle_to_zero():
    r = result(VisualMotion(valid=True, direction='straight', turn_angle_deg=-70.,
                           local_turn_angle_deg=-.3, confidence=.9))
    assert r.vehicle_turn.angle_deg == 0.
    assert r.vehicle_turn.direction == 'straight'


def test_failed_motion_does_not_substitute_a_different_angle_definition():
    r = result(VisualMotion(note='跟踪暂不可用'))
    assert not r.vehicle_turn.valid and math.isnan(r.vehicle_turn.angle_deg)
    assert r.vehicle_turn.direction == 'unknown'


@pytest.mark.parametrize('direction', ['right', 'straight'])
def test_missing_recent_angle_does_not_fall_back_to_cumulative_yaw_or_rate(direction):
    r = result(VisualMotion(valid=True, direction=direction, turn_angle_deg=-70.,
                           yaw_rate_deg_s=-5., confidence=.9))
    assert not r.vehicle_turn.valid and math.isnan(r.vehicle_turn.angle_deg)


def test_primary_csv_separates_recent_angle_from_preserved_event_yaw(tmp_path):
    r = result(VisualMotion(valid=True, direction='right', turn_angle_deg=-45.,
                           local_turn_angle_deg=-4.5, local_turn_window_s=.75,
                           local_turn_horizon_s=1., confidence=.9))
    primary = SteeringCSV(tmp_path/'steering.csv')
    diagnostic = FrameCSV(tmp_path/'frames.csv', 12)
    for record in [r, result(VisualMotion())]:
        primary.write(record)
        diagnostic.write(record, {})
    primary.close(); diagnostic.close()
    with (tmp_path/'steering.csv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        assert [key for key in reader.fieldnames if key.endswith('_deg')]==[
            'vehicle_turn_angle_deg', 'front_wheel_reference_deg', 'steering_wheel_reference_deg',
            'cumulative_yaw_angle_deg', 'recent_yaw_angle_deg', 'turn_reference_raw_deg', 'turn_preview_bearing_deg',
            'steering_wheel_angle_deg', 'steering_wheel_noise_std_deg', 'road_preview_angle_deg',
            'steering_wheel_filter_target_deg']
        rows = list(reader)
    with (tmp_path/'frames.csv').open(encoding='utf-8-sig', newline='') as f:
        detail = list(csv.DictReader(f))
    assert float(rows[0]['vehicle_turn_angle_deg']) == r.vehicle_turn.angle_deg
    assert rows[0]['vehicle_turn_angle_deg'] == detail[0]['vehicle_turn_angle_deg']
    assert rows[1]['vehicle_turn_angle_deg'] == '' and rows[1]['valid'] == '0'
    assert rows[0]['front_wheel_reference_deg'] == '6.0'
    assert rows[0]['steering_wheel_reference_deg'] == ''
    assert float(rows[0]['vehicle_turn_angle_deg']) == -4.5
    assert rows[0]['recent_yaw_angle_deg'] == detail[0]['recent_yaw_angle_deg'] == '-4.5'
    assert float(rows[0]['cumulative_yaw_angle_deg']) == -45.
    assert float(detail[0]['motion_turn_angle_deg']) == -45.
    assert rows[0]['turn_angle_definition'] == detail[0]['turn_angle_definition'] == 'measured_recent_yaw_within_current_turn'
    assert rows[0]['local_turn_window_s'] == detail[0]['local_turn_window_s'] == '0.75'
    assert rows[0]['local_turn_horizon_s'] == detail[0]['local_turn_horizon_s'] == '1.0'
    assert rows[1]['cumulative_yaw_angle_deg'] == detail[1]['cumulative_yaw_angle_deg'] == ''
