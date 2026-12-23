"""Regression for stable measured and trigger-only CARLA traffic-light signals."""
from types import SimpleNamespace as NS

import pytest

from vserver.carla_obstacles import LaneSignals


def measured_signal(gap, color, lane_id=2, reported_lane_id=None):
    stop = NS(road_id=9, lane_id=lane_id if reported_lane_id is None else reported_lane_id, s=50.)
    lane_s = 50. + (gap + 2.5) * (1 if lane_id > 0 else -1)
    lane = NS(road_id=9, lane_id=lane_id, s=lane_s, is_junction=False)
    lamp = NS(id=91, get_stop_waypoints=lambda: [stop], get_state=lambda: color)
    world = NS(get_actors=lambda: NS(filter=lambda kind: [lamp]))
    vehicle = NS(bounding_box=NS(location=NS(x=.12), extent=NS(x=2.38)),
                 get_traffic_light=lambda: None)
    return LaneSignals(world, vehicle), lane, lamp


@pytest.mark.parametrize(('gap', 'lane_id'), [(1.5, 2), (64., 2), (1.5, -2), (64., -2)])
def test_verified_green_keeps_stop_distance_and_matching_actor_id(gap, lane_id):
    signals, lane, lamp = measured_signal(gap, 'Green', lane_id)

    result = signals.read(lane)

    assert result == ('green', pytest.approx(gap), lamp.id)
    assert len(result) == 3
    # Existing camera clients decode the green color from LAMP-1.
    assert b'CARLA-LAMP-1' in LaneSignals.annotate(b'abcd', result)


@pytest.mark.parametrize(('color', 'expected'), [
    ('Red', 'red'),
    ('Yellow', 'yellow'),
    ('Green', 'green'),
])
def test_measured_stop_colors_have_actor_identity_but_unavailable_lane_is_none(color, expected):
    signals, lane, lamp = measured_signal(8., color)
    assert signals.read(lane) == (expected, pytest.approx(8.), lamp.id)

    lane.lane_id = 1
    assert signals.read(lane) == ('none', 0.)


def test_trigger_only_green_has_no_unverified_actor_identity():
    lamp = NS(id=91, get_stop_waypoints=lambda: [NS(road_id=9, lane_id=1, s=50.)],
              get_state=lambda: 'Green')
    world = NS(get_actors=lambda: NS(filter=lambda kind: [lamp]))
    vehicle = NS(bounding_box=NS(location=NS(x=.12), extent=NS(x=2.38)),
                 get_traffic_light=lambda: lamp)
    lane = NS(road_id=9, lane_id=2, s=53., is_junction=False)

    assert LaneSignals(world, vehicle).read(lane) == ('green', 0.)


def test_no_matching_lane_signal_uses_the_stable_none_pair():
    signals, lane, _lamp = measured_signal(8., 'Red', reported_lane_id=1)

    assert signals.read(lane) == ('none', 0.)


def test_measured_signal_reporting_none_uses_the_stable_none_pair():
    signals, lane, lamp = measured_signal(8., 'None')

    assert signals.read(lane) == ('none', 0.)
