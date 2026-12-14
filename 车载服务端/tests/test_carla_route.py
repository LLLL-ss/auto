"""CARLA topology regression tests without the native simulator."""
import sys
from types import SimpleNamespace

import pytest

from vserver.carla_route import LaneRoute


class Waypoint:
    def __init__(self, section, x):
        self.road_id = 716
        self.section_id = section
        self.lane_id = -1
        self.is_junction = False
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, distance=lambda p: abs(p.x - x)))
        self.rest = []

    def next_until_lane_end(self, step):
        assert step == 1.
        return self.rest


@pytest.fixture
def make_route(monkeypatch):
    # Only the CARLA enum is external. Build and traverse the real directed graph.
    options = SimpleNamespace(LANEFOLLOW=1)
    monkeypatch.setitem(sys.modules, 'agents.navigation.local_planner', SimpleNamespace(RoadOption=options))

    def make(edges, start):
        carla = SimpleNamespace(LaneType=SimpleNamespace(Driving='Driving'))
        return LaneRoute(SimpleNamespace(get_topology=lambda: edges), start, carla)
    return make


def test_consecutive_sections_of_one_road_are_only_sampled_once(make_route):
    # As on Town07 road 716, lane-end sampling crosses a very short middle section.
    start, middle, end, back = Waypoint(0, 0), Waypoint(1, 1), Waypoint(2, 1.02), Waypoint(3, 6)
    end.rest = [Waypoint(2, i) for i in range(2, 6)]
    middle.rest = list(end.rest)
    start.rest = [middle, *end.rest]
    back.rest = [Waypoint(3, i) for i in range(5, 0, -1)]
    route = make_route([(start, middle), (middle, end), (end, back), (back, start)], start)
    plan = route.extend(set())
    assert [wp.transform.location.x for wp, _ in plan[:8]] == [0, 1, 1.02, 2, 3, 4, 5, 6]
    assert len(plan) >= 250


def test_route_bypasses_discontinuous_junction_branch_and_nonlocal_self_link(make_route):
    # Town03 has a nominal junction merge one lane too far away. Town06 also
    # names a long section as its own successor, even though its ends don't meet.
    start, broken, end = Waypoint(0, 0), Waypoint(1, 5), Waypoint(2, 4)
    start.rest = [Waypoint(0, i) for i in range(1, 4)]
    broken.is_junction = True
    end.rest = [Waypoint(2, i) for i in range(3, 0, -1)]
    route = make_route([(start, broken), (broken, start), (start, start),
                        (start, end), (end, start)], start)
    plan = route.extend(set())
    assert [wp.transform.location.x for wp, _ in plan[:9]] == [0, 1, 2, 3, 4, 3, 2, 1, 0]
    assert len(plan) >= 250


def test_route_refuses_to_bridge_a_gap_if_no_valid_exit_exists(make_route):
    first, distant = Waypoint(0, 0), Waypoint(1, 12)
    with pytest.raises(ValueError, match='连续'):
        make_route([(first, distant), (distant, first)], first).extend(set())


def test_dead_end_can_be_left_by_changing_lanes_before_its_end(make_route, monkeypatch):
    # Town06 inner lane 48 has no direct exit. A legal move to its neighbour
    # is available well before the lane terminates.
    start, dead, through, back = (Waypoint(0, -1), Waypoint(1, 0), Waypoint(2, 0), Waypoint(3, 60))
    dead.rest = [Waypoint(1, i) for i in range(1, 60)]
    through.rest = [Waypoint(2, i) for i in range(1, 60)]
    back.rest = [Waypoint(3, i) for i in range(59, -1, -1)]
    for p, q in zip([dead, *dead.rest], [through, *through.rest]):
        p.lane_change = 'Right'
        p.get_right_lane = lambda q=q: q
        q.lane_type = 'Driving'
        q.lane_change = 'NONE'
    for wp in [back, *back.rest]:
        wp.lane_change = 'NONE'
    # The test geometry is a single overlapping centreline.
    monkeypatch.setattr(LaneRoute, '_blend', staticmethod(lambda points, other, carla: other))
    topology = [(start, dead), (dead, dead), (through, back), (back, start)]
    route = make_route(topology, start)
    assert len(route.extend(set())) >= 250
    with pytest.raises(ValueError, match='起点'):
        make_route(topology, dead).extend(set())
