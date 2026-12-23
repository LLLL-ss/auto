"""Exercise both sides and mixed branches with the late-pass geometry of sim 3503."""
from types import SimpleNamespace as NS

import pytest

from vserver.carla_traffic import _observed_pass, _parallel


def point(x, y):
    return NS(x=x, y=y, z=0.)


def pose(x, y, yaw=0.):
    return NS(location=point(x, y), rotation=NS(yaw=yaw))


def overtaking(side=1, *, drift=0., turn=0., age=.03, first=12.8, relative=2.4,
               bend=0., near_ego=False, inward=False, missing=False, redirect=False,
               same=False, converge=False, junction=False, tracked=True, widen=False,
               hole=False, rolling=False, retreat=False, swap=False, other_junction=False, invalid=''):
    def snapshot(t):
        def state(x, y, vx):
            return NS(get_transform=lambda: pose(x, y), get_velocity=lambda: point(vx, 0.),
                      get_acceleration=lambda: point(0., 0.), get_angular_velocity=lambda: NS(z=turn))
        pair = {1: state(7.5*t, 0., 7.5), 2: state(6.7+(7.5+relative)*t, (3.04-drift*t)*side,
                                                   7.5+relative if rolling else 0.)}
        return NS(timestamp=NS(elapsed_seconds=9.+t), find=pair.get)

    def waypoint(p, **options):
        other = abs(p.y) > 1.5
        y = 3.5*side if other else 0.
        lane_id = -2 - (side if other and not same else 0)

        def wp(x, y, yaw, road=8, is_junction=False, width=3.5):
            return NS(transform=pose(x, y, yaw), road_id=road, lane_id=lane_id,
                      lane_width=width, is_junction=is_junction, junction_id=10 if is_junction else -1)

        lane = wp(p.x, y, 0., is_junction=junction)
        def ahead(d):
            x = p.x+d
            if (not other and not near_ego) or d < (first if other else 11.):
                return [wp(x, y, bend)]
            if missing:
                return []
            rotation = (-1 if inward else 1) * side * max(0., d-first-1.)*4.
            offset = -side*.45 if converge else side*max(0., d-first-1.)**2*.015
            straight = wp(x, y, 0., 15, True)
            split = wp(x, y+offset, rotation, 16, True, 4.5 if widen else 3.5)
            if invalid == 'position':
                split.transform.location.y = side * float('inf')
            if invalid == 'longitudinal':
                split.transform.location.x = float('nan')
            if invalid == 'heading':
                split.transform.rotation.yaw = float('nan')
            if invalid == 'width':
                split.lane_width = None
            if invalid == 'ego_width':
                lane.lane_width = float('-inf')
            if invalid == 'junction':
                split.junction_id = straight.junction_id = None
            if invalid == 'waypoint':
                return [straight, None]
            if invalid == 'next':
                return None
            if retreat and d == 17:
                split.transform.location.y = y
            if swap and d == 17:
                straight.road_id, split.road_id = 16, 15
            if other_junction:
                for entry in (straight, split):
                    entry.junction_id = int(d)
            return [split] if redirect else [straight, split]
        lane.next = ahead
        return lane

    road = NS(get_waypoint=waypoint)
    snap = snapshot(0.)
    if not tracked:
        return _parallel(road, snap.find(1), snap.find(2), 1., 0., 1.04)
    history = [snapshot(i*.02) for i in range(-27, 1) if not hole or i >= -16]
    return _observed_pass(history, snap, snapshot(age), 1, 2, road, 1., 0., 1.04)


@pytest.mark.parametrize('side', [-1, 1])
def test_far_straight_and_outward_turn_do_not_cancel_observed_pass(side):
    assert overtaking(side)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', [dict(inward=True), dict(near_ego=True), dict(bend=9.), dict(drift=.3),
                                  dict(redirect=True), dict(missing=True), dict(first=8.), dict(age=.25),
                                  dict(turn=2.), dict(same=True), dict(converge=True), dict(junction=True),
                                  dict(widen=True), dict(relative=.3, first=11.), dict(tracked=False, first=3.),
                                  dict(hole=True), dict(rolling=True), dict(retreat=True), dict(swap=True),
                                  dict(other_junction=True)])
def test_turn_merge_drift_stale_and_missing_evidence_remain_conservative(side, case):
    assert not overtaking(side, **case)


@pytest.mark.parametrize('missing', ['position', 'longitudinal', 'heading', 'width', 'ego_width',
                                     'junction', 'waypoint', 'next'])
def test_missing_or_nonfinite_map_evidence_keeps_stop(missing):
    assert not overtaking(invalid=missing)
