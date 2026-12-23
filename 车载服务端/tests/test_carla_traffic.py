"""Route-mode JPEG round trips from independent cuboids, without a running simulator."""
from dataclasses import replace
from itertools import product
from math import cos, radians, sin
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from ruralav.carla_camera import decode_frame
from ruralav.carla_traffic import decode_traffic, review_traffic
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, StopTarget, TrafficSignal
from vserver.carla_traffic import annotate_traffic


JPEG = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))[1].tobytes()


def point(x, y, z=0.):
    return NS(x=x, y=y, z=z)


def pose(x, y, yaw=0.):
    return NS(location=point(x, y), rotation=NS(yaw=yaw))


def car(index, x, y, yaw=0., vx=5., vy=0., ay=0., turn=0., kind='vehicle.test'):
    c, s = cos(radians(yaw)), sin(radians(yaw))

    def vertices(tf):
        return [point(tf.location.x + c*i - s*j, tf.location.y + s*i + c*j, k)
                for i, j, k in product((-2., 2.), (-1., 1.), (0., 1.5))]

    actor = NS(id=index, type_id=kind, attributes={'base_type': 'car'},
               bounding_box=NS(get_world_vertices=vertices))
    state = NS(id=index, get_transform=lambda: pose(x, y, yaw), get_velocity=lambda: point(vx, vy),
               get_angular_velocity=lambda: point(0., 0., turn), get_acceleration=lambda: point(0., ay))
    return actor, state


def scene(*others, ego=None, curve=0., junction=False, same_lane=False):
    ego = ego or car(1, 0., 0.)
    actors, states = zip(ego, *others)
    snapshot = NS(frame=70, timestamp=NS(elapsed_seconds=14.), find={s.id: s for s in states}.get)
    world = NS(get_snapshot=lambda: snapshot, get_actors=lambda: actors)
    camera = pose(1.6, 0.)
    camera.location.z = 1.35
    camera.get_inverse_matrix = lambda: [[1, 0, 0, -1.6], [0, 1, 0, 0], [0, 0, 1, -1.35]]
    image = NS(width=640, height=480, transform=camera, frame=70, timestamp=14.)

    def lane(p, project_to_road=False):
        current = -2 if same_lane or abs(p.y) < 1.5 else -2 + (1 if p.y < 0 else -1)
        wp = NS(road_id=8, lane_id=current, transform=pose(p.x, p.y), is_junction=junction)
        wp.next = lambda d: [NS(road_id=8, lane_id=current, transform=pose(p.x+d, p.y, curve),
                                is_junction=junction)]
        return wp

    return world, ego[0], image, NS(get_waypoint=lane)


def sample(*others, **options):
    world, ego, image, road = scene(*others, **options)
    jpeg = annotate_traffic(world, ego, image, JPEG, 90., road_map=road)
    assert jpeg[:4] == b'\xff\xd8\xff\xfe'
    comment = memoryview(jpeg)[6:4+int.from_bytes(jpeg[4:6], 'big')]
    rgb = decode_frame(np.frombuffer(jpeg, np.uint8))
    assert rgb.carla_traffic == decode_traffic(comment, 640, 480)
    assert rgb.carla_traffic is not None and rgb.carla_traffic.frame == image.frame
    return rgb, comment


def detection(box):
    return Obstacle(1, 'car', .91, box, in_corridor=True, zone='truncated', ttc_s=.45,
                    x_m=3.4, distance_m=3.4, distance_forward_m=3.4, distance_lateral_m=0.)


def advise(observations, signal=None):
    cfg = dict(advisory=dict(slow_ttc_s=4., stop_ttc_s=1.5, slow_dist_m=10., stop_dist_m=5.,
                             lost_stop_s=3., release_frames=3))
    return AdvisoryFSM(cfg).update(RoadGeometry(status='ok', confidence=.95), observations,
                                   0., True, speed_mps=5., signal=signal).state


@pytest.mark.parametrize('side', [-1, 1])
def test_one_metre_parallel_clearance_releases_only_the_side_car(side):
    image, _ = sample(car(2, 3.6, side*3., vx=9.))
    # A 90 degree lens gives f=320. Nearest visible lateral edge is y=2, x=4 from lens.
    box = (480, 216, 639, 456) if side == 1 else (0, 216, 160, 456)
    seen = [detection(box)]
    assert advise(seen) == 'STOP'
    keep = review_traffic(image, seen)
    assert not keep and advise(keep) == 'CRUISE'
    assert len(seen) == 1 and seen[0].in_corridor and seen[0].ttc_s == .45
    assert seen[0].distance_m == 1. and seen[0].distance_lateral_m == -side
    assert seen[0].distance_forward_m == 0. and seen[0].distance_source == 'carla_actor'
    # Both rectangles are 2 m wide.  This is the edge-to-edge clearance
    # (y=1..2, not the 3 m distance between their centres).
    assert abs(3. * side) - 2. == pytest.approx(1.)
    red = TrafficSignal(state='red', stop=StopTarget('stop_line', 7.))
    assert advise(keep, red) == 'WAIT'
    pedestrian = replace(detection(box), cls='person')
    assert pedestrian in review_traffic(image, [detection(box), pedestrian])
    assert pedestrian.distance_m == 3.4


def test_a_stopped_vehicle_in_the_same_lane_still_requires_a_stop():
    image, _ = sample(car(2, 5., 0., vx=0.), same_lane=True)
    actor = image.carla_traffic.actors[0]
    target = detection(actor.box)
    assert actor.vehicle and not actor.clear
    assert review_traffic(image, [target])
    assert advise([target]) == 'STOP'
    # The actor's measured box surface is 1 m beyond the ego front envelope.
    assert target.distance_forward_m == pytest.approx(1.)
    assert target.distance_lateral_m == pytest.approx(0.)
    assert target.distance_m == pytest.approx(1.)


@pytest.mark.parametrize('offset', [4.0, 4.5, 6.0])
def test_roadside_vehicle_with_wide_actual_clearance_is_not_exempted(offset):
    image, _ = sample(car(2, 10., 2. + offset, vx=5.))
    actor = image.carla_traffic.actors[0]
    target = detection(actor.box)
    keep = review_traffic(image, [target])
    assert actor.vehicle and not actor.clear
    assert keep and advise(keep) == 'STOP'


@pytest.mark.parametrize('position, expected', [((10., 0.), 6.), ((7., 6.), 5.), ((5., 0.), 1.)])
def test_bumper_and_diagonal_distances_are_surface_gaps(position, expected):
    image, _ = sample(car(2, *position, vx=0.))
    actor = image.carla_traffic.actors[0]
    if position == (10., 0.):
        # Rear face is 6.4 m from the lens, 6 m from our front bumper.
        np.testing.assert_allclose(actor.box, (270, 232.5, 370, 307.5), atol=.51)
    seen = [detection(actor.box)]
    keep = review_traffic(image, seen)
    assert keep and advise(keep) == 'STOP'
    assert seen[0].distance_m == pytest.approx(expected)
    assert seen[0].distance_forward_m == pytest.approx(position[0]-4.)
    assert seen[0].distance_lateral_m == pytest.approx(-max(0., position[1]-2.))
    assert seen[0].distance_origin == 'ego_body' and not seen[0].distance_estimated


@pytest.mark.parametrize('kwargs, options', [
    ({'vy': -.7}, {}), ({'ay': -.6}, {}), ({'turn': .2}, {}), ({'yaw': 12.}, {}),
    ({'yaw': 90.}, {}), ({'yaw': 180., 'vx': -4.}, {}), ({'vx': -1.}, {}),
    ({'y': 2.45}, {}), ({}, {'ego': car(1, 0., 0., turn=.2)}), ({}, {'junction': True}),
    ({}, {'curve': 10.}), ({}, {'same_lane': True}), ({'vy': float('nan')}, {}),
])
def test_uncertain_turn_or_conflict_keeps_stop(kwargs, options):
    image, _ = sample(car(2, 3.6, **{'y': 3., **kwargs}), **options)
    assert advise(review_traffic(image, [detection(image.carla_traffic.actors[0].box)])) == 'STOP'


def test_matched_lead_never_inherits_a_side_car_exemption():
    image, _ = sample(car(2, 3.6, 3.), car(3, 9., 0.))
    side = detection((480, 216, 639, 456))
    lead = replace(detection((261, 231, 379, 320)), track_id=3, ttc_s=12., zone='mid', x_m=17.)
    keep = review_traffic(image, [side, lead])
    assert [ob.track_id for ob in keep] == [3] and lead.distance_m == pytest.approx(5.)
    assert keep[0].x_m <= 5.


def test_dropped_duplicate_stale_or_crossing_evidence_never_clears_a_detection(monkeypatch):
    image, comment = sample(car(2, 3.6, 3.))
    box = (480, 216, 639, 456)
    ob = detection(box)
    for fields in ({'cls': 'person'}, {'cls': 'bicycle'}, {'detection_source': 'optical_flow'},
                   {'classification_source': 'track_hold'}, {'score': .2}, {'observation_age_s': .2},
                   {'detector_box': (310, 215, 639, 445)}, {'box': (510, 230, 530, 270)},
                   {'detector_box': box, 'box': (280, 215, 630, 452)}, {'wiper_contact_occluded': True}):
        unproven = replace(ob, **fields)
        assert review_traffic(image, [unproven]) == [unproven] and unproven.distance_m == 3.4
    assert len(review_traffic(image, [ob, replace(ob, track_id=4)])) == 2
    assert decode_traffic(comment, 639, 480) is None
    for size in range(len(comment)):
        assert decode_traffic(comment[:size], 640, 480) is None
    for i in range(len(comment)):
        corrupted = bytearray(comment)
        corrupted[i] ^= 1
        assert decode_traffic(memoryview(corrupted), 640, 480) is None
    assert review_traffic(np.asarray(image), [ob]) == [ob]
    monkeypatch.setattr('ruralav.carla_traffic.monotonic', lambda: image.carla_traffic.sent + 2.)
    assert review_traffic(image, [ob]) == [ob] and ob.distance_m == 3.4


@pytest.mark.parametrize('other_kind', ['vehicle.test', 'walker.pedestrian.0001'])
def test_overlapping_actor_projections_are_ambiguous(other_kind):
    image, _ = sample(car(2, 3.6, 3.), car(3, 3.7, 3.1, kind=other_kind))
    result = review_traffic(image, [detection((480, 216, 639, 456))])
    assert result and result[0].distance_m == 3.4


def test_snapshot_must_match_the_exposure_even_if_actors_have_moved_since():
    world, ego, image, road = scene(car(2, 3.6, 3.))
    matched = world.get_snapshot()
    world.get_snapshot = lambda: NS(frame=71, timestamp=NS(elapsed_seconds=14.2))
    assert annotate_traffic(world, ego, image, JPEG, 90., road_map=road) == JPEG
    previous = annotate_traffic(world, ego, image, JPEG, 90., snapshots=(matched,), road_map=road)
    assert previous != JPEG
    world.get_snapshot = lambda: NS(frame=80, timestamp=NS(elapsed_seconds=16.))
    assert annotate_traffic(world, ego, image, JPEG, 90., snapshots=(matched,), road_map=road) == JPEG
    image.timestamp = 15.
    world.get_snapshot = lambda: matched
    assert annotate_traffic(world, ego, image, JPEG, 90., road_map=road) == JPEG


def test_cached_shapes_use_new_snapshot_poses_without_actor_round_trips():
    from vserver.carla_traffic import actor_shapes
    world, ego, image, road = scene(car(2, 10., 0.))
    shapes = actor_shapes(world, ego)
    world.get_actors = lambda: pytest.fail('camera must not make an actor-list RPC')
    world.get_snapshot().find(2).get_transform = lambda: pose(8., 0.)
    jpg = annotate_traffic(world, ego, image, JPEG, 90., road_map=road, shapes=shapes)
    data = decode_frame(np.frombuffer(jpg, np.uint8)).carla_traffic
    assert data.actors[0].forward_m == pytest.approx(4.)


def test_repeated_world_ticks_and_actor_replacement_do_not_refetch_existing_dimensions():
    from vserver.carla_traffic import ShapeCatalog
    ego, a, b = [car(i, i*5., 0.)[0] for i in (1, 2, 3)]
    class Access:
        seen = set()

        def __init__(self, actor):
            self.actor = actor
            self.id, self.type_id, self.attributes = actor.id, actor.type_id, actor.attributes

        @property
        def bounding_box(self):
            assert self.id not in self.seen, 'repeated remote bounding box query'
            self.seen.add(self.id)
            return self.actor.bounding_box

    current = {1: ego, 2: Access(a)}
    world = NS(get_snapshot=lambda: [NS(id=k) for k in current],
               get_actors=lambda ids: [current[i] for i in ids if i in current])
    cache = ShapeCatalog()
    assert [shape.id for shape in cache.refresh(world, ego)] == [2]
    assert [shape.id for shape in cache.refresh(world, ego)] == [2]
    current[3] = Access(b)
    assert sorted(s.id for s in cache.refresh(world, ego)) == [2, 3]
    del current[2]
    assert [shape.id for shape in cache.refresh(world, ego)] == [3]
    del current[3]
    assert cache.refresh(world, ego) == ()


def delayed_image(other, latest_other, *, latest_ego=None):
    world, ego, image, road = scene(other)
    exposure = world.get_snapshot()
    later = scene(latest_other, ego=latest_ego or car(1, 1., 0.))[0].get_snapshot()
    later.frame = 71
    later.timestamp.elapsed_seconds = 14.2
    world.get_snapshot = lambda: later
    jpeg = annotate_traffic(world, ego, image, JPEG, 90., snapshots=(exposure,), road_map=road)
    return decode_frame(np.frombuffer(jpeg, np.uint8))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('speed', [0., .2, 6.])
def test_passing_a_waiting_or_slow_adjacent_vehicle_requires_consistent_poses(side, speed):
    other = car(2, 3.6, 3.*side, vx=speed)
    image = delayed_image(other, car(2, 3.6 + .2*speed, 3.*side, vx=speed))
    ob = detection(image.carla_traffic.actors[0].box)
    assert review_traffic(image, [ob]) == []
    assert ob.distance_lateral_m == pytest.approx(-side)
    if speed == 0.:
        single, _ = sample(other)
        # Map-verified same-frame lane geometry is sufficient.  A later
        # snapshot is necessary only when the camera exposure itself is stale.
        assert advise(review_traffic(single, [detection(ob.box)])) == 'CRUISE'


@pytest.mark.parametrize('other, ego', [
    (car(2, 4.6, 2.5), None), (car(2, 4.6, 2.9), None), (car(2, 4.6, -3.), None),
    (car(2, 4.6, 3.), car(1, 1., .25)), (car(2, 4.6, 3., vy=-.15), None),
    (car(2, 4.6, 3., ay=-.12), None), (car(2, 4.6, 3., vx=-.1), None),
])
def test_latest_pose_and_closing_motion_veto_clearance_but_do_not_replace_exposure_range(other, ego):
    image = delayed_image(car(2, 3.6, 3.), other, latest_ego=ego)
    ob = detection((480, 216, 639, 456))
    assert advise(review_traffic(image, [ob])) == 'STOP'
    assert ob.distance_m == pytest.approx(1.) and ob.distance_lateral_m == pytest.approx(-1.)


@pytest.mark.parametrize('side', [-1, 1])
def test_observed_parallel_motion_survives_zero_actor_speed_and_tiny_steer(side):
    # PassE 3600. A position-driven vehicle reports zero velocity. A single
    # exposure is insufficient evidence but two intervals agree with its lane.
    def frame(t, drift=0., turn=.04, curve=0., junction=False, same_lane=False):
        ego = car(1, 7.7*t, 0., vx=7.7, turn=turn)
        other = car(2, 4.7+10.*t, (3.04+drift)*side, vx=0.)
        world, vehicle, image, road = scene(other, ego=ego, curve=curve, junction=junction, same_lane=same_lane)
        current = world.get_snapshot()
        current.frame = 100 + round(t*100)
        current.timestamp.elapsed_seconds = 14.+t
        image.frame, image.timestamp = current.frame, 14.+t
        return world, vehicle, image, road, current

    def observe(*, drift=0., shift=0., **kw):
        world, vehicle, image, road, exposure = frame(0., **kw)
        recent = frame(.03, shift, **kw)[-1]
        world.get_snapshot = lambda: recent
        snapshots = (frame(-.32, 2*drift, **kw)[-1], frame(-.16, drift, **kw)[-1], exposure)
        packet = annotate_traffic(world, vehicle, image, JPEG, 90., snapshots=snapshots, road_map=road)
        rgb = decode_frame(np.frombuffer(packet, np.uint8))
        return rgb.carla_traffic.actors[0]

    assert observe().clear
    for unsafe in (dict(drift=.08), dict(shift=-.06), dict(turn=3.), dict(curve=9.),
                   dict(same_lane=True), dict(junction=True)):
        assert not observe(**unsafe).clear


def _stepped_neighbor(side, *, cut_in=0., freeze=False, hole=False, jump=0., **road_options):
    # Like the position-driven actor in Town10HD_Opt, camera frame 3776.
    # The world advances every 20 ms, the passed poses update less often.
    # The last two short samples alone alias its 10 m/s speed to 6.25 m/s.
    def state(i):
        t = i * .02
        step = (i // 5) * .1
        if freeze:
            step = min(step, -.2)
        offset = jump if i == -11 else 0.
        y = (3.045 + cut_in * max(0., -t)) * side
        moving = car(2, 5.3 + 10.*step + offset, y, vx=0.)
        world, vehicle, image, road = scene(moving, ego=car(1, 7.5*t, 0., vx=7.5, turn=.04), **road_options)
        snapshot = world.get_snapshot()
        snapshot.frame, snapshot.timestamp.elapsed_seconds = 100 + i, 14. + t
        image.frame, image.timestamp = snapshot.frame, 14. + t
        return world, vehicle, image, road, snapshot

    world, vehicle, image, road, exposure = state(0)
    history = [state(i)[-1] for i in range(-31, 0) if not hole or i < -15]
    history.append(exposure)
    latest = state(1)[-1]
    world.get_snapshot = lambda: latest
    payload = annotate_traffic(world, vehicle, image, JPEG, 90., snapshots=history, road_map=road)
    return decode_frame(np.frombuffer(payload, np.uint8))


@pytest.mark.parametrize('side', [-1, 1])
def test_stepped_overtake_does_not_generate_a_front_car_stop(side):
    image = _stepped_neighbor(side)
    actor = image.carla_traffic.actors[0]
    seen = detection(actor.box)
    assert advise(review_traffic(image, [seen])) == 'CRUISE'
    assert seen.distance_lateral_m == pytest.approx(-1.045*side)


@pytest.mark.parametrize('case', [dict(cut_in=.4), dict(freeze=True), dict(hole=True),
                                  dict(jump=2.), dict(curve=8.), dict(same_lane=True), dict(junction=True)])
def test_stepped_overtake_cannot_hide_drift_missing_history_or_a_branch(case):
    image = _stepped_neighbor(1, **case)
    actor = image.carla_traffic.actors[0]
    assert not actor.clear
    assert advise(review_traffic(image, [detection(actor.box)])) == 'STOP'


@pytest.mark.parametrize('failed_operation', ['get_waypoint', 'next'])
def test_lane_lookup_failure_keeps_exposure_geometry_without_an_exemption(failed_operation):
    world, ego, image, road = scene(car(2, 3.6, 3.))

    def unavailable(*args, **kwargs):
        raise RuntimeError('unavailable map')

    if failed_operation == 'get_waypoint':
        road.get_waypoint = unavailable
    else:
        waypoint = road.get_waypoint(point(0., 0.))
        waypoint.next = unavailable
        road.get_waypoint = lambda *args, **kwargs: waypoint
    jpeg = annotate_traffic(world, ego, image, JPEG, 90., road_map=road)
    rgb = decode_frame(np.frombuffer(jpeg, np.uint8))
    ob = detection((480, 216, 639, 456))
    assert advise(review_traffic(rgb, [ob])) == 'STOP'
    assert ob.distance_m == pytest.approx(1.)
