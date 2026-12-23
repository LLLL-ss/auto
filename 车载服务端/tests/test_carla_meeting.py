"""Route-mode CARLA meetings. A body gap can disambiguate the no-corridor fallback."""
from dataclasses import replace
from itertools import product
from math import atan2, cos, degrees, hypot, radians, sin
from time import monotonic
from types import SimpleNamespace as NS
import struct
import zlib

import pytest

from ruralav.carla_traffic import Projection, Traffic, decode_traffic, review_traffic
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, StopTarget, TrafficSignal
from vserver.carla_traffic import annotate_traffic


def point(x, y, z=0.):
    return NS(x=x, y=y, z=z)


def pose(x, y, yaw):
    return NS(location=point(x, y), rotation=NS(yaw=yaw))


def meeting(*, radius=48., ego_speed=.75, speed=6., drift=0., offset=0., shift=0., yaw_error=0.,
            turn_error=0., accel_error=0., reverse=False, missing=False, interruption=False,
            short=False, age=.02, width=.92, marking='SolidSolid', color='Yellow', change='NONE',
            junction=False, branch=False, kink=False, unknown_edges=False, wrong_road=False,
            head_on=False, wrong_lane=False, only_latest=False, no_accel=False, separation=6.85):
    # Two concentric lanes, in opposite directions. The camera faces +X.
    def centre(r, angle):
        return r*sin(angle), r*cos(angle)-radius

    def state(t, other):
        r = radius + (-1.75 if other and not head_on else 1.75)
        v = -speed if other else ego_speed
        angle = ((separation if other else 0.) + v*t*(-1 if reverse and other else 1))/r
        displacement = offset + drift*t + (shift if t > 0 else 0.) if other else 0.
        if other and interruption and -.111 < t < -.09:
            displacement += .6
        tf = pose(*centre(r+displacement, angle), (180.+yaw_error if other else 0.)-degrees(angle))
        lateral = drift if other else 0.
        vx, vy = v*cos(angle)+lateral*sin(angle), -v*sin(angle)+lateral*cos(angle)
        acc = -v*v/r + (accel_error if other else 0.)
        yaw_rate = -degrees(v/r) + (turn_error if other else 0.)
        item = NS(get_transform=lambda: tf, get_velocity=lambda: point(vx, vy),
                  get_angular_velocity=lambda: point(0., 0., yaw_rate))
        if not (other and no_accel):
            item.get_acceleration = lambda: point(acc*sin(angle), acc*cos(angle))
        return item

    def capture(t):
        pair = {1: state(t, False), 2: state(t, True)}
        if missing and t < 0 or only_latest and t > 0:
            del pair[2]
        return NS(frame=500+round(t*100), timestamp=NS(elapsed_seconds=10.+t), find=pair.get)

    def waypoint(p, project_to_road=False):
        y = hypot(p.x, p.y+radius)-radius
        if unknown_edges and abs(y) < 1.:
            return None
        side = 1 if y < 0. else -1
        angle = atan2(p.x, p.y+radius)
        r = radius-side*1.75
        yaw = (180. if side == 1 else 0.)-degrees(angle)
        if kink and p.x < -2.:
            yaw += 15.
        lane = NS(road_id=3 if wrong_road and side == 1 else 4, section_id=1, lane_id=-1 if wrong_lane else side,
                  lane_width=3.5, is_junction=junction, lane_type='Driving', transform=pose(*centre(r, angle), yaw),
                  left_lane_marking=NS(type=marking, color=color, lane_change=change))
        lane.next = lambda d: [] if branch else [waypoint(point(*centre(r, angle-side*d/r)))]
        return lane

    def vertices(tf):
        c, s = cos(radians(tf.rotation.yaw)), sin(radians(tf.rotation.yaw))
        return [point(tf.location.x+c*x-s*y, tf.location.y+s*x+c*y, z)
                for x, y, z in product((-2.4, 2.4), (-width, width), (0., 1.5))]

    ego, other = (NS(id=i, car=True, bounding_box=NS(get_world_vertices=vertices)) for i in (1, 2))
    history = [capture(i*.02) for i in range(-4 if short else -22, 1)]
    camera = NS(get_inverse_matrix=lambda: [[1, 0, 0, -1.6], [0, 1, 0, -1.75], [0, 0, 1, -1.35]])
    image = NS(width=640, height=480, transform=camera, frame=500, timestamp=10.)
    jpeg = annotate_traffic(NS(get_snapshot=lambda: capture(age)), ego, image, b'\xff\xd8\xff\xd9', 100.,
                            snapshots=history, road_map=NS(get_waypoint=waypoint), shapes=(other,))
    packet = decode_traffic(jpeg[6:4+int.from_bytes(jpeg[4:6], 'big')], 640, 480)
    assert packet and packet.frame == 500
    return NS(shape=(480, 640, 3), carla_traffic=packet)


# Sim 8383 raw detector, tracker and ground points. The GUI overwrote the original
# range components, so these approximate the logged 1.7 m visual WAIT.
OBS = Obstacle(5, 'car', .9126, (0., 231.125, 199.968, 335.5), detector_box=(.125, 230.25, 176.5, 344.25),
               zone='mid', x_m=3.796, y_m=3.110, distance_m=1.7, distance_forward_m=1.4, distance_lateral_m=.964)


def advice(objects, signal=None):
    cfg = dict(advisory=dict(slow_ttc_s=4., stop_ttc_s=1.5, slow_dist_m=10., stop_dist_m=5.,
                             lost_stop_s=3., release_frames=8))
    return AdvisoryFSM(cfg).update(RoadGeometry(status='ok', confidence=.95), objects, 0., True,
                                   speed_mps=.75, signal=signal, corridor_available=False).state


@pytest.mark.parametrize('radius', [32., 48., 70., 120.])
def test_slow_curve_meeting_uses_body_gap_for_fallback_and_keeps_other_hazards(radius):
    image = meeting(radius=radius)
    body, = image.carla_traffic.actors
    target = replace(OBS, box=body.box, detector_box=body.box)
    assert advice([target]) == 'WAIT'
    keep = review_traffic(image, [target])
    assert advice(keep) == 'CRUISE'
    assert body.opposing and not body.clear and len(keep) == 1 and keep[0].x_m == OBS.x_m
    assert keep[0].distance_lateral_m == pytest.approx(body.lateral_m)
    assert advice(keep, TrafficSignal(state='red', stop=StopTarget('stop_line', 4.))) == 'WAIT'
    assert advice(keep+[replace(OBS, cls='person', in_corridor=True)]) == 'STOP'


@pytest.mark.parametrize('options', [dict(ego_speed=4.), dict(speed=0.), dict(speed=-3.), dict(drift=.8),
    dict(offset=.75), dict(shift=.15), dict(yaw_error=8.), dict(turn_error=9.), dict(accel_error=3.),
    dict(reverse=True), dict(missing=True), dict(only_latest=True), dict(interruption=True), dict(short=True),
    dict(age=.25), dict(width=1.5), dict(marking='Broken'), dict(color='White'), dict(change='Left'),
    dict(junction=True), dict(branch=True), dict(kink=True), dict(unknown_edges=True), dict(wrong_road=True),
    dict(wrong_lane=True), dict(head_on=True), dict(no_accel=True), dict(shift=float('nan'))])
def test_uncertain_lane_motion_or_body_keeps_braking(options):
    image = meeting(**options)
    body, = image.carla_traffic.actors
    assert body.vehicle and not body.clear and not body.opposing
    target = replace(OBS, box=body.box, detector_box=body.box, in_corridor=bool(options.get('head_on')))
    assert advice(review_traffic(image, [target])) == ('STOP' if target.in_corridor else 'WAIT')


def historical_packet(kind=3, age=.407, extra=False):
    msg = b'CARLA-TRAFFIC-1' + struct.pack('>HHQd4HffB', 640, 480, 8383, monotonic()-age,
                                         0, 222, 183, 371, 2.029, 1.982, kind)
    if extra:
        msg += struct.pack('>4HffB', 197, 298, 258, 339, 1.3, .58, 1)
    msg += struct.pack('>I', zlib.crc32(msg))
    return NS(shape=(480, 640, 3), carla_traffic=decode_traffic(msg, 640, 480))


def test_historical_boxes_need_independent_same_frame_meeting_confirmation():
    assert advice(review_traffic(historical_packet(kind=1), [replace(OBS)])) == 'WAIT'
    assert advice(review_traffic(historical_packet(), [replace(OBS)])) == 'CRUISE'


def test_correction_does_not_transfer_to_a_second_track_or_later_exposure():
    assert advice(review_traffic(historical_packet(), [replace(OBS), replace(OBS, track_id=4)])) == 'WAIT'
    prior, = review_traffic(historical_packet(), [replace(OBS, ttc_s=.75)])
    assert prior.track_id == OBS.track_id and prior.ttc_s == .75 and prior.y_m == OBS.y_m
    assert advice([prior]) == 'CRUISE'
    assert advice(review_traffic(historical_packet(kind=1), [replace(OBS)])) == 'WAIT'
    assert advice(review_traffic(historical_packet(kind=4), [replace(OBS)])) == 'WAIT'


def test_unrelated_lead_still_triggers_fallback_stop_during_meeting():
    lead = replace(OBS, track_id=7, box=(261., 222., 372., 340.), detector_box=(261., 222., 372., 340.),
                   x_m=3.2, y_m=0., distance_forward_m=2., distance_lateral_m=0., distance_m=2.)
    for observations in ([replace(OBS), lead], [lead, replace(OBS)]):
        keep = review_traffic(historical_packet(), observations)
        assert len(keep)==2 and advice(keep)=='WAIT'
        assert next(ob for ob in keep if ob.track_id==lead.track_id).distance_lateral_m==0.


@pytest.mark.parametrize('flags', [dict(age=.7), dict(extra=True)])
def test_stale_or_ambiguous_measurement_keeps_wait(flags):
    assert advice(review_traffic(historical_packet(**flags), [replace(OBS)])) == 'WAIT'


@pytest.mark.parametrize('fields', [dict(y_m=.2), dict(score=.6), dict(track_id=None), dict(in_corridor=True),
    dict(y_m='bad'), dict(x_m=float('nan')), dict(y_m=None), dict(x_m=15.), dict(box=(0., 235., 330., 342.)),
    dict(observation_age_s=.1), dict(cls='person'), dict(detector_box=None), dict(wiper_contact_occluded=True)])
def test_contradictory_visual_observations_keep_original_stop(fields):
    obs = replace(OBS, **fields)
    assert advice(review_traffic(historical_packet(), [obs])) == ('STOP' if obs.in_corridor else 'WAIT')


# Physical oncoming vehicle at sim 6427. Measured before review_traffic, with
# a recently reassigned track just as the two front bumpers draw abreast.
FLANK = Projection((0, 223, 168, 404), .01909576, 1.475878, True, False, True)
CLIPPED = Obstacle(28, 'car', .743164, (0., 231.8, 184.7903, 369.9), detector_box=(.375, 232., 156.375, 374.5),
                   x_m=2.79053, y_m=2.36541, zone='mid', distance_m=1.374516, distance_source='metric3d',
                   distance_forward_m=.6670003, distance_lateral_m=1.201834)


def flank_image(*actors):
    return NS(shape=(480,640,3), carla_traffic=Traffic(6427, monotonic()-.312, actors))


def test_meeting_at_longitudinal_overlap_corroborated_by_aligned_clipped_boxes():
    assert advice([CLIPPED]) == 'WAIT'
    keep = review_traffic(flank_image(FLANK), [replace(CLIPPED)])
    assert advice(keep) == 'CRUISE'
    assert len(keep) == 1 and keep[0].track_id == CLIPPED.track_id
    assert keep[0].distance_lateral_m == pytest.approx(1.475878)
    lead = replace(CLIPPED, track_id=3, in_corridor=True, box=(316.,224.,370.,344.), detector_box=None)
    assert advice(review_traffic(flank_image(FLANK), [replace(CLIPPED), lead])) == 'STOP'


@pytest.mark.parametrize(('score', 'expected'), [(0.70, 'CRUISE'), (0.699, 'WAIT')])
def test_clipped_opposing_meeting_uses_a_bounded_confidence_floor(score, expected):
    obj = replace(CLIPPED, score=score)
    assert advice(review_traffic(flank_image(FLANK), [replace(obj)])) == expected
    if expected == 'CRUISE':
        assert advice(review_traffic(flank_image(FLANK), [obj, replace(obj, track_id=29)])) == 'WAIT'
        assert advice(review_traffic(flank_image(FLANK), [obj]),
                      signal=TrafficSignal(state='red', stop=StopTarget('stop_line', 4.))) == 'WAIT'


@pytest.mark.parametrize('fields', [dict(track_id=None), dict(score=.6), dict(detector_box=None),
    dict(box=(8.,231.,183.,370.)), dict(detector_box=(8.,232.,156.,374.)), dict(box=(0.,240.,179.,344.)),
    dict(detector_box=(.25,237.,137.,340.)), dict(y_m=.5), dict(x_m=5.), dict(observation_age_s=.1),
    dict(box=(0., 265., 184.7903, 369.9)),
    dict(cls='person'), dict(wiper_contact_occluded=True), dict(in_corridor=True)])
def test_partial_meeting_needs_consistent_track_detector_and_contact(fields):
    obj = replace(CLIPPED, **fields)
    assert advice(review_traffic(flank_image(FLANK), [obj])) == ('STOP' if obj.in_corridor else 'WAIT')


@pytest.mark.parametrize('actors', [(replace(FLANK, opposing=False),), (replace(FLANK, forward_m=.5),),
    (replace(FLANK, lateral_m=1.2),), (replace(FLANK, box=(9,223,168,404)),),
    (FLANK,Projection((181,287,195,332),0.,0.,False,False))])
def test_partial_meeting_needs_verified_side_by_side_body_and_no_other_overlap(actors):
    assert advice(review_traffic(flank_image(*actors), [replace(CLIPPED)])) == 'WAIT'


# Town10HD_Opt 8947. Only the rear quarter of the oncoming MKZ remains in view.
REAR = Projection((0, 223, 97, 401), 3.59921e-7, 1.32811, True, False, True)
UNTRACKED = Obstacle(None, 'car', .782715, (.125, 248.5, 69.3125, 397.), x_m=2.30885,
                     y_m=2.45306, zone='near', distance_m=1.34745, distance_source='metric3d',
                     distance_forward_m=.632518, distance_lateral_m=1.18977)


def test_clipped_rear_correction_keeps_the_obstacle_and_independent_stops():
    assert advice([UNTRACKED]) == 'WAIT'
    keep = review_traffic(flank_image(REAR), [replace(UNTRACKED)])
    assert advice(keep) == 'CRUISE'
    target, = keep
    assert target.distance_lateral_m == pytest.approx(1.32811)
    assert target.x_m == UNTRACKED.x_m and target.track_id is None
    assert advice(keep, TrafficSignal(state='red', stop=StopTarget('stop_line', 4.))) == 'WAIT'
    human = replace(UNTRACKED, cls='person', in_corridor=True, box=(311., 245., 349., 355.))
    assert advice(review_traffic(flank_image(REAR), [replace(UNTRACKED), human])) == 'STOP'
    assert advice(review_traffic(flank_image(REAR), [replace(UNTRACKED), replace(UNTRACKED)])) == 'WAIT'


@pytest.mark.parametrize('fields', [dict(score=.74), dict(track_id=1), dict(detector_box=UNTRACKED.box),
    dict(cls='truck'), dict(x_m=4.), dict(y_m=.1), dict(observation_age_s=.02), dict(zone='mid'),
    dict(box=(8., 248., 73., 397.)), dict(box=(0., 260., 69., 397.)), dict(box=(0., 248., 69., 377.)),
    dict(wiper_contact_occluded=True), dict(distance_source='ground_depth_fused')])
def test_untracked_rear_rejects_weak_or_contradictory_visual_evidence(fields):
    assert advice(review_traffic(flank_image(REAR), [replace(UNTRACKED, **fields)])) == 'WAIT'


def test_untracked_rear_needs_fresh_unique_projection_and_adequate_clearance():
    for actor in [replace(REAR, opposing=False), replace(REAR, lateral_m=1.31), replace(REAR, forward_m=.04)]:
        assert advice(review_traffic(flank_image(actor), [replace(UNTRACKED)])) == 'WAIT'
    walker = Projection((93, 300, 130, 390), 0., 0., False, False)
    image = flank_image(REAR, walker)
    assert advice(review_traffic(image, [replace(UNTRACKED)])) == 'WAIT'
    image.carla_traffic = Traffic(8947, monotonic()-.4, (REAR,))
    assert advice(review_traffic(image, [replace(UNTRACKED)])) == 'WAIT'


def test_narrow_flank_still_requires_verified_lanes_and_history():
    valid = dict(width=1.05, separation=2.3)
    image = meeting(**valid)
    body, = image.carla_traffic.actors
    assert 1.32 < body.lateral_m < 1.45 and body.opposing and not body.clear
    assert advice(review_traffic(image, [replace(UNTRACKED)])) == 'CRUISE'
    for changes in [dict(width=1.08), dict(separation=3.2), dict(drift=.5), dict(junction=True),
                    dict(marking='Broken'), dict(age=.1), dict(missing=True), dict(short=True)]:
        image = meeting(**{**valid, **changes})
        actor, = image.carla_traffic.actors
        assert not actor.opposing and not actor.clear
        assert advice(review_traffic(image, [replace(UNTRACKED)])) == 'WAIT'
