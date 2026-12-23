"""Sim 3598. ByteTrack narrowed the detector's flank box on the way in."""
from dataclasses import replace
from time import monotonic
from types import SimpleNamespace as NS

import pytest

from ruralav.carla_traffic import Projection, Traffic, review_traffic
from ruralav.types import Obstacle


SIDE = Projection((472, 218, 639, 461), 6.687e-8, -1.041844, True, True)
OBS = Obstacle(2, 'car', .7744, (540.736, 272.6, 609.664, 425.5),
               detector_box=(495.5, 266., 639.5, 419.), x_m=1.954, y_m=-1.857,
               distance_m=1.060, distance_source='metric3d', in_corridor=True, zone='near')


def observe(*actors, age=0.):
    return NS(shape=(480, 640, 3), carla_traffic=Traffic(3598, monotonic()-age, actors))


@pytest.mark.parametrize('left', [True, False])
def test_clipped_detector_with_centred_narrow_track_requires_side_evidence(left):
    actor, car = SIDE, replace(OBS)
    if left:
        def mirror(b):
            return 639-b[2], b[1], 639-b[0], b[3]
        actor = replace(actor, lateral_m=-actor.lateral_m, box=mirror(actor.box))
        car = replace(car, box=mirror(car.box), detector_box=mirror(car.detector_box), y_m=-car.y_m)
    lead = Obstacle(3, 'car', .9, (282, 241, 368, 327), x_m=1., in_corridor=True)
    assert review_traffic(observe(actor), [car, lead]) == [lead]
    assert car.distance_source == 'carla_actor'
    assert car.distance_m == pytest.approx(1.041844)


@pytest.mark.parametrize('patch', [dict(score=.61), dict(y_m=1.857), dict(y_m=-.4), dict(x_m=5.),
                                   dict(detector_box=(495.5, 266., 617., 419.)), dict(track_id=None),
                                   dict(box=(490., 273., 565., 425.)), dict(box=(543., 232., 613., 388.)),
                                   dict(box=(540., 271., 555., 425.)), dict(wiper_contact_occluded=True),
                                   dict(observation_age_s=.1), dict(classification_source='track_hold')])
def test_unverified_contact_keeps_stop(patch):
    car = replace(OBS, **patch)
    assert review_traffic(observe(SIDE), [car]) == [replace(OBS, **patch)]


def test_duplicate_ambiguous_and_stale_clipped_detection_retains_stop():
    walker = Projection((526, 229, 552, 327), 0., 0., False, False)
    for image in (observe(SIDE, walker), observe(SIDE, age=1.), observe(replace(SIDE, clear=False)),
                  observe(replace(SIDE, forward_m=.4)), observe(replace(SIDE, lateral_m=-.81))):
        assert review_traffic(image, [replace(OBS)]) == [OBS]
    duplicate = replace(OBS, track_id=5)
    assert review_traffic(observe(SIDE), [replace(OBS), duplicate]) == [OBS, duplicate]


def test_only_other_intersecting_footprints_veto_clipped_association():
    lead = Projection((275, 210, 365, 315), 3.4, 0., True, False)
    unrelated = Projection((202, 238, 224, 267), 0., 0., False, False)
    for actors in ((SIDE, lead, unrelated), (lead, unrelated, SIDE)):
        obs = replace(OBS)
        center = Obstacle(4, 'car', .94, lead.box, in_corridor=True, x_m=8.)
        keep = review_traffic(observe(*actors), [obs, center])
        assert len(keep) == 1 and keep[0].track_id == 4 and keep[0].x_m == 3.4
        assert obs.distance_source == 'carla_actor'
    for box in ((490, 302, 502, 365), (436, 244, 499, 269), (568, 423, 630, 455)):
        assert review_traffic(observe(SIDE, replace(lead, box=box)), [replace(OBS)]) == [OBS]


@pytest.mark.parametrize('shape', [None, (), (640,), (480, None), (480, float('inf')), (480, 630), (300, 640)])
def test_unusable_image_geometry_preserves_observation(shape):
    image = observe(SIDE)
    image.shape = shape
    assert review_traffic(image, [replace(OBS)]) == [OBS]


@pytest.mark.parametrize('box', [None, (500, 266, 639), (float('nan'), 250, 639, 420), (500, 236, None, 442)])
def test_invalid_cuboid_or_tracker_cannot_release_stop(box):
    assert review_traffic(observe(replace(SIDE, box=box)), [replace(OBS)]) == [OBS]
    car = replace(OBS, box=box)
    assert review_traffic(observe(SIDE), [car]) == [replace(car)]


@pytest.mark.parametrize('patch', [dict(x_m=None), dict(y_m=float('inf')), dict(score=float('nan')),
                                   dict(y_m=None), dict(x_m=float('nan')), dict(track_id=float('nan'))])
def test_invalid_ground_contact_or_identity_cannot_release_stop(patch):
    car = replace(OBS, **patch)
    assert review_traffic(observe(SIDE), [car]) == [replace(OBS, **patch)]
