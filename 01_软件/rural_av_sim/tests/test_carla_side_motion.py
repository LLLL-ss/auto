"""Offline replays of the first visible flank in Town10HD_Opt, spawn 49."""
from dataclasses import replace
from time import monotonic
from types import SimpleNamespace

import pytest

from ruralav.carla_traffic import Projection, Traffic, review_traffic
from ruralav.types import Obstacle


# PassD, analysis frame 16 (camera 3111). The provisional detection has no
# track yet. The server sent clear=False. Exercise the confirmed case separately.
FLANK = Projection((527, 215, 639, 443), -1.16e-8, -1.069382, True, False)


def camera(*actors, age=0.):
    return SimpleNamespace(shape=(480, 640, 3), carla_traffic=Traffic(3111, monotonic()-age, actors))


def side():
    return Obstacle(None, 'car', .6875, (562., 286., 639., 434.5), zone='near', in_corridor=True,
                    x_m=1.864, y_m=-1.947, distance_m=1.043, distance_source='metric3d')


def test_clipped_vehicle_range_survives_uncertain_motion_but_stop_evidence_is_kept():
    car = side()
    assert review_traffic(camera(FLANK), [car]) == [side()]
    assert car.distance_source == 'carla_actor'
    assert car.distance_m == pytest.approx(1.069382)
    assert car.distance_lateral_m == pytest.approx(-1.069382)


@pytest.mark.parametrize('left', [False, True])
def test_only_confirmed_parallel_flank_can_be_excluded(left):
    actor, car = replace(FLANK, clear=True), side()
    if left:
        actor = replace(actor, box=(0, 215, 112, 443), lateral_m=1.069382)
        car = replace(car, box=(0., 286., 77., 434.5), y_m=1.947)
    lead = Obstacle(2, 'car', .9, (261, 231, 379, 320), in_corridor=True, x_m=1.)
    walker = Obstacle(3, 'person', .9, car.box, in_corridor=True)
    assert review_traffic(camera(actor), [car, lead, walker]) == [lead, walker]
    assert car.distance_m == pytest.approx(1.069382)


@pytest.mark.parametrize('patch', [dict(box=(554, 286, 631, 434)), dict(box=(562, 244, 639, 392)),
                                   dict(box=(596, 270, 639, 435)), dict(score=.42),
                                   dict(detector_box=(554, 286, 631, 434)), dict(observation_age_s=.1)])
def test_unverified_flank_stays_in_advice(patch):
    car = replace(side(), **patch)
    assert review_traffic(camera(replace(FLANK, clear=True)), [car]) == [car]
    assert car.distance_source == 'metric3d'


def test_stale_projection_or_overlapping_pedestrian_vetoes_flank_association():
    actor = replace(FLANK, clear=True)
    walker = Projection((579, 240, 591, 427), 0., 0., False, False)
    for image in (camera(actor, age=1.), camera(actor, walker)):
        car = side()
        assert review_traffic(image, [car]) == [side()]
        assert car.distance_source == 'metric3d'


def test_weak_duplicate_makes_a_strong_parallel_association_ambiguous():
    strong = replace(side(), box=FLANK.box)
    weak = replace(strong, track_id=2, detector_box=FLANK.box, score=.35)
    keep = review_traffic(camera(replace(FLANK, clear=True)), [strong, weak])
    assert keep == [strong, weak]
    assert strong.distance_source == weak.distance_source == 'metric3d'


def test_walker_under_tracked_box_but_outside_raw_box_vetoes_association():
    actor = replace(FLANK, clear=True)
    walker = Projection((500, 235, 524, 421), 0., 0., False, False)
    car = replace(side(), track_id=8, detector_box=actor.box, box=(504., 216., 639., 438.))
    assert review_traffic(camera(actor, walker), [car]) == [car]
    assert car.distance_source == 'metric3d'


def test_cut_in_across_camera_center_keeps_visual_stop_distance():
    # CutinC, frame 2751. The projected body still starts right of centre,
    # while the tracked box already straddles it and lateral clearance is zero.
    actor = Projection((321, 227, 469, 346), 2.5153, 0., True, False)
    car = replace(side(), track_id=1, box=(302.366, 227.037, 483.993, 324.362), x_m=2.1)
    keep = review_traffic(camera(actor), [car])
    assert len(keep) == 1 and keep[0].x_m == 2.1
    assert car.distance_m == pytest.approx(2.5153)
