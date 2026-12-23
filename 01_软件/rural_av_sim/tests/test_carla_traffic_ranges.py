"""Regression cases from the Town10HD lead and passing vehicles."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ruralav import carla_traffic
from ruralav.carla_traffic import Projection, Traffic, review_traffic
from ruralav.types import Obstacle


def camera(*actors):
    return SimpleNamespace(shape=(480, 640, 3), carla_traffic=Traffic(3125, carla_traffic.monotonic(), actors))


def lead():
    return Obstacle(1, 'car', .4746, (307.56, 239.12, 330.44, 256.51),
                    detector_box=(307.5, 239., 330.5, 256.5), x_m=21.96,
                    distance_m=10.598, distance_source='ground_depth_fused', in_corridor=True)


def test_same_frame_weak_lead_updates_display_only():
    actor = Projection((308, 238, 332, 257), 20.108, 0., True, False)
    vehicle = lead()
    advisory = review_traffic(camera(actor), [vehicle])
    assert vehicle.distance_source == 'carla_actor'
    assert vehicle.distance_m == pytest.approx(20.108)
    assert vehicle.distance_estimated and vehicle.distance_confidence <= vehicle.score
    assert advisory == [lead()]


def test_small_distant_car_matches_despite_tracker_size_jitter():
    actor = Projection((330, 239, 343, 248), 41.4293, -.8117, True, False)
    vehicle = replace(lead(), score=.1277, box=(326.96, 237.41, 343.65, 248.44),
                      detector_box=(330., 238.25, 341., 248.75), distance_m=13.711)
    advisory = review_traffic(camera(actor), [vehicle])
    assert vehicle.distance_text == '约 41.4 m'
    assert advisory[0].distance_m == 13.711


def test_distant_enlarged_box_needs_agreeing_contact_points_and_ground_range():
    actor = Projection((333, 239, 348, 250), 36.177, -1.045, True, False)
    vehicle = replace(lead(), score=.235, box=(328.92, 234.21, 352.95, 249.4),
                      detector_box=(332., 233., 352., 249.75), x_m=38.545, distance_m=12.14)
    for changed in (replace(vehicle, x_m=12.), replace(vehicle, detector_box=(332., 233., 352., 254.)),
                    replace(vehicle, box=(324., 234., 348., 249.))):
        review_traffic(camera(actor), [changed])
        assert changed.distance_m == 12.14
    advisory = review_traffic(camera(actor), [vehicle])
    assert vehicle.distance_text == '约 36.2 m'
    assert advisory[0].distance_m == 12.14


def test_weak_side_match_cannot_release_a_stop():
    actor = Projection((380, 234, 458, 290), 6., -1., True, True)
    vehicle = replace(lead(), box=actor.box, detector_box=actor.box, ttc_s=.5, zone='near')
    advisory = review_traffic(camera(actor), [vehicle])
    assert vehicle.distance_source == 'carla_actor'
    assert len(advisory) == 1 and advisory[0].ttc_s == .5


@pytest.mark.parametrize('patch', [dict(detector_box=None), dict(detection_source='optical_flow'),
                                   dict(score=.08), dict(wiper_contact_occluded=True),
                                   dict(box=(325, 240, 351, 260)), dict(observation_age_s=.1)])
def test_weak_match_requires_current_consistent_detector_and_tracker(patch):
    actor = Projection((308, 238, 332, 257), 20.108, 0., True, False)
    vehicle = replace(lead(), **patch)
    assert review_traffic(camera(actor), [vehicle]) == [vehicle]
    assert vehicle.distance_source == 'ground_depth_fused'


def test_ambiguous_and_duplicate_associations_keep_original_estimate():
    actor = Projection((308, 238, 332, 257), 20.108, 0., True, False)
    pedestrian = Projection((309, 235, 319, 260), 0., 0., False, False)
    vehicle = lead()
    assert review_traffic(camera(actor, pedestrian), [vehicle]) == [lead()]
    assert review_traffic(camera(actor), [vehicle, lead()]) == [lead(), lead()]
    assert vehicle.distance_source == 'ground_depth_fused'


def test_town01_queue_can_label_the_large_lead_but_never_release_the_stop():
    # The parked coupe fills the image centre. Two far-away cars project
    # entirely inside it. They cannot be the source of the large detection.
    actors = [Projection((202, 208, 441, 391), 1.579, .001, True, False),
              Projection((296, 234, 335, 266), 13.103, .008, True, False),
              Projection((270, 234, 294, 254), 24.492, 1.876, True, False)]
    original = replace(lead(), score=.897, box=(224.94, 221.96, 418.42, 352.),
                       detector_box=(225.5, 222., 418., 352.), distance_m=.644, x_m=3.24)
    car = replace(original)
    assert review_traffic(camera(*actors), [car]) == [original]
    assert car.distance_text == '约 1.6 m' and car.distance_estimated
    for suspect in (replace(actors[1], vehicle=False), replace(actors[1], forward_m=2.),
                    replace(actors[1], box=(200, 210, 444, 356)), replace(actors[1], box=(400, 230, 450, 260))):
        car = replace(original)
        assert review_traffic(camera(actors[0], suspect), [car]) == [original]
        assert car.distance_m == .644


def test_overlapping_distant_queue_uses_the_visible_lead_for_display_only():
    # Town01, camera 3375. The second car is entirely behind the first.
    front = Projection((311, 237, 335, 255), 23.4067, -.0001, True, False)
    behind = Projection((312, 238, 328, 250), 34.9302, -.0001, True, False)
    original = replace(lead(), score=.428, box=(309.58, 237.82, 336.22, 254.23),
                       detector_box=(310.5, 237.75, 335.5, 254.25), x_m=25.483, distance_m=12.741)
    for pair in ((front, behind), (behind, front)):
        car = replace(original)
        assert review_traffic(camera(*pair), [car]) == [original]
        assert car.distance_text == '约 23.4 m' and car.distance_confidence <= car.score

    # An unresolved second footprint or contradictory ground / tracker evidence
    # must not borrow the larger vehicle's range.
    for suspect in (replace(behind, vehicle=False), replace(behind, forward_m=25.),
                    replace(behind, box=(311, 238, 333, 252)), replace(behind, box=(312, 242, 328, 254)),
                    replace(behind, box=(308, 238, 324, 250))):
        car = replace(original)
        assert review_traffic(camera(front, suspect), [car]) == [original]
        assert car.distance_m == 12.741
    for altered in (replace(original, x_m=35.), replace(original, x_m=float('nan')),
                    replace(original, box=(309., 237., 336., 250.)), replace(original, score=.12)):
        review_traffic(camera(front, behind), [altered])
        assert altered.distance_m == 12.741
    duplicates = [replace(original, track_id=i) for i in (4, 5)]
    review_traffic(camera(front, behind), duplicates)
    assert all(ob.distance_m == 12.741 for ob in duplicates)


def test_three_car_queue_tolerates_a_one_pixel_projection_edge_for_display():
    # Town01, camera 4838. The leftmost projection extends one pixel beyond the lead.
    actors = [Projection((282, 228, 372, 297), 5.5708, -.0607, True, False),
              Projection((305, 236, 336, 260), 17.0944, -.1198, True, False),
              Projection((281, 235, 301, 252), 28.523, 1.4743, True, False)]
    original = replace(lead(), cls='truck', score=.600, box=(286.14, 230.75, 366.83, 290.99),
                       detector_box=(286., 230.875, 367., 291.), x_m=7.109, distance_m=3.42, ttc_s=.5)
    car = replace(original)
    assert review_traffic(camera(*actors), [car]) == [original]
    assert car.distance_text == '约 5.6 m' and car.distance_estimated


def test_queue_label_cannot_cancel_a_stronger_lead_constraint():
    front = Projection((270, 220, 370, 300), 6., 0., True, False)
    behind = Projection((300, 220, 342, 245), 18., 0., True, False)
    # Only the lower detection has a single, unambiguous actor. A weak full
    # silhouette from another track must not undo that obstacle's tighter x_m.
    lower = (270, 245, 370, 300)
    strong = replace(lead(), score=.8, box=lower, detector_box=lower, x_m=10.2)
    weak = replace(lead(), track_id=2, score=.42, box=front.box, detector_box=front.box, x_m=7.2)
    for inputs in ((strong, weak), (weak, strong)):
        cars = [replace(ob) for ob in inputs]
        advice = review_traffic(camera(front, behind), cars)
        assert {ob.track_id: ob.x_m for ob in advice} == {1: 6., 2: 7.2}
        assert sum(ob.distance_source == 'carla_actor' for ob in cars) == 1
