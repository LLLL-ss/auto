"""A visible lead can stand just beyond the end of the painted corridor."""
from dataclasses import replace

import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, TrafficSignal
from test_camera_stop_stability import PROFILES, profile


def lead(distance, confidence, *, status="low"):
    return Obstacle(2, "truck", .78 if status == "estimated" else .47,
                    (290., 234., 357., 287.), detector_box=(290., 234., 357., 287.),
                    distance_m=distance, distance_forward_m=distance, distance_lateral_m=-.055,
                    distance_observation_m=distance, distance_source="ground_depth_fused",
                    distance_status=status, distance_confidence=confidence)


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("light", ["none", "green"])
def test_visible_queue_does_not_release_when_fused_range_confidence_dips(path, light):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status="ok")
    signal = TrafficSignal(state=light, raw_state=light)

    def observe(t, objects):
        return fsm.update(road, objects, t, True, signal, 0.,
                          corridor_available=True, corridor_verified=True)

    # Rounded camera observations 67–81. The other car was still stationary
    # throughout. On frame 77 the old controller restarted into the queue.
    for t, d, c in [(60.514, 3.853, .526), (60.760, 3.788, .501), (60.976, 3.816, .617)]:
        assert observe(t, [lead(d, c, status="estimated")]).state == "WAIT"
    for t, d, c in [(61.133, 3.849, .370), (61.321, 3.817, .410), (61.518, 3.831, .348),
                    (61.719, 3.782, .318), (61.902, 3.781, .317), (62.080, 3.755, .311),
                    (62.211, 3.761, .336), (62.415, 3.740, .336), (62.569, 3.767, .322),
                    (62.777, 3.740, .393), (62.949, 3.770, .346), (63.107, 3.744, .278)]:
        assert observe(t, [lead(d, c)]).state == "WAIT", t

    # Once the queue clears, a different parked car to the right is harmless.
    side = replace(lead(4., .36), track_id=3, box=(348., 236., 380., 255.),
                   distance_lateral_m=-1.85, edge_flank=True)
    for i in range(1, 10):
        cleared = observe(63.107 + i*.2, [side])
    assert cleared.state == "CRUISE" and cleared.blocker_index is None


@pytest.mark.parametrize("change", [{"lane_outside": True}, {"edge_flank": True},
                                    {"distance_lateral_m": 1.85}, {"observation_age_s": .3},
                                    {"detection_source": "optical_flow"}, {"distance_borrowed": True},
                                    {"box": (20., 205., 140., 360.)}, {"distance_conflict": True},
                                    {"wiper_contact_occluded": True}, {"distance_source": "track_predicted"},
                                    {"distance_forward_m": 8., "distance_m": 8.}, {"track_id": 13}])
def test_weak_measurement_cannot_inherit_a_departed_queue(change):
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status="ok")
    car = lead(3.8, .56, status="estimated")
    assert fsm.update(road, [car], 0., True, speed_mps=0., corridor_verified=True).state == "WAIT"
    for i in range(1, 12):
        other = replace(lead(3.7, .33), **change)
        advice = fsm.update(road, [other], i*.2, True, speed_mps=0., corridor_verified=True)
    assert advice.state == "CRUISE"


@pytest.mark.parametrize('interruption', ['jump', 'rewind', 'reset', 'missing', 'lost_corridor'])
def test_a_reused_track_id_cannot_inherit_a_queue_after_a_break(interruption):
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    car = lead(3.8, .56, status='estimated')
    assert fsm.update(road, [car], 5., True, speed_mps=0.).state == 'WAIT'
    if interruption == 'reset':
        fsm.reset()
    elif interruption == 'missing':
        fsm.update(road, [], 5.1, True, speed_mps=0.)
    elif interruption == 'lost_corridor':
        fsm.update(road, [], 5.1, True, speed_mps=0., corridor_available=False)
    t = {'jump': 6., 'rewind': 0.}.get(interruption, 5.2)
    for i in range(10):
        result = fsm.update(road, [lead(3.7, .33)], t + i*.15, True, speed_mps=0.)
    assert result.state == 'CRUISE'
