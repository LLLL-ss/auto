"""A short disagreement in ranging must not release a still visible queue."""
from dataclasses import replace

import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import RoadGeometry
from test_camera_stop_stability import PROFILES, profile
from test_queue_hold_replay import lead


def observe(fsm, t, *obstacles):
    return fsm.update(RoadGeometry(status="ok"), list(obstacles), t, True,
                      speed_mps=0., corridor_available=True, corridor_verified=True)


def conflict(source="ground_calibrated"):
    return replace(lead(4.315, .096), distance_status="conflict", distance_conflict=True,
                   distance_source=source)


@pytest.mark.parametrize("path", PROFILES)
def test_stationary_lead_stays_blocking_through_conflicts_then_clears(path):
    fsm = AdvisoryFSM(profile(path))
    side = replace(lead(3.6, .6, status="estimated"), track_id=7, distance_lateral_m=-1.8,
                   box=(347., 240., 380., 255.), detector_box=(347., 240., 380., 255.), edge_flank=True)
    # Rounded camera observations 71–88. The roof jumps while the contact
    # stays put. The two conflicts used to start a false clearance at 73.
    samples = [
        (64.336, lead(3.736, .55, status="estimated"), 232.),
        (64.533, lead(3.763, .35), 234.),
        (64.728, conflict(), 244.),
        (64.946, replace(conflict("height_prior"), distance_m=4.631, distance_forward_m=4.631), 244.),
        (65.165, lead(4.603, .33), 244.), (65.377, lead(3.868, .33), 233.),
        (65.558, lead(3.695, .33), 233.), (65.817, lead(3.661, .33), 233.),
        (65.961, lead(4.213, .33), 244.), (66.163, lead(4.425, .33), 244.),
        (66.394, lead(4.415, .33), 244.), (66.581, lead(3.758, .33), 233.),
        (66.823, lead(3.613, .33), 233.), (67.040, lead(4.233, .33), 244.),
        (67.231, lead(3.730, .33), 233.), (67.431, lead(3.609, .33), 233.),
        (67.632, lead(3.679, .55, status="estimated"), 234.), (67.794, lead(4.240, .33), 244.),
    ]
    for t, car, roof in samples:
        box = (291., roof, 358., 287.)
        advice = observe(fsm, t, side, replace(car, box=box, detector_box=box))
        assert (advice.state, advice.blocker_index) == ("WAIT", 1), t
    for i in range(1, fsm.release + 1):
        advice = observe(fsm, 67.794 + i*.2, side)
        assert advice.blocker_index is None
        assert advice.state == ("WAIT" if i < fsm.release else "CRUISE")


@pytest.mark.parametrize("source", ["ground_calibrated", "height_prior"])
def test_conflict_alone_never_creates_a_queue(source):
    fsm = AdvisoryFSM(profile(None))
    for i in range(10):
        assert observe(fsm, i*.1, conflict(source)).state == "CRUISE"


@pytest.mark.parametrize("change", [
    {"detection_source": "optical_flow"}, {"observation_age_s": .1}, {"distance_borrowed": True},
    {"wiper_contact_occluded": True}, {"distance_source": "track_predicted"},
    {"distance_target": "visible_surface"}, {"distance_conflict": False},
    {"lane_outside": True}, {"edge_flank": True}, {"track_id": 17}, {"cls": "person"},
    {"distance_lateral_m": .8}, {"distance_lateral_m": 1.25}, {"distance_forward_m": 6.}, {"detector_box": None},
    {"detector_box": (430., 230., 512., 300.)}, {"box": (430., 230., 512., 300.)},
])
def test_inconsistent_observation_breaks_continuity_even_if_low_range_returns(change):
    fsm = AdvisoryFSM(profile(None))
    assert observe(fsm, 1., lead(3.8, .6, status="estimated")).blocker_index == 0
    assert observe(fsm, 1.1, replace(conflict(), **change)).blocker_index is None
    for i in range(2, fsm.release + 1):
        advice = observe(fsm, 1. + i*.1, lead(3.8, .33))
    assert advice.state == "CRUISE"


@pytest.mark.parametrize("status", ["low", "conflict"])
def test_detector_and_tracker_must_agree_on_the_same_exposure(status):
    fsm = AdvisoryFSM(profile(None))
    assert observe(fsm, 1., lead(3.8, .6, status="estimated")).blocker_index == 0
    # Each rectangle overlaps the previous lead, but the detector is moving
    # away from the track in the opposite direction on this exposure.
    current = conflict() if status == "conflict" else lead(3.8, .33)
    split = replace(current, box=(303., 234., 370., 287.), detector_box=(277., 234., 344., 287.))
    assert observe(fsm, 1.2, split).blocker_index is None


def test_continuous_conflicts_must_still_match_the_last_fused_box():
    fsm = AdvisoryFSM(profile(None))
    assert observe(fsm, 1., lead(3.8, .6, status="estimated")).blocker_index == 0
    for i in range(1, 12):
        assert observe(fsm, 1. + i*.2, conflict()).blocker_index == 0
    # An outward-moving vehicle overlaps its previous box at each step.
    # It must not inherit the stop by walking away from the original lead.
    for i in range(1, 4):
        box = (290. + 8*i, 234., 357. + 8*i, 287.)
        advice = observe(fsm, 3.2 + i*.2, replace(conflict(), box=box, detector_box=box))
    assert advice.blocker_index is None
    assert observe(fsm, 4., lead(3.8, .33)).blocker_index is None


def test_conflict_after_a_detection_gap_cannot_restore_the_queue():
    fsm = AdvisoryFSM(profile(None))
    assert observe(fsm, 1., lead(3.8, .6, status="estimated")).blocker_index == 0
    assert observe(fsm, 1.6, conflict()).blocker_index is None
    assert observe(fsm, 1.8, lead(3.8, .33)).blocker_index is None
