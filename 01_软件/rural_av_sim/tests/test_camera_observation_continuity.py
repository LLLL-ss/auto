"""Uneven image processing must not turn measured clear paint into stale steering."""
import numpy as np
import pytest

from ruralav.planning.marked_lane import MarkedLane
from ruralav.planning.observation import interrupted
from test_camera_stop_stability import PROFILES, profile
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH, PAVEMENT


# Intervals between independent exposures taken as a vehicle overtook on the left.
INTERVALS = (.2406, .1135, .2363, .2146, .1571, .37954)


@pytest.mark.parametrize('path', PROFILES)
def test_uneven_sampling_keeps_a_current_measured_lane(path):
    lane = MarkedLane(profile(path), CAM, VEH)
    image = road_image()
    times = np.cumsum((0., *INTERVALS))
    for t in times[:-1]:
        previous = lane.update(image, PAVEMENT, t, 2.6, False)
    assert previous.valid
    current = lane.update(image, PAVEMENT, times[-1], 2.6, False)
    assert current.valid and current.observation_age_s == 0.
    assert current.source == 'painted_lane' and current.target_x_m == 7.
    assert not lane.update(image, np.zeros_like(PAVEMENT), times[-1]+.2, 2.6, False).valid
    assert not lane.update(image, PAVEMENT, times[-1]+.4, 2.6, False).valid


@pytest.mark.parametrize('gaps,dt,ceiling', [
    (INTERVALS[:-1], .37954, .35),  # A configured shorter limit always wins.
    (INTERVALS[:-1], .45, .70),
    ((.1, .1, .1, .1, .1), .30, .70),
    ((.1, .1, .39, .1, .1), .30, .70),  # One outlier cannot justify another.
    ((.1, .11, .1, .1, .1), .26, .70),
    ((.2, .2, .2, .2, .2), 0., .70),
    ((.2, .2, .2, .2, .2), -.1, .70),
])
def test_lost_and_repeated_frames_still_require_new_observations(gaps, dt, ceiling):
    times = np.cumsum((0., *gaps)).tolist()
    assert interrupted(times[-1]+dt, times, ceiling)
