""""The road is blocked: stop" needs the same finding over some time (advisory.hazard.block_confirm_s).

Found on a recording: a patch of weeds on a wide road was reported as blocking it. In two frames gaps in the
road mask just in front of the vehicle made the free side look closed; the third frame measured it free, but
two observations out of three were enough for the verdict, and the advice to stop then stayed for half a second.
"""
import copy

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.passing import HazardAssessor
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry

W, H = 1280, 720


def camera():
    return CameraModel(W, H, 1000., 1000., W/2, H/2, pitch=0., yaw=0., height_m=1.4, calibrated=True)


def road_mask(cam, y_right, y_left):
    """Road between two lateral positions (left positive), as a quarter-resolution mask."""
    mask = np.zeros((H//4, W//4), np.uint8)
    vs, us = np.mgrid[0:H//4, 0:W//4]
    x, y = cam.image_to_ground(us.ravel()*4+2., vs.ravel()*4+2.)
    mask.ravel()[np.isfinite(x) & (y >= y_right) & (y <= y_left)] = 1
    return mask


def rock(cam, forward=8., lateral=0., width=1.6, height=.8, track=900001):
    """A rock standing on the road: box from its foot line up to its top."""
    u, v = cam.ground_to_image([forward, forward], [lateral+width/2, lateral-width/2])
    _, top = cam.ground_to_image([forward*cam.height_m/(cam.height_m-height)], [lateral])
    return Obstacle(track, "rock", .5, (float(u[0]), float(top[0]), float(u[1]), float(v[0])), in_corridor=True,
                    zone="near", distance_m=forward, distance_forward_m=forward, distance_lateral_m=lateral)


def assessor(**hazard):
    cfg = copy.deepcopy(load_config(None))
    cfg["advisory"]["hazard"].update(hazard)
    return HazardAssessor(cfg, W, H)


def good_road():
    return RoadGeometry(status="ok", confidence=.9)


def verdicts(a, cam, roads, times=None, **shape):
    """The verdict after each frame; `roads` gives the road mask of each frame."""
    out = []
    for k, road in enumerate(roads):
        ob = rock(cam, **shape)
        a.update([ob], road, cam, k/16. if times is None else times[k])
        out.append(ob.clear_kind)
    return out


CAM = camera()
NARROW = road_mask(CAM, -2., 2.)       # 1.2 m beside a 1.6 m rock on either side: no way round
WIDE = road_mask(CAM, -2., 6.)         # 5.2 m on the left


def test_default_confirmation_time():
    assert assessor().block_confirm == pytest.approx(.5)
    assert load_config(None)["advisory"]["hazard"]["block_confirm_s"] == pytest.approx(.5)


def test_blocked_road_is_reported_once_it_has_been_seen_blocked_for_the_confirmation_time():
    seen = verdicts(assessor(), CAM, [NARROW]*12)
    # 16 frames a second: the ninth frame is 0.5 s after the first.
    assert seen[:8] == ["pending"]*8 and seen[8:] == ["blocked"]*4


def test_two_frames_without_a_way_round_do_not_stop_the_vehicle():
    """The recorded case: closed, closed, free - and then the object is no longer detected."""
    a, f = assessor(), AdvisoryFSM(load_config(None))
    kinds, states = [], []
    for k, road in enumerate([NARROW, NARROW, WIDE]):
        ob = rock(CAM)
        a.update([ob], road, CAM, k/16.)
        adv = f.update(good_road(), [ob], k/16., False, speed_mps=10.)
        kinds.append(ob.clear_kind)
        states.append(adv.state)
    assert kinds == ["pending"]*3
    assert states == ["SLOW"]*3 and "正在判断" in adv.reason
    for k in range(3, 20):                 # the object is gone
        states.append(f.update(good_road(), [], k/16., False, speed_mps=10.).state)
    assert "STOP" not in states and states[-1] == "CRUISE"


def test_without_the_confirmation_time_three_frames_decide_as_before():
    seen = verdicts(assessor(block_confirm_s=0.), CAM, [NARROW, NARROW, WIDE])
    assert seen == ["pending", "pending", "blocked"]


def test_a_way_round_is_still_given_after_three_observations():
    seen = verdicts(assessor(), CAM, [WIDE]*5)
    assert seen == ["pending", "pending", "bypass", "bypass", "bypass"]


def test_low_and_small_objects_are_not_delayed_either():
    low = verdicts(assessor(), CAM, [NARROW]*4, width=1.2, height=.06)
    small = verdicts(assessor(), CAM, [NARROW]*4, width=.4, height=.25)
    assert low == ["pending", "pending", "low", "low"]
    assert small == ["pending", "pending", "small", "small"]


def test_mostly_free_side_wins_over_a_few_closed_frames_however_long_it_lasts():
    seen = verdicts(assessor(), CAM, [NARROW, NARROW]+[WIDE]*14)
    assert "blocked" not in seen and seen[-1] == "bypass"


def test_the_time_counts_within_the_observation_window_only():
    """Observations older than window_s are dropped: a sighting long ago does not confirm today's."""
    times = [0., 1/16, 2/16, 10., 10+1/16, 10+2/16, 10+7/16, 10+8/16]
    seen = verdicts(assessor(), CAM, [NARROW]*len(times), times=times)
    assert seen == ["pending"]*7+["blocked"]


def test_sparse_detections_confirm_by_time_not_by_count():
    """Detected in every fourth frame only: three observations 0.5 s apart are enough."""
    assert verdicts(assessor(), CAM, [NARROW]*3, times=[0., .25, .5]) == ["pending", "pending", "blocked"]
    assert verdicts(assessor(), CAM, [NARROW]*3, times=[0., .2, .4]) == ["pending"]*3


def test_confirmed_blocked_road_gives_the_advice_to_stop():
    a, f = assessor(), AdvisoryFSM(load_config(None))
    states = []
    for k in range(12):
        ob = rock(CAM)
        a.update([ob], NARROW, CAM, k/16.)
        adv = f.update(good_road(), [ob], k/16., False, speed_mps=5.)
        states.append(adv.state)
    assert states[:8] == ["SLOW"]*8 and states[8:] == ["STOP"]*4
    assert "两侧空闲路面都不够" in adv.reason
