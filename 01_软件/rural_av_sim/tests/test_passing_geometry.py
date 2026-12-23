"""A cut-in can occupy the driving band without spanning the camera centre."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.obstacles import assign_zones, provisional_obstacles
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry
from test_adjacent_motion_clearance import straight_band
from test_marked_lane import CAM
from test_obstacle_occlusion import fake_detector


# Rounded side observations from passing02, frames 46–49. The second vehicle
# at the same edge is injected only on frame 47 to test first-frame visibility.
PASS = ((450, 229, 639, 394), (477, 236, 640, 396),
        (512, 268, 640, 396), (555, 281, 639, 423))
CUT = (345, 228, 634, 410)


def mirror(box, left):
    a, b, c, d = box
    return (640-c, b, 640-a, d) if left else box


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('label', [0, 1, 3])  # bus, car, truck
def test_overlapping_cut_in_blocks_immediately_then_clears(monkeypatch, left, label):
    cfg = load_config()
    band, fsm = straight_band(cfg), AdvisoryFSM(cfg)
    side = [mirror(box, left) for box in PASS]
    cut = mirror(CUT, left)
    assert not cut[0] <= CAM.cx <= cut[2]
    assert side[1][0] < .5*(cut[0]+cut[2]) < side[1][2]
    observations = [[[*box, .94, 1]] for box in side]
    observations[1].append([*cut, .92, label])
    detector = fake_detector(monkeypatch, observations + [[] for _ in range(fsm.release)])
    image = np.zeros((480, 640, 3), np.uint8)
    for i in range(len(side)+fsm.release):
        t = .2*i
        objects = detector.detect(image, t)
        assign_zones(objects, band, CAM.cy, CAM.height, .3, .55, CAM, parametric=True)
        advice = fsm.update(RoadGeometry(status='ok'), objects, t, True, speed_mps=2.2 if i <= 1 else 0.)
        if i == 1:
            assert advice.blocker_index is not None
            lead = objects[advice.blocker_index]
            assert lead.box == cut and lead.in_corridor and lead.track_id is None
        else:
            assert not any(ob.in_corridor for ob in objects)
        assert advice.state == ('STOP' if 1 <= i <= fsm.release else 'CRUISE')


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('candidate,score,keep', [
    (CUT, .92, True),
    (CUT, .45, False),
    ((457, 230, 633, 396), .94, False),  # small inward jitter
    ((489, 242, 631, 387), .93, False),  # nested fragment
])
def test_flow_overlap_keeps_only_strong_new_contact(left, candidate, score, keep):
    old = Obstacle(1, 'car', .94, mirror(PASS[1], left), detection_source='optical_flow',
                   observation_age_s=.15)
    rows = np.array([[*mirror(candidate, left), score, 3]], np.float32)
    result = provisional_obstacles(rows, {3: 'truck'}, [old], CAM.width, CAM.height, {})
    assert [ob.box for ob in result] == ([mirror(candidate, left)] if keep else [])
