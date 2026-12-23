"""A passing car cannot hide a new contact or revive an expired obstacle."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.obstacles import assign_zones, provisional_obstacles
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry
from test_adjacent_motion_clearance import FLANKS, straight_band
from test_camera_stop_stability import PROFILES, profile
from test_hazard_detector import _detector as hazard_detector
from test_marked_lane import CAM
from test_obstacle_occlusion import fake_detector


def mirrored(box, left):
    a, b, c, d = box
    return (640-c, b, 640-a, d) if left else box


@pytest.mark.parametrize('path', [*PROFILES, 'configs/default.yaml', 'configs/cloud_ascend.yaml',
                                  'configs/vehicle_ascend.yaml', 'configs/carla_cuda.yaml'])
@pytest.mark.parametrize('left', [False, True])
def test_wide_cut_in_detected_immediately_and_only_released_after_clear_frames(monkeypatch, path, left):
    cfg = profile(path) if path in PROFILES else load_config(path)
    fsm, band = AdvisoryFSM(cfg), straight_band(cfg)
    side = [*mirrored(FLANKS[4][1], left), .94, 1]
    # The new box spans the camera centre. Its own centre is still eight
    # pixels inside the observed side car, which covers less than 60% of it.
    cut = [*mirrored((298, 227, 636, 411), left), .92, 1]
    detector = fake_detector(monkeypatch, [[side], [side, cut]] + [[side]]*fsm.release)
    detector.instant = cfg['obstacles']['instant_near']
    image = np.zeros((480, 640, 3), np.uint8)
    for i in range(fsm.release+2):
        t = .15*i
        objects = detector.detect(image, t)
        assign_zones(objects, band, CAM.cy, CAM.height, .3, .55, CAM, parametric=True)
        advice = fsm.update(RoadGeometry(status='ok'), objects, t, True, speed_mps=2.2 if i < 2 else 0.)
        if i == 1:
            assert advice.state == 'STOP' and advice.blocker_index is not None
            blocker = objects[advice.blocker_index]
            assert blocker.box == tuple(cut[:4]) and blocker.track_id is None
        else:
            assert len(objects) == 1 and not objects[0].in_corridor
            assert advice.state == ('CRUISE' if i in (0, fsm.release+1) else 'STOP')


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('shown,candidate,score,keep', [
    (FLANKS[4][1], (298, 227, 636, 411), .92, True),
    (FLANKS[4][1], (298, 227, 636, 411), .45, False),
    (FLANKS[4][1], (480, 233, 627, 381), .92, False),  # fragment
    ((330, 228, 620, 397), (295, 225, 617, 398), .92, False),  # inner-edge jitter
    ((321, 228, 475, 396), (300, 222, 638, 394), .92, False),  # wider on the outside
    ((285, 228, 622, 397), (275, 224, 628, 402), .92, False),  # same central vehicle
])
def test_flow_cannot_hide_a_new_lead_and_fragments_stay_single(left, shown, candidate, score, keep):
    side = Obstacle(5, 'truck', .94, mirrored(shown, left), detection_source='optical_flow',
                    observation_age_s=.15)
    rows = np.array([[*mirrored(candidate, left), score, 0]], np.float32)
    added = provisional_obstacles(rows, {0: 'bus'}, [side], 640, 480, {})
    assert bool(added) == keep
    if added:
        assert added[0].box == mirrored(candidate, left) and added[0].detection_source == 'detector'


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('times,score,blocks', [
    ((0., .4, .8, 1.2, 1.6, 1.65), .12, False),  # fast last frame after expiry
    ((0., .4, .8, 1.2, 1.6, 1.65), .94, True),   # strong cut-in still blocks
    ((0., .08, .16, .24, .32, .4, .48, .88), .12, True),  # slow last frame, still recent
    ((0., .4, .8, 1.2, 1.50), .12, True),
])
def test_lost_flank_uses_elapsed_camera_time_for_weak_reacquisition(monkeypatch, left, times, score, blocks):
    side = [*mirrored(FLANKS[4][1], left), .94, 1]
    shifted = [*mirrored((345, 228, 639, 410), left), score, 1]
    detector = fake_detector(monkeypatch, [[side]] + [[] for _ in times[1:-1]] + [[shifted]])
    cfg = profile(None)
    band, fsm = straight_band(cfg), AdvisoryFSM(cfg)
    image = np.zeros((480, 640, 3), np.uint8)
    for t in times:
        objects = detector.detect(image, t)
        assign_zones(objects, band, CAM.cy, CAM.height, .3, .55, CAM, parametric=True)
        advice = fsm.update(RoadGeometry(status='ok'), objects, t, True, speed_mps=2.2)
        if t == times[0]:
            original_id = objects[0].track_id
        if t == times[-1] and blocks:
            assert advice.state == 'STOP' and advice.blocker_index == 0
            assert objects[0].score == pytest.approx(score)
            if score < detector.strong:
                assert objects[0].track_id == original_id
        else:
            assert advice.state == 'CRUISE' and advice.blocker_index is None
            if t != times[0]:
                assert not objects


@pytest.mark.parametrize('source,age,visible', [
    ('detector', 0., False), ('optical_flow', .15, True), ('detector', .15, True),
])
def test_only_a_current_vehicle_detection_can_hide_a_rock_inside_it(source, age, visible):
    detector = hazard_detector()
    detector.model.rows = [[310, 340, 370, 390, .91, 0]]
    car = Obstacle(1, 'car', .94, (285, 227, 639, 411), detection_source=source, observation_age_s=age)
    rocks = detector.detect(np.zeros((480, 640, 3), np.uint8), .15, [car])
    assert bool(rocks) == visible


@pytest.mark.parametrize('gap,score', [(.4, .12), (.45, .12), (.45, .91)])
def test_road_contact_cannot_inherit_expired_confirmation_after_a_car_passes(gap, score):
    detector = hazard_detector()
    image = np.zeros((480, 640, 3), np.uint8)
    detector.model.rows = [[310, 340, 370, 390, .91, 0]]
    first, = detector.detect(image, 0.)
    car = Obstacle(1, 'car', .94, (285, 227, 639, 411))
    for t in (.15, .3):
        assert not detector.detect(image, t, [car])
    detector.model.rows = [[310, 340, 370, 390, score, 0]]
    returned = detector.detect(image, gap)
    if gap <= detector.max_gap:
        assert len(returned) == 1 and returned[0].track_id == first.track_id
    elif score >= detector.instant:
        assert len(returned) == 1 and returned[0].track_id != first.track_id
    else:
        assert not returned
