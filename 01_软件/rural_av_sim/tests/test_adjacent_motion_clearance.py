"""A passing vehicle must neither stop us on its own nor hide a new lead."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.obstacles import assign_zones, provisional_obstacles
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.prediction import MotionPredictor
from ruralav.types import Obstacle, RoadGeometry, VisualMotion
from test_camera_stop_stability import PROFILES, profile
from test_marked_lane import CAM, VEH
from test_obstacle_occlusion import fake_detector


# Rounded image observations from pass01, frames 48–56. Both sides are
# clipped and their inner edges move in opposite directions relative to us.
LEAD = (298, 227, 612, 411)  # Additional synthetic cut-in, not part of the recording.
FLANKS = (
    ((0, 231, 164, 382), (425, 230, 640, 392)),
    ((0, 226, 181, 379), (432, 230, 639, 417)),
    ((0, 230, 198, 408), (441, 230, 640, 410)),
    ((0, 228, 205, 390), (449, 229, 640, 398)),
    ((0, 232, 212, 368), (459, 227, 639, 396)),
    ((1, 231, 220, 351), (477, 236, 640, 397)),
    ((0, 231, 224, 341), (492, 250, 640, 397)),
    ((0, 231, 230, 329), (523, 272, 640, 398)),
    ((0, 232, 232, 325), (549, 279, 640, 422)),
)


def straight_band(cfg):
    motion = VisualMotion(True, yaw_rate_deg_s=0., confidence=.95)
    _, band = MotionPredictor(cfg, CAM, vehicle=VEH).predict(motion, 2.2)
    assert band is not None
    return band


@pytest.mark.parametrize('path', PROFILES)
def test_two_passing_cars_do_not_block_cruise_or_restart_after_a_lead_clears(monkeypatch, path):
    cfg = profile(path)
    band, fsm = straight_band(cfg), AdvisoryFSM(cfg)
    pairs = [*FLANKS, (*FLANKS[-1], LEAD), *([FLANKS[-1]]*fsm.release)]
    detector = fake_detector(monkeypatch, [[[*box, .9, 1] for box in pair] for pair in pairs])
    options = cfg['obstacles']
    detector.instant = options['instant_near']
    image = np.zeros((480, 640, 3), np.uint8)
    for i, pair in enumerate(pairs):
        t = .15*i
        objects = detector.detect(image, t)
        assert sorted(o.box for o in objects) == sorted(pair)
        assign_zones(objects, band, 240., 480, options['zone_mid'], options['zone_near'], CAM, parametric=True)
        assert [o.box for o in objects if o.in_corridor] == ([LEAD] if i == len(FLANKS) else [])
        speed = 2.2 if i <= len(FLANKS) else 0.
        advice = fsm.update(RoadGeometry(status='ok'), objects, t, True, speed_mps=speed)
        holding = len(FLANKS) <= i < len(FLANKS)+fsm.release
        assert advice.state == ('STOP' if holding else 'CRUISE')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('flow', [False, True])
@pytest.mark.parametrize('label', [1, 3, 2])
def test_clipped_flank_cannot_suppress_a_new_overlapping_lead(monkeypatch, mirror, flow, label):
    def row(box, cls):
        a, b, c, d = box
        return [640-c, b, 640-a, d, .92, cls] if mirror else [a, b, c, d, .92, cls]

    side = row(FLANKS[-1][1], 1)
    # Inject a second detection. A vehicle overlaps >60% of the small
    # flank but most of its own footprint reaches towards the lane centre.
    lead = row(LEAD if label != 2 else (303, 196, 353, 411), label)
    detector = fake_detector(monkeypatch, [[side], [lead] if flow else [side, lead]])
    image = np.random.default_rng(1).integers(0, 255, (480, 640, 3), np.uint8)
    first, = detector.detect(image, 0.)
    objects = detector.detect(image, .15)
    cfg = load_config()
    assign_zones(objects, straight_band(cfg), 240., 480, .3, .55, CAM, parametric=True)
    advice = AdvisoryFSM(cfg).update(RoadGeometry(status='ok'), objects, .15, True, speed_mps=2.2)
    assert advice.state == 'STOP' and advice.blocker_index is not None
    blocker = objects[advice.blocker_index]
    assert blocker.box == tuple(lead[:4]) and blocker.track_id is None and blocker.in_corridor
    flank, = (o for o in objects if o.track_id == first.track_id)
    assert not flank.in_corridor
    assert flank.detection_source == ('optical_flow' if flow else 'detector')


def test_duplicate_fragments_and_weak_boxes_still_need_confirmation():
    shown = [Obstacle(1, 'car', .91, FLANKS[-1][1])]
    rows = np.array([[*shown[0].box, .92, 1], [558, 290, 620, 371, .85, 1],
                     [465, 135, 639, 450, .82, 1], [*LEAD, .45, 1]], dtype=np.float32)
    assert not provisional_obstacles(rows, {1: 'car'}, shown, 640, 480, {})
