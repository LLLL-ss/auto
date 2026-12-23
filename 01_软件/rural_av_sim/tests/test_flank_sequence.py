"""Exercise the real tracker and near-object gate without model inference."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.obstacles import apply_vehicle_observations, assign_zones
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry
from test_marked_lane import CAM
from test_obstacle_occlusion import fake_detector


# Rounded camera detections of the right-side car in ab01, frames 42–47.
# Its apparent height grows even as its inner edge recedes out of the lane.
PASS = ((405, 234, 639, 335), (412, 233, 640, 357), (420, 231, 640, 379),
        (427, 231, 640, 400), (444, 229, 639, 395), (453, 228, 639, 396))
CORRIDOR = np.array([[180, 457], [280, 303], [360, 303], [460, 457]], float)


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('case', ['pass', 'lead', 'person', 'cut_in'])
def test_passing_car_cannot_hide_a_new_near_observation(monkeypatch, left, case):
    def row(box, label=1):
        a, b, c, d = box
        return [640-c, b, 640-a, d, .92, label] if left else [a, b, c, d, .92, label]

    observations = [[row(box)] for box in PASS]
    if case in ('lead', 'person'):
        # A separate current detection is visible just inside the flank.
        # The tracker's filtered side box still covers most of this area.
        observations[-1].append(row((305, 228, 449, 380)) if case == 'lead'
                                else row((343, 208, 395, 380), 2))
    elif case == 'cut_in':
        observations[-1] = [row((312, 228, 639, 396))]
    detector = fake_detector(monkeypatch, observations)
    image = np.zeros((480, 640, 3), np.uint8)
    fsm = AdvisoryFSM(load_config())
    for i in range(len(PASS)):
        objects = detector.detect(image, .2*i)
        if not i:
            track_id = objects[0].track_id
        assert track_id is not None and objects[0].track_id == track_id
        assign_zones(objects, CORRIDOR, 240., 480, .2, .55, CAM, parametric=True)
        advice = fsm.update(RoadGeometry(status='ok'), objects, .2*i, True, speed_mps=2.)
        if i < len(PASS)-1 or case == 'pass':
            assert len(objects) == 1 and not objects[0].in_corridor
            assert advice.state == 'CRUISE'

    if case != 'pass':
        assert advice.state == 'STOP' and advice.blocker_index is not None
        blocker = objects[advice.blocker_index]
        assert blocker.in_corridor and blocker.cls == ('person' if case == 'person' else 'car')
        if case != 'cut_in':
            assert len(objects) == 2 and blocker.track_id is None


def test_a_missed_detection_follows_the_last_visible_car_and_expires(monkeypatch):
    detector = fake_detector(monkeypatch, [[[*box, .92, 1]] for box in PASS] + [[] for _ in range(4)])
    image = np.zeros((480, 640, 3), np.uint8)
    image[235:375, 455:635] = np.random.default_rng(41).integers(0, 255, (140, 180, 3), np.uint8)
    for i in range(len(PASS)):
        car, = detector.detect(image, i*.2)
    for t in (1.2, 1.4, 1.6):
        held, = detector.detect(image, t)
        assert held.track_id == car.track_id and held.detection_source == 'optical_flow'
        assert held.observation_age_s == pytest.approx(t-1.)
        assert held.box == pytest.approx(PASS[-1], abs=1.)
        assert not held.distance_valid and not held.lane_outside
    assert not detector.detect(image, 1.8)


@pytest.mark.parametrize('change', [dict(observation_age_s=.1), dict(detection_source='optical_flow'),
                                    dict(cls='person'), dict(cls='bicycle'), dict(detector_box=None),
                                    dict(detector_box=(460, 228, 639)), dict(detector_box=(None, 228, 639, 396)),
                                    dict(detector_box=(460, 228, 641, 396)),
                                    dict(detector_box=(float('nan'), 228, 639, 396))])
def test_uncertain_or_non_vehicle_box_cannot_clear_a_forward_contact(change):
    fields = dict(track_id=7, cls='car', score=.92, box=(290, 229, 405, 396), detector_box=PASS[-1])
    car = Obstacle(**{**fields, **change})
    apply_vehicle_observations([car], 640, 480)
    assign_zones([car], CORRIDOR, 240., 480, .2, .55, CAM, parametric=True)
    assert car.in_corridor and car.box == fields['box']
