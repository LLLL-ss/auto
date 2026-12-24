"""Only the tracked pair may confirm a tiny lower aperture after red."""
import cv2
import numpy as np
import pytest

from ruralav.config import PROJECT_ROOT, LIVE_VEHICLE_CONFIG, load_config
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle


def recognizer(enabled=True, real=False):
    return TrafficLightRecognizer({
        "obstacles": {"traffic_lights": {"compact_pair_recheck": enabled}},
        "live": {"active": True},
        "vehicle": {"enabled": real, "transport": {"dry_run": not real}},
    }, 640, 480)


def compact():
    image = np.full((480, 640, 3), 110, np.uint8)
    for x in (290, 313):
        image[190:198, x] = (60, 126, 140)
        image[191:195, x] = (18, 25, 25)
        image[195:197, x] = (164, 250, 210)
    return image


def holding(enabled=True, real=False):
    lights = recognizer(enabled, real)
    lights.state = "red"
    lights.sim_red_pending = True
    lights.sim_red_heads = (0., ((290.5, 192.), (313.5, 192.)))
    lights.seen_t = lights.last_t = 0.
    return lights


def sequence(lights, img, n=6):
    return [lights.update(img, [], .2*i).state for i in range(1, n+1)]


def test_requires_four_current_observations_on_all_links():
    assert sequence(holding(), compact()) == ["red"]*3 + ["green"]*3
    assert "green" not in sequence(holding(False), compact())
    assert sequence(holding(real=True), compact()) == ["red"]*3 + ["green"]*3
    assert "green" not in sequence(recognizer(), compact())


def test_tracked_pair_survives_measured_sampling_jitter_but_needs_all_four_images():
    # Relative to the last red exposure. The middle gap was 364 ms on the NPU.
    times = (.40556, .74503, 1.10936, 1.46542)
    for cfg in camera_profiles():
        reader = TrafficLightRecognizer(cfg, 640, 480)
        reader.state, reader.sim_red_pending = "red", True
        reader.sim_red_heads = (0., ((290.5, 192.), (313.5, 192.)))
        reader.seen_t = reader.last_t = 0.
        assert [reader.update(compact(), [], t).state for t in times] == ["red"]*3 + ["green"]


@pytest.mark.parametrize("gap", [.401, .49, .51])
def test_late_fourth_pair_does_not_release_red(gap):
    reader = holding()
    for t in (.15, .45, .80, .80+gap):
        assert reader.update(compact(), [], t).state != "green"
    assert reader.sim_red_pending


def test_ordinary_colour_votes_must_not_bypass_a_shorter_pair_window():
    reader = holding()
    reader.pair_window = .45
    assert sequence(reader, compact(), 4) == ["red"]*4
    assert reader.sim_red_pending
    assert reader.update(compact(), [], .90).state == "red"
    assert reader.update(compact(), [], 1.).state == "green"


def test_green_pair_after_interruption_needs_four_new_exposures_even_at_high_fps():
    reader = holding()
    for i in range(1, 6):
        signal = reader.update(compact(), [], i*.08)
    assert signal.state == 'green' and signal.observation_age_s == 0.
    blank = reader.update(np.zeros_like(compact()), [], .48)
    assert blank.green_pair_frames == 0
    for i in range(1, 5):
        signal = reader.update(compact(), [], .48+i*.08)
        assert signal.green_pair_frames == i
        assert (signal.observation_age_s == 0.) == (i == 4)


@pytest.mark.parametrize('fault', ['none', 'red', 'amber', 'dim', 'moved', 'white',
                                   'lost', 'cap', 'foot', 'other', 'no_reference'])
def test_dark_upper_apertures_separated_by_paint_need_a_tracked_lower_pair(fault):
    reader = holding()
    image = compact()
    image[192, [290, 313]] = (12, 115, 152)
    if fault == 'red':
        image[191, 290] = (12, 25, 250)
    if fault == 'amber':
        image[194, 313] = (14, 170, 249)
    if fault == 'dim':
        image[194, 313] = (10, 96, 132)
    if fault == 'moved':
        image = np.roll(image, 2, axis=1)
    if fault == 'white':
        image[195:197, 313] = 250
    if fault == 'lost':
        image[195:197, 290] = 30
    if fault == 'cap':
        image[190, 290] = 50
    if fault == 'foot':
        image[197, 313] = 50
    if fault == 'no_reference':
        reader = recognizer()
    boxes = []
    if fault == 'other':
        boxes = [Obstacle(None, 'traffic light', .9, (299., 189., 305., 199.))]
        image[192:195, 300:304] = (14, 170, 249)
    for i in range(1, 7):
        signal = reader.update(image, boxes, .18*i)
        assert (signal.state == 'green') == (fault == 'none' and i >= 4)


def test_returning_green_pair_counts_only_current_matching_heads_after_a_gap():
    reader = holding()
    assert sequence(reader, compact(), 4)[-1] == "green"
    gap = reader.update(np.zeros_like(compact()), [], 1.)
    assert gap.green_pair_frames == 0
    for count, t in enumerate((1.2, 1.4), 1):
        signal = reader.update(compact(), [], t)
        assert signal.green_pair_frames == count
        assert signal.observation_age_s > 0.


@pytest.mark.parametrize("row,bgr", [(195, (0, 0, 0)), (191, (0, 10, 253)),
                                    (193, (25, 195, 255)), (190, (110, 110, 110)),
                                    (197, (110, 110, 110))])
def test_missing_core_red_amber_or_missing_housing_cannot_clear_red(row, bgr):
    image = compact()
    image[row, 290] = bgr
    assert "green" not in sequence(holding(), image)


def test_missed_observation_and_turn_break_confirmation():
    for turn in (False, True):
        lights = holding()
        sequence(lights, compact(), 3)
        lights.update(compact() if turn else np.zeros_like(compact()), [], .8,
                      yaw_rate_deg_s=20. if turn else 0.)
        for t in (1., 1.2, 1.4):
            assert lights.update(compact(), [], t).state != "green"
        assert lights.sim_red_pending


def test_two_horizontal_top_cores_need_separate_dark_lenses_rims_and_detector():
    box = Obstacle(None, "traffic light", .41, (295.8, 213., 299.6, 219.6))
    img = np.full((480, 640, 3), 110, np.uint8)
    for x in (297, 321):
        img[212, x] = (81, 127, 145)
        img[213, x-1:x+1] = (68, 165, 255)
        img[214:219, x] = 20
        img[214, x-1] = (13, 122, 143)
        img[219, x] = (37, 113, 132)
    for change in (None, "no_anchor", "single", "cap", "foot", "amber", "lower"):
        current = img.copy()
        if change == "single":
            current[213, 320:322] = 20
        if change in ("cap", "foot"):
            current[212 if change == "cap" else 219, 321] = 110
        if change in ("amber", "lower"):
            current[216 if change == "amber" else 218, 321] = (90, 246, 255)
        light = recognizer()
        boxes = [] if change == "no_anchor" else [box]
        for i in range(6):
            light.update(current, boxes, .2*i)
        assert light.sim_red_pending == (change is None), change


def test_recorded_green_with_distant_side_housing():
    rgb = PROJECT_ROOT / "outputs/carla_check/rgb/live-c21b_light9"
    if not (rgb/"0000004453.jpg").is_file():
        pytest.skip("Local CARLA capture not installed")
    frames = [cv2.imdecode(np.fromfile(rgb/f"{n:010d}.jpg", np.uint8), cv2.IMREAD_COLOR)
              for n in (4453, 4466, 4475, 4492, 4502, 4512)]
    for cfg in camera_profiles():
        lights = TrafficLightRecognizer(cfg, 640, 480)
        lights.state, lights.sim_red_pending = "red", True
        lights.seen_t = lights.last_t = 0.
        lights.sim_red_heads = (0., ((297.5, 215.), (320.5, 215.)))
        side = Obstacle(None, "traffic light", .31, (198.08, 209.62, 201.92, 218.08))
        states = [lights.update(img, [side], .2*i).state for i, img in enumerate(frames, 1)]
        assert states == ["red"]*3 + ["green"]*3


def camera_profiles():
    from pathlib import Path
    from ruralav.live import live_config
    carla = Path(__file__).resolve().parents[3]/"CARLA"
    yield load_config()  # File playback must not simulate a live transport.
    for profile in (None, LIVE_VEHICLE_CONFIG, carla/"client_lane.yaml",
                    carla/"client_vision.yaml", carla/"client_carla.yaml"):
        yield live_config(load_config(profile), {"speed_kmh": 0.})
    for profile in ("cloud_ascend", "vehicle_ascend", "carla_cuda"):
        yield load_config(f"configs/{profile}.yaml")


def test_identical_pair_decisions_for_recordings_cameras_vehicle_and_simulation(monkeypatch):
    for value in ("0", "1"):
        monkeypatch.setenv("RURALAV_CARLA_COMPACT_PAIRS", value)
        for cfg in camera_profiles():
            lights = TrafficLightRecognizer(cfg, 640, 480)
            assert lights.compact_pair_recheck
            lights.state = "red"
            lights.sim_red_pending = True
            lights.sim_red_heads = (0., ((290.5, 192.), (313.5, 192.)))
            lights.seen_t = lights.last_t = 0.
            assert sequence(lights, compact()) == ["red"]*3 + ["green"]*3
            cfg["obstacles"]["traffic_lights"]["compact_pair_recheck"] = False
            assert not TrafficLightRecognizer(cfg, 640, 480).compact_pair_recheck


def test_extended_pavement_check_needs_complete_road_in_every_mode():
    from test_clipped_queue import lane_image, MarkedLane, CAM, VEH
    image = lane_image(1, .03, 460)
    road = np.ones((480, 640), np.float32)
    car = Obstacle(1, "car", .9, (433, 229, 639, 431), distance_m=1.2)
    for cfg in camera_profiles():
        model = MarkedLane(cfg, CAM, VEH)
        for i in range(3):
            model.update(image, road, i*.15, 2., False)
        samples = model.detector.candidates(image)
        assert model._near_contact(car, image, road, samples) is not None
        missing = road.copy()
        missing[406, 445] = 0.
        assert model._near_contact(car, image, missing, samples) is None


def distant_pair():
    image = np.full((480, 640, 3), 110, np.uint8)
    for x in (301, 320):
        image[218:223, x-1] = (22, 117, 155)
        image[218:223, x] = (10, 25, 30)
        image[218, x] = (78, 169, 253)
        image[219, x] = (10, 119, 160)
    return image, [Obstacle(None, "traffic light", .28, (299.6, 215.4, 303.8, 223.8))]


def test_distant_red_needs_two_cores_and_a_detector_anchor():
    image, boxes = distant_pair()
    r = recognizer()
    for i in range(6):
        result = r.update(image, boxes, .2*i)
    assert r.sim_red_pending and result.state == "red"
    assert [r.update(image, [], 1.2+.2*i).state for i in range(5)] == ["red"]*5
    assert "red" not in sequence(recognizer(), image)
    image[218, 320] = 0
    r = recognizer()
    assert not any(r.update(image, boxes, .2*i).state == "red" for i in range(6))


def test_distant_red_pair_with_bare_jpeg_cores_can_start_from_one_anchor():
    image = np.full((480, 640, 3), 90, np.uint8)
    for x in (303, 320):
        image[218:224, x-1:x+2] = (20, 20, 20)
        image[220, x] = (70, 167, 255)
    anchor = Obstacle(None, "traffic light", .21, (301., 216., 305., 224.))
    reader = recognizer()
    states = [reader.update(image, [anchor] if i == 0 else [], i*.2).state for i in range(6)]
    assert states[-1] == "red"
    assert reader.sim_red_pending
    assert len(reader.sim_red_heads[1]) == 2


def test_partial_side_rim_needs_two_separated_edges_and_a_divider():
    image, boxes = distant_pair()
    image[218:223, 319] = 15
    image[[219, 221], 321] = (55, 110, 140)
    for missing in (219, 221, None):
        r = recognizer()
        img = image.copy()
        if missing:
            img[missing, 321] = 15
        for i in range(6):
            result = r.update(img, boxes if i == 0 else [], .2*i)
        assert (result.state == "red") == (missing is None)


def test_distant_recorded_pair_with_partial_rim():
    rgb = PROJECT_ROOT / "outputs/carla_check/rgb/live-c21b_light_pairA"
    if not (rgb/"0000005584.jpg").is_file():
        pytest.skip("Local CARLA capture not installed")
    r = recognizer()
    _, boxes = distant_pair()
    for i, frame in enumerate((5584, 5634, 5764, 5938)):
        img = cv2.imdecode(np.fromfile(rgb/f"{frame:010d}.jpg", np.uint8), cv2.IMREAD_COLOR)
        result = r.update(img, boxes if i == 0 else [], .2*i)
    assert result.state == "red" and r.sim_red_pending


def test_an_illuminated_amber_next_to_the_pair_blocks_green_but_a_lower_group_does_not():
    from ruralav.perception.traffic_light import _simulator_heads, TrafficLamp
    image, _ = distant_pair()
    old = ((301.5, 218.5), (320.5, 218.5))
    for x in (301, 320):
        image[218, x] = 10
        image[222, x] = (160, 252, 185)
    for y in (217, 224):
        sample = image.copy()
        sample[y+2:y+5, 293:295] = (30, 178, 255)
        amber = TrafficLamp((292, y, 296, y+8), .4, "yellow", "unknown", True)
        pair = _simulator_heads(sample, [amber], old, allow_new_green=False, compact_pair_recheck=True)
        assert bool(pair) == (y == 224)


def test_distant_tracked_green_needs_dark_upper_lenses_in_both_housings():
    image, boxes = distant_pair()
    for conflict in ("red", "amber", "one", "none"):
        r = recognizer()
        for i in range(5):
            r.update(image, boxes, .2*i)
        current = image.copy()
        for x in (301, 320):
            current[218, x] = 10
            current[222, x] = (160, 252, 185)
        if conflict == "red":
            current[218, 320] = (50, 110, 251)
        elif conflict == "amber":
            current[220, 320] = (50, 191, 255)
        elif conflict == "one":
            current[222, 320] = 10
        states = [r.update(current, [], 1.+i*.2).state for i in range(6)]
        if conflict == "none":
            assert states == ["red"]*3 + ["green"]*3
        else:
            assert "green" not in states and r.sim_red_pending


def test_green_transition_accepts_a_lower_lens_already_visible_in_red_exposure():
    from ruralav.perception.traffic_light import _green_transition_pair
    image = np.full((40, 80, 3), 26, np.uint8)
    for x in (20, 47):
        image[12, x:x+2] = (0, 118, 150)
        image[13, x] = (100, 191, 218)
        image[15, x] = (100, 191, 218)
        image[16:18, x] = (164, 252, 212)
        image[18, x] = (109, 171, 219)
    r, g, b = (image[:, :, i].astype(np.int16) for i in (2, 1, 0))
    assert _green_transition_pair(image, ((20., 17.), (47., 17.)),
                                 ((20., 12.), (47., 12.)), r, g, b, 0, 0)
    image[16, 47] = (20, 20, 255)
    r, g, b = (image[:, :, i].astype(np.int16) for i in (2, 1, 0))
    assert not _green_transition_pair(image, ((20., 17.), (47., 17.)),
                                      ((20., 12.), (47., 12.)), r, g, b, 0, 0)

