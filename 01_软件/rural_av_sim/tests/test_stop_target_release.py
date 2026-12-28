"""A previously seen single stop head needs a current, matching release."""
from dataclasses import replace

import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, frame_state
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import TrafficLamp
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import GREEN, RED, YELLOW, camera, housing, light, ok_road


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('interval', [.15, .305, .355])
def test_a_single_identifiable_head_can_release_after_four_fresh_green_exposures(path, interval):
    cam, cfg = camera(), profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    red, box = housing(RED)
    green, _ = housing(GREEN)
    for i in range(18):
        signal = reader.update(red if i < 6 else green, [light(box)], i*interval)
        command = fsm.update(ok_road(), [], i*interval, True, signal, 0., corridor_verified=True)
        if i < 9:
            assert command.state == 'WAIT'
            assert signal.state != 'green'
        else:
            assert signal.state == 'green' and signal.observation_age_s == 0.
            assert command.state == 'CRUISE'


@pytest.mark.parametrize('interval', [.15, .32])
@pytest.mark.parametrize('invalid', ['moved', 'stale', 'turning', 'occluded', 'optical_flow', 'gap',
                                     'one_missing', 'arrow', 'red_again', 'ambiguous'])
def test_a_different_or_unreliable_green_does_not_release_a_known_stop_head(interval, invalid):
    cam, cfg = camera(), profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    red, box = housing(RED)
    green, green_box = housing(GREEN, 'arrow' if invalid == 'arrow' else 'round',
                               at=(850 if invalid == 'moved' else 600, 150))
    for i in range(6):
        signal = reader.update(red, [light(box)], i*interval)
        assert fsm.update(ok_road(), [], i*interval, True, signal, 0., corridor_verified=True).state == 'WAIT'
    for i in range(6, 11):
        frame, obs = green, [light(green_box)]
        t = i*interval
        if invalid == 'stale':
            obs[0].observation_age_s = .3
        if invalid == 'occluded':
            obs[0].wiper_overlap = .85
        if invalid == 'optical_flow':
            obs[0].detection_source = 'optical_flow'
        if invalid == 'one_missing' and i == 8:
            obs = []
        if invalid == 'red_again' and i == 8:
            frame, obs = red, [light(box)]
        if invalid == 'ambiguous':
            frame = green.copy()
            frame[149:182, 571:584] = 25
            frame[152:156, 576:580] = (15, 15, 230)
            obs.append(light((571, 149, 584, 182), .9))
        if invalid == 'gap' and i >= 8:
            t += .45
        signal = reader.update(frame, obs, t, 19. if invalid == 'turning' else 0.)
        assert signal.state != 'green'
        assert fsm.update(ok_road(), [], t, True, signal, 0., corridor_verified=True).state == 'WAIT'


@pytest.mark.parametrize('shape', ['round', 'unknown', 'arrow_up', 'arrow'])
def test_unassigned_stop_colour_cannot_be_overruled_by_a_round_green(shape):
    go = TrafficLamp((650, 150, 746, 182), .9, 'green', 'round', True)
    stop = TrafficLamp((510, 150, 606, 182), .86, 'red', shape, True)
    assert frame_state([go, stop])[0] == 'unknown'
    assert frame_state([go, stop], arrows_separate=True)[0] == 'unknown'
    assert frame_state([go, replace(stop, shape='arrow_left')])[0] == 'green'


def test_a_conflicting_red_and_green_are_not_an_uncontrolled_road():
    cam, cfg = camera(), profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    image, red = housing(RED, at=(510, 150))
    other, green = housing(GREEN, at=(650, 150))
    image[:, 640:] = other[:, 640:]
    for i in range(7):
        signal = reader.update(image, [light(red, .86), light(green, .9)], i*.15)
        assert signal.raw_state == signal.state == 'unknown'
        assert fsm.update(ok_road(), [], i*.15, True, signal, 0., corridor_verified=True).state == 'WAIT'


def test_old_green_majority_cannot_refresh_itself_on_current_amber():
    cam, cfg = camera(), profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    green, box = housing(GREEN)
    yellow, _ = housing(YELLOW)
    for i in range(9):
        signal = reader.update(green, [light(box)], i*.06)
    assert signal.state == 'green'
    for i in range(9, 15):
        signal = reader.update(yellow, [light(box)], i*.06)
        assert signal.state != 'green' or signal.observation_age_s > 0.
        assert fsm.update(ok_road(), [], i*.06, True, signal, 0., corridor_verified=True).state == 'WAIT'


@pytest.mark.parametrize('bad', ['old', 'occluded', 'optical_flow'])
def test_old_boxes_cannot_confirm_green_even_if_the_red_was_only_a_candidate(bad):
    cam, cfg = camera(), profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    red, box = housing(RED)
    green, _ = housing(GREEN)
    first = reader.update(red, [light(box)], 0.)
    assert fsm.update(ok_road(), [], 0., True, first, 0.).state == 'WAIT'
    stale = light(box)
    if bad == 'old':
        stale.observation_age_s = .15
    elif bad == 'occluded':
        stale.wiper_contact_occluded = True
    else:
        stale.detection_source = 'optical_flow'
    for i in range(1, 9):
        current = reader.update(green, [stale], i*.15)
        assert fsm.update(ok_road(), [], i*.15, True, current, 0.).state == 'WAIT'


def _two_housings(left, right):
    image, a = housing(left, at=(525, 150))
    other, b = housing(right, at=(655, 150))
    image[:, 640:] = other[:, 640:]
    return image, [light(a), light(b)]


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("speed", [0., 2.5])
def test_conflicting_stop_colours_cannot_be_reported_as_an_uncontrolled_road(path, speed):
    cam, cfg = camera(), profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    image, boxes = _two_housings(RED, YELLOW)
    for i in range(5):
        signal = reader.update(image, boxes, i*.15)
        assert signal.raw_state == signal.state == "unknown"
        assert fsm.update(ok_road(), [], i*.15, True, signal, speed, corridor_verified=True).state == "WAIT"


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("interval", [.075, .31])
@pytest.mark.parametrize("stop", [RED, YELLOW])
def test_a_neighbouring_green_cannot_release_a_conflict_when_the_stop_head_disappears(path, interval, stop):
    cam, cfg = camera(), profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    conflict, boxes = _two_housings(stop, GREEN)
    clear, _ = _two_housings(GREEN, GREEN)
    for i in range(21):
        image = conflict if i <= 5 else clear
        current = boxes if i == 5 or i >= 17 else boxes[1:]
        signal = reader.update(image, current, i*interval)
        command = fsm.update(ok_road(), [], i*interval, True, signal, 0., corridor_verified=True)
        if 5 <= i < 20:
            assert signal.state != "green" or signal.observation_age_s > 0.
            assert command.state == "WAIT"
        if i == 20:
            assert signal.state == "green" and signal.observation_age_s == 0.
            assert command.state == "CRUISE"


@pytest.mark.parametrize("interval", [.075, .32])
@pytest.mark.parametrize("case", ["extra", "alternating", "missing", "other", "drifting", "stale"])
def test_release_checks_each_original_stop_head_on_every_exposure(interval, case):
    cam, cfg = camera(), profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, cam.width, cam.height), AdvisoryFSM(cfg)
    red, boxes = _two_housings(RED, RED)
    green, _ = _two_housings(GREEN, GREEN)
    for i in range(5):
        signal = reader.update(red, boxes if case == "missing" else boxes[:1], i*interval)
        assert fsm.update(ok_road(), [], i*interval, True, signal, 0., corridor_verified=True).state == "WAIT"
    for i in range(4):
        current = boxes
        if case == "alternating" and i % 2:
            current = boxes[:1]
        if case == "missing" and i == 1:
            current = boxes[:1]
        if case == "other":
            current = boxes[1:]
        if case == "drifting":
            # The fourth box matches the stop position but the first two did not.
            green, box = housing(GREEN, at=(525 + (3-i)*6, 150))
            current = [light(box)]
        if case == "stale" and i == 1:
            current = [replace(boxes[0], observation_age_s=.2), boxes[1]]
        t = (i+5)*interval
        signal = reader.update(green, current, t)
        command = fsm.update(ok_road(), [], t, True, signal, 0., corridor_verified=True)
        release = i == 3 and case in ("extra", "alternating")
        assert (signal.state == "green") == release
        assert command.state == ("CRUISE" if release else "WAIT")


def test_disjoint_green_heads_cannot_pool_their_colour_votes():
    cam = camera()
    reader = TrafficLightRecognizer(profile(None), cam.width, cam.height)
    green, boxes = _two_housings(GREEN, GREEN)
    for i in range(6):
        signal = reader.update(green, [boxes[i % 2]], i*.15)
        assert signal.raw_state == "green" and signal.state != "green"
