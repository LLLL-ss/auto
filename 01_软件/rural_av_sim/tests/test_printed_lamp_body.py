"""Weak boxes on a uniformly bright print can span all signal positions."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import light, ok_road


def printed(side=False, point=None):
    image = np.full((480, 640, 3), 70, np.uint8)
    face = image[175:195, 320:326]
    face[:] = (103, 132, 188)
    face[4:8, 1:5] = (158, 177, 205)
    face[6, 2] = (187, 199, 223)
    face[12:14, 0] = (52, 92, 173)
    face[17, 0] = (47, 99, 195)
    if point:
        face[3, 2] = point
    if side:
        face[:] = face[:, ::-1].copy()
    return image, light((320, 175, 326, 195), .22)


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("side", [False, True])
def test_unlit_print_cannot_latch_start_after_a_brake(side, path):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    planner = AdvisoryFSM(cfg)
    image, ob = printed(side)
    for i in range(12):
        sig = reader.update(image, [ob] if i == 1 else [], i*.17)
        advice = planner.update(ok_road(), [], i*.17, True, sig, 0., corridor_verified=True)
        assert sig.raw_state == "none"
        assert advice.state == "CRUISE"


@pytest.mark.parametrize("point", [(0, 20, 130), (39, 80, 248), (245, 245, 245), (15, 155, 255)])
def test_small_real_core_inside_warm_surface_is_preserved(point):
    image, ob = printed(point=point)
    cfg = profile(None)
    sig = TrafficLightRecognizer(cfg, 640, 480).update(image, [ob], 0.)
    assert sig.raw_state in ("red", "yellow")
    assert AdvisoryFSM(cfg).update(ok_road(), [], 0., True, sig, 0., corridor_verified=True).state == "WAIT"


def shadow_with_warm_padding(core=None):
    image = np.full((480, 640, 3), 12, np.uint8)
    image[183:185, 318:329] = (74, 130, 172)
    image[191:194, 322] = (138, 153, 165)
    image[195:197, 324:327] = (90, 109, 132)
    image[196, 320] = (20, 31, 35)
    if core is not None:
        image[191, 324] = core
    return image, light((320, 185, 327, 200), .32)


@pytest.mark.parametrize("path", PROFILES)
def test_dark_opening_with_amber_band_outside_the_box_does_not_veto_start(path):
    image, ob = shadow_with_warm_padding()
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    assert reader.update(image, [ob], 0.).raw_state == "none"


@pytest.mark.parametrize("core", [(12, 95, 144), (8, 49, 79), (0, 24, 38), (238,)*3, (45, 155, 254)])
def test_a_single_coloured_or_bright_sample_inside_the_dark_opening_is_retained(core):
    image, ob = shadow_with_warm_padding(core)
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    assert reader.update(image, [ob], 0.).raw_state in ("red", "yellow")
