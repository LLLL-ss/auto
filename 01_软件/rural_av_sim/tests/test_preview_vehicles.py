"""Camera-only preview checks, including a pass between two detector frames."""
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest

from test_live_mode_gui import app, fakes, window
from ruralav.config import load_config
from ruralav.gui.carla_preview import CarlaPreview
from ruralav.viz.preview_boxes import MAX_AGE, PreviewVehicles
from ruralav.viz.render import DEFAULT_LAYERS


def camera(x):
    rgb = np.zeros((96, 160, 3), dtype=np.uint8)
    if x is not None:
        rgb[37:57, x:x+40] = np.random.default_rng(15).integers(10, 240, (20, 40, 3))
    rgb.flags.writeable = False
    return rgb


def sample(t):
    return t, camera(85), (('car', .93, (85, 37, 125, 57)),)


def test_passing_vehicle_uses_intermediate_pixels_and_expires_from_detection():
    tracker = PreviewVehicles()
    for i in range(1, 4):
        tracker.update((0., camera(None), ()), 1. + .07*i, camera(85-15*i))
    assert tracker.update(sample(1.), 1.28, camera(25)) == [(25, 37, 65, 57)]
    assert tracker.update((1.3, camera(20), ()), 1.36, camera(14)) == [(14, 37, 54, 57)]
    assert tracker.deadline == pytest.approx(1. + MAX_AGE)
    assert not tracker.update((1.5, camera(14), ()), 1.61, camera(14))


def test_empty_frame_unmatched_texture_and_shape_changes_clear_the_overlay():
    tracker = PreviewVehicles()
    assert tracker.update(sample(1.), 1.05, camera(83))
    assert not tracker.update(sample(1.), 1.1, camera(None))
    assert not tracker.update(sample(1.), 1.2, camera(83))
    assert not tracker.update(sample(1.3), 1.4, camera(83)[:70])
    assert not tracker.update(sample(4.), 3.9, camera(85))
    assert not tracker.update((4., camera(None), sample(4.)[2]), 4.1, camera(None))
    assert not tracker.update((5., camera(85), (('truck', .9, (np.nan, 2, 40, 57)),)), 5.1, camera(85))


@pytest.mark.parametrize('right', [True, False])
def test_car_clipped_during_passing_needs_new_visible_pixels(right):
    tracker = PreviewVehicles()
    old = camera(None).copy()
    old[26:60, 8:88] = np.random.default_rng(26).integers(0, 255, (34, 80, 3))
    new = np.zeros_like(old)
    new[:, :135] = old[:, 25:]
    box, expected = (8, 26, 88, 60), (0, 26, 63, 60)
    if right:
        old, new = old[:, ::-1].copy(), new[:, ::-1].copy()
        box, expected = (72, 26, 152, 60), (97, 26, 159, 60)
    obs = 1., old, (('car', .91, box),)
    assert tracker.update(obs, 1.08, new) == [expected]
    assert not tracker.update(obs, 1.16, camera(None))


@pytest.mark.parametrize('navigation', [True, False])
def test_preview_draws_only_on_detached_pixels_and_respects_layer_and_expiry(window, navigation):
    preview = CarlaPreview(window, navigation)
    now = time.perf_counter()
    frame = camera(66)
    pipe = SimpleNamespace(preview_output=sample(now-.11))
    window.worker = SimpleNamespace(pipe=pipe, playing=True, src=None)
    preview.current = 9, now, frame
    try:
        preview.play()
        pixels = preview.draw(frame, DEFAULT_LAYERS, 160/96, False)
        assert pixels[37, 66, 2] > 200
        assert preview._vehicles.boxes == [(66, 37, 106, 57)]
        assert not np.shares_memory(frame, pixels)
        np.testing.assert_array_equal(frame, camera(66))
        off = dict(DEFAULT_LAYERS, obstacles=False)
        np.testing.assert_array_equal(preview.draw(frame, off, 160/96, False), frame)
        preview.current = 10, now + 1., frame
        np.testing.assert_array_equal(preview.draw(frame, DEFAULT_LAYERS, 160/96, False), frame)
    finally:
        preview.close()
        window.worker = None


def test_navigation_inherits_live_vehicle_detector_and_both_simulators_park_locally():
    root = Path(__file__).resolve().parents[3]
    live = load_config(root / '01_软件/rural_av_sim/configs/live_vehicle.yaml')
    route = load_config(root / '09_模拟软件/CARLA/client_carla.yaml')
    for key in ('weights', 'imgsz', 'conf', 'classes', 'tracker', 'occlusion'):
        assert route['obstacles'][key] == live['obstacles'][key]
    for cfg in (route, load_config(root / '09_模拟软件/CARLA/client_lane.yaml')):
        transport = cfg['vehicle']['transport']
        assert (transport['control_api_host'] or transport['host']) == '127.0.0.1'
        assert transport['control_api_port'] == 28090
