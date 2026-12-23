"""CARLA live route overlays must preserve foreground pixels without a second HD copy."""
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav import pipeline  # noqa: F401  Load model libraries before Qt on Windows.
from ruralav.carla_camera import _CarlaFrame
from ruralav.carla_path import decode_path
from ruralav.carla_traffic import Projection, Traffic
from ruralav.gui.carla_preview import CarlaPreview
from test_carla_path import packet


def camera():
    class CountCopies(_CarlaFrame):
        full_copies = 0

        def copy(self, *args, **kwargs):
            if self.shape == (480, 640, 3):
                CountCopies.full_copies += 1
            return super().copy(*args, **kwargs)

    frame = np.random.default_rng(401).integers(0, 256, (480, 640, 3), dtype=np.uint8).view(CountCopies)
    frame.carla_path = decode_path(packet([(x, 0., -1.4) for x in range(2, 35)]), 640, 480)
    frame.carla_traffic = Traffic(77, 2., (
        Projection((292, 221, 327, 318), 4., -.1, False, False),
        Projection((301, 289, 399, 352), 3., .1, True, False),
        Projection((0, 396, 281, 479), 1., 1., True, False),
        Projection((365, 402, 639, 479), 1., -1., True, False),
    ))
    frame.flags.writeable = False
    return frame


def render(frame, layers, aspect, navigation=True):
    preview = SimpleNamespace(navigation=navigation, timer=SimpleNamespace(isActive=lambda: True))
    return CarlaPreview.draw(preview, frame, layers, aspect, False)


@pytest.mark.parametrize('centerline,corridor', [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize('aspect,crop', [(16/9, np.s_[60:420, :]), (1., np.s_[:, 80:560]),
                                         (4/3, np.s_[:, :])])
def test_overlapping_vehicle_and_pedestrian_occlude_the_route_before_cropping(centerline, corridor, aspect, crop):
    frame = camera()
    layers = dict(centerline=centerline, corridor=corridor)
    clear = camera()
    clear.carla_traffic = None
    expected = render(clear, layers, 4/3)
    # Occupied pixels include both ends of the projected boxes, even at the image edge.
    for region in (np.s_[221:319, 292:328], np.s_[289:353, 301:400],
                   np.s_[396:480, :282], np.s_[402:480, 365:]):
        expected[region] = frame[region]
    actual = render(frame, layers, aspect)
    np.testing.assert_array_equal(actual, expected[crop])
    np.testing.assert_array_equal(frame, clear)
    assert np.any(actual != frame[crop]) and actual.flags.c_contiguous
    assert frame.full_copies <= 1


@pytest.mark.parametrize('navigation,enabled', [(False, True), (True, False)])
def test_disabled_route_uses_unchanged_camera_pixels_without_a_full_copy(navigation, enabled):
    frame = camera()
    pixels = render(frame, dict(centerline=enabled, corridor=enabled), 16/9, navigation)
    np.testing.assert_array_equal(pixels, frame[60:420])
    assert frame.full_copies == 0
