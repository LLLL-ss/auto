"""A rolling speed in the image is not permission to start after braking."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.vehicle import protocol
from test_recovery_link_road_loss import camera_link
from test_roaming_modes import PROFILES, replay, road_image  # noqa: F401


@pytest.mark.parametrize('path', PROFILES[1:])
@pytest.mark.parametrize('speed', [4., 9.])
def test_braked_camera_rechecks_visible_near_ground_despite_nonzero_image_speed(replay, tmp_path, path, speed):
    mask = np.ones((240, 320), np.float32)
    mask[:121] = 0.
    clear = road_image()
    gap = clear.copy()
    gap[408:420, 130:510] = 15

    def sequence():
        mask[204:210, 65:255] = 0.
        yield from [(gap, (), 'none')] * 8
        mask[204:210, 65:255] = 1.
        yield from [(clear, (), 'none')] * 8

    frames = replay(path, mask, sequence(), speed_kmh=speed)
    link = camera_link(path, tmp_path, 'braked', speed=0.)
    link.update(replace(frames[7], lane_capture_time=9.85))
    assert link.target.mode == 'hold'
    blocked = link.controller.poll(10.)
    if blocked is not None:
        assert blocked.kind == 'status'
        link.controller.sent(10.)
    link.update(replace(frames[-1], lane_capture_time=9.95, t_s=frames[7].t_s + .1))
    assert link.controller.poll(10.1) is protocol.START
