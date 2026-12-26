"""Recovery of a weak red must keep the current-frame stop evidence."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import _simulator_heads
from ruralav.types import TrafficLamp
from test_red_stack_evidence import stacks


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", [None, "missing", "middle", "dim", "other", "untracked"])
def test_tracked_red_rechecks_current_both_apertures(mirror, fault):
    rgb = stacks()
    if fault == 'missing':
        rgb[9, 49] = 47
    if fault == 'middle':
        rgb[11, 49] = (252, 240, 100)
    if fault == 'dim':
        rgb[9, 24:26] = (240, 174, 78)
    if fault == 'other':
        rgb[14, 48] = 43
    image = np.full((480, 640, 3), 48, np.uint8)
    image[178:210, 280:365] = rgb[:, :, ::-1]
    if mirror:
        image = image[:, ::-1].copy()
    prior = ((305., 187.5), (329.5, 187.5))
    if mirror:
        prior = tuple((640-x, y) for x, y in prior)
    lamps = []
    paired = _simulator_heads(image, lamps, None if fault == 'untracked' else prior,
                              compact_pair_recheck=True, allow_new_green=False)
    assert bool(paired) == (fault is None)
    if paired:
        assert sorted(paired) == sorted(prior)
        assert [lamp.color for lamp in lamps if lamp.relevant] == ['red', 'red']


def test_recovery_does_not_remove_a_nearby_stop_lens():
    image = np.full((480, 640, 3), 48, np.uint8)
    image[178:210, 280:365] = stacks()[:, :, ::-1]
    prior = ((305., 187.5), (329.5, 187.5))
    image[188:191, 316:319] = (15, 180, 240)
    lamp = TrafficLamp((315, 186, 320, 194), .7, "yellow", "round", True, 3.)
    lamps = [lamp]
    assert _simulator_heads(image, lamps, prior, compact_pair_recheck=True, allow_new_green=False)
    assert lamp.relevant and lamp.color == 'yellow'
