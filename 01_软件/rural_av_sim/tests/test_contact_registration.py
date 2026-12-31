"""Road registration for identity does not constitute a height observation."""
import cv2
import numpy as np
import pytest

from ruralav.perception.hazards import HazardDetector, _Track
from ruralav.perception.pavement_patch import same_road_component
from test_surface_observation_flow import _asphalt


@pytest.mark.parametrize('fault', ['none', 'colour', 'texture', 'reversed', 'shifted'])
def test_flat_contact_requires_two_road_flanks_and_current_colour(fault):
    before = _asphalt()
    before[337:343, 346:361] = 235
    before[337:340, 349:357] = (40, 88, 197)
    prior = (346, 337, 361, 343)
    current = (352, 354, 370, 363)
    warp = np.float64([[1.2, 0., 352.-346*1.2], [0., 1.44, 354.-337*1.44]])
    after = cv2.warpAffine(before, warp, (640, 480))
    if fault == 'colour':
        after[354:359, 352:370] = 235
    if fault == 'texture':
        after[:, :348] = 110
    if fault == 'shifted':
        after[350:370] = np.roll(after[350:370], -6, axis=1)
    if fault == 'reversed':
        before, after = after, before
    assert bool(same_road_component(after, before, current, prior)) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'duplicate', 'unpaired', 'stale', 'miss', 'lost_colour'])
def test_wider_neural_box_requires_continuous_unique_road_pair(fault):
    image = _asphalt()
    image[364:374, 366:386] = 235
    image[364:368, 370:382] = (40, 88, 197)
    now = image.copy()
    if fault == 'lost_colour':
        now[364:368, 370:382] = 235
    component = _Track(1, (363, 361, 389, 377), 'object', .3, 5)
    component.previous = (component.box, .1)
    extent = (365., 364.5, 388.5, 376.5)
    tr = _Track(2, extent, 'object', .3, 5)
    tr.hits.extend((fault != 'miss', True))
    tr.previous = ((366., 364., 387., 375.), .1)
    tr.paired_outline = None if fault == 'unpaired' else (1, 0. if fault == 'stale' else .1)
    prior = {tr: (tr.previous[0], True)}
    if fault == 'duplicate':
        prior[object()] = (extent, True)
    result = HazardDetector._first_publication(tr, component, prior, images=(now, image))
    assert bool(result) == (fault == 'none')
    assert tr.box == extent and tr.tid == 2
