"""A short observation can anchor a match, never a clearance vote."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.pavement_patch import compact_ground_match
from ruralav.perception.road_loss import ego_ground_homography
from ruralav.perception.surface_evidence import SurfaceEvidence
from ruralav.types import VisualMotion
from test_camera_near_field import contact
from test_surface_observation_flow import CAM, _asphalt


@pytest.mark.parametrize('case', ['valid', 'short', 'smaller', 'no_motion', 'gap', 'occluded', 'duplicate',
                                  'changed_id', 'drift', 'reset', 'lost_strip', 'masked', 'shadow', 'missing'])
def test_short_rolling_outline_cannot_grant_clearance(case):
    evidence = SurfaceEvidence()
    image = _asphalt()
    image[358:365, 313:321] = 235
    image[360:363, 309:325] = 235
    image[358:360, 313:321] = (40, 88, 197)
    road = np.ones(image.shape[:2], np.float32)
    box = (309., 358., 325., 364. if case == 'smaller' else 365.)
    ob = contact(score=0., classification_source='contrast', box=box)
    motion = VisualMotion(valid=True, observation_dt_s=.1, yaw_rate_deg_s=0.)

    def step(frame, items, stamp, speed, clear=True):
        evidence.update(frame, road, items, CAM, stamp, motion, speed, clear=clear, low_height_m=.12)

    warp = ego_ground_homography(CAM, 1., .12, 0.)
    prior = cv2.warpPerspective(image, np.linalg.inv(warp), image.shape[1::-1])
    assert not compact_ground_match(image, prior, road, ob, [ob], warp)
    step(prior, [], 0., 1.2)
    step(image, [ob], .1, 0. if case == 'no_motion' else 1.2)
    assert not ob.compact_ground_match and not ob.low_profile_confirmed
    dipped = np.roll(image, -3, axis=0)
    current = replace(ob, box=(309., 355., 325., 362.))
    if case == 'lost_strip':
        dipped[340:380, 260:305] = 120
    if case == 'shadow':
        dipped[357:360, 316:319] = 0
    if case == 'masked':
        road[358, 317] = .1
    items = [current, replace(current)] if case == 'duplicate' else [current]
    stamp = .6 if case == 'gap' else .2
    step(dipped, [] if case == 'missing' else items, stamp, .06, clear=case != 'occluded')
    assert not current.compact_ground_match and not current.low_profile_confirmed
    if case == 'reset':
        evidence.reset()
    stopped = image.copy()
    if case != 'short':
        stopped[365, 313:321] = 235
    shift = 6 if case == 'drift' else 0
    for i in range(1, 5):
        last = replace(ob, track_id=42 if case == 'changed_id' else ob.track_id,
                       box=(309.+shift, 358., 325.+shift, 365. if case == 'short' else 366.))
        step(np.roll(stopped, shift, axis=1), [last], stamp+i*.1, 0.)
        assert bool(last.compact_ground_match) == (case == 'valid')
        assert not last.low_profile_confirmed and last.score == 0.


@pytest.mark.parametrize('fault', ['none', 'two_rows', 'changed', 'duplicate', 'gap', 'masked',
                                   'other_track', 'no_anchor', 'shadow', 'no_texture'])
def test_brake_fringe_preserves_only_the_reference(fault):
    image = _asphalt()
    image[358:367, 313:323] = 235
    image[361:364, 309:327] = 235
    image[358:361, 313:321] = (40, 88, 197)
    road = np.ones(image.shape[:2], np.float32)
    evidence = SurfaceEvidence()
    motion = VisualMotion(valid=True, observation_dt_s=.15, yaw_rate_deg_s=0.)
    whole = contact(score=0., classification_source='contrast', box=(309., 358., 327., 367.))
    warp = ego_ground_homography(CAM, 1., .15, 0.)
    earlier = cv2.warpPerspective(image, np.linalg.inv(warp), image.shape[1::-1])

    def step(frame, stamp, items, speed):
        evidence.update(frame, road, items, CAM, stamp, motion, speed, clear=True, low_height_m=.12)

    step(earlier, 0., [], 1.)
    step(image, .15, [] if fault == 'no_anchor' else [whole], 1.)
    assert whole.compact_ground_match == (fault != 'no_anchor')
    dipped = np.roll(image, -2, axis=0)
    short = replace(whole, box=(309., 356., 327., 363. if fault == 'two_rows' else 364.))
    if fault == 'changed':
        dipped[356:359, 313:321] = 235
    if fault == 'shadow':
        dipped[359:362, 314:317] = 20
    if fault == 'masked':
        road[361, 318] = .2
    if fault == 'other_track':
        short = replace(short, track_id=77)
    if fault == 'no_texture':
        dipped[340:380, 250:305] = 110
    stamp = .7 if fault == 'gap' else .3
    step(dipped, stamp, [short, replace(short)] if fault == 'duplicate' else [short], .05)
    assert not short.compact_ground_match and not short.low_profile_confirmed
    assert (whole.track_id in evidence.compact) == (fault == 'none')
    road.fill(1.)
    now = replace(whole)
    step(image, stamp+.15, [now], 0.)
    assert bool(now.compact_ground_match) == (fault == 'none')
    assert not now.low_profile_confirmed and now.score == 0.
