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


@pytest.mark.parametrize('h, distance', [(6, .18), (7, .18), (10, .22)])
@pytest.mark.parametrize('fault', ['none', 'duplicate', 'stopped', 'untextured', 'covered', 'changed',
                                   'occupied', 'masked', 'turn', 'repeat_time', 'missing', 'delayed'])
def test_two_measured_advances_are_required_for_short_or_late_contact(h, distance, fault):
    from ruralav.perception.hazards import _contrast_boxes

    evidence = SurfaceEvidence()
    road = np.ones((480, 640), np.float32)
    image = _asphalt()
    y, x, w = 371, 332, 20 if h == 10 else 16
    image[y:y+h, x+4:x+w-4] = 235
    image[y+h//3:y+h-h//3, x:x+w] = 235
    image[y:y+h//3, x+4:x+w-4] = (35, 65, 220)
    warp = ego_ground_homography(CAM, 1., distance, 0.)
    frames = [cv2.warpPerspective(image, np.linalg.inv(np.linalg.matrix_power(warp, j)), (640, 480))
              for j in (2, 1, 0)]
    motion = VisualMotion(valid=True, observation_dt_s=.2, yaw_rate_deg_s=0.)
    speed = distance/.2
    evidence.update(_asphalt(), road, [], CAM, 0., motion, speed, clear=True, low_height_m=.12)
    late = h == 10
    for i, frame in enumerate(frames):
        box, = _contrast_boxes(frame)
        ob = contact(score=.5 if late else 0., classification_source='detector' if late else 'contrast',
                     box=box, compact_box=box if late else None)
        scene = [] if late and i < 2 else [ob]
        clear = True
        t = .2*(i+1)
        feedback = speed
        current = motion
        if i == 1:
            if fault == 'stopped':
                feedback = 0.
            if fault == 'duplicate':
                frame = frames[0]
            if fault == 'untextured':
                frame[:, 280:320] = 115
            if fault == 'covered':
                clear = False
            if fault == 'changed':
                frame[box[1]:box[3], box[0]:box[2]] = 240
            if fault == 'occupied':
                scene.append(replace(ob, track_id=72, cls='car'))
            if fault == 'masked':
                road[box[1], box[0]] = .05
            if fault == 'turn':
                current = replace(motion, yaw_rate_deg_s=18.)
            if fault == 'repeat_time':
                t = .2
            if fault == 'missing':
                frame = _asphalt()
            if fault == 'delayed':
                t += .45
        evidence.update(frame, road, scene, CAM, t, current, feedback, clear=clear, low_height_m=.12)
        road.fill(1.)
        assert bool(ob.compact_multiview) == (i == 2 and fault == 'none')
        assert bool(ob.compact_ground_match) == (i == 2 and fault == 'none')
        assert not ob.low_profile_confirmed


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


@pytest.mark.parametrize('fault', ['none', 'flow', 'restart_flow', 'misaligned', 'interrupted'])
def test_accelerating_outline_cannot_fall_back_to_unanchored_registration(monkeypatch, fault):
    from ruralav.perception import pavement_patch as patch

    evidence = SurfaceEvidence()
    image = _asphalt()
    image[358:367, 313:323] = 235
    image[361:364, 309:327] = 235
    image[358:361, 313:321] = (40, 88, 197)
    road = np.ones((480, 640), np.float32)
    motion = VisualMotion(valid=True, observation_dt_s=.1, yaw_rate_deg_s=0.)
    whole = contact(score=0., classification_source='contrast', box=(309., 358., 327., 367.))

    def step(frame, stamp, items, speed):
        evidence.update(frame, road, items, CAM, stamp, motion, speed, clear=True, low_height_m=.12)

    warp = ego_ground_homography(CAM, 1., .10, 0.)
    step(cv2.warpPerspective(image, np.linalg.inv(warp), (640, 480)), 0., [], 1.)
    step(image, .1, [whole], 1.)
    assert whole.compact_ground_match
    stamp = .2
    if fault == 'restart_flow':
        step(image, stamp, [whole], 0.)
        assert whole.compact_ground_match
        stamp += .1
    if fault in ('restart_flow', 'flow'):
        monkeypatch.setattr(patch, '_road_flow', lambda *args: None)
        # The integer match alone would accept a pitch-compensated crop.
        monkeypatch.setattr(patch, '_register', lambda *args: (0., 0.))
    target = replace(whole)
    if fault == 'misaligned':
        target = replace(target, classification_source='detector', score=.4,
                         compact_box=whole.box, box=(309., 356., 327., 365.))
    warp = ego_ground_homography(CAM, 1., .12, 0.)
    if fault in ('none', 'misaligned'):
        # Supply the exact measured road transform to isolate the caller's
        # routing of a successful flow vs the integer-only bootstrap.
        monkeypatch.setattr(patch, '_road_flow', lambda *args: warp)
    now = cv2.warpPerspective(image, warp, (640, 480))
    # Measure the actual rasterised extent including the resampled edge.
    white, colour, _ = patch._parts(now[350:384, 294:340])
    a, b, w, h = cv2.boundingRect((white | colour).astype(np.uint8))
    target.box = (294+a, 350+b, 294+a+w, 350+b+h)
    if target.compact_box:
        target.compact_box = target.box
        target.box = (294+a, 348+b, 294+a+w, 348+b+h)
    if fault == 'interrupted':
        motion = replace(motion, valid=False)
    step(now, stamp, [target], 1.2)
    assert bool(target.compact_ground_match) == (fault == 'none')
    assert not target.low_profile_confirmed
    if fault in ('flow', 'restart_flow', 'interrupted'):
        assert target.track_id not in evidence.compact


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('fault', ['none', 'detached', 'vertical', 'too_wide', 'masked',
                                   'shadow', 'no_flow', 'no_history', 'occupied', 'wiper'])
def test_restart_measures_both_colour_extents_and_rechecks_the_road(monkeypatch, side, fault):
    from ruralav.perception import pavement_patch as patch
    from ruralav.perception.passing import HazardAssessor
    from ruralav.perception.surface_evidence import _MovingOutline

    image = _asphalt()
    image[350:357, 313:321] = 235
    image[352:355, 309:325] = 235
    image[350:352, 313:321] = (40, 88, 197)
    road = np.ones(image.shape[:2], np.float32)
    full = (309, 350, 325, 357)
    box = (310, 350, 325, 357) if side < 0 else (309, 350, 324, 357)
    ob = contact(score=0., classification_source='contrast', box=box)
    motion = VisualMotion(valid=True, observation_dt_s=.15, yaw_rate_deg_s=0.)
    evidence = SurfaceEvidence()
    evidence.update(image, road, [], CAM, .1, motion, 0., clear=True, low_height_m=.12)
    if fault != 'no_history':
        evidence.compact[ob.track_id] = _MovingOutline(
            image.copy(), full, 1., np.eye(3), multiple_views=True, stopped_box=full)
    scene = [ob]
    if fault == 'detached':
        image[352, 307 if side < 0 else 326] = 235
    if fault == 'vertical':
        image[357, 316] = 235
    if fault == 'too_wide':
        image[352:355, 308 if side < 0 else 325] = 235
    if fault == 'masked':
        road[351, 309 if side < 0 else 324] = 0.
    if fault == 'shadow':
        image[352:355, 314:317] = 0
    if fault == 'no_flow':
        monkeypatch.setattr(patch, '_road_flow', lambda *args: None)
    if fault == 'occupied':
        scene.append(replace(ob, track_id=87, cls='person', box=(308, 349, 310, 358)))
    if fault == 'wiper':
        ob.wiper_overlap = .01
    evidence.update(image, road, scene, CAM, .25, motion, .17, clear=True, low_height_m=.12)
    assert bool(ob.compact_ground_match) == (fault == 'none')
    if fault == 'none':
        assert ob.box == full
        assert HazardAssessor.footprint(ob) == (309, 349, 325, 358)
        assert evidence.compact[ob.track_id].box == full
    assert not ob.low_profile_confirmed and ob.score == 0.
