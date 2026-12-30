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


@pytest.mark.parametrize('fault', ['none', 'same_time', 'moving', 'masked', 'duplicate', 'stale', 'changed',
                                   'no_stop', 'wrong_id', 'no_motion_baseline', 'no_road'])
def test_fast_exposure_only_maintains_a_measured_stopped_reference(fault):
    from ruralav.perception.surface_evidence import _MovingOutline

    frame = _asphalt()
    frame[358:364, 313:321] = 235
    frame[360:362, 309:325] = 235
    frame[358:360, 313:321] = (40, 88, 197)
    road = np.ones((480, 640), np.float32)
    ob = contact(score=0., classification_source='contrast', box=(309, 358, 325, 364))
    key = ob.track_id
    evidence = SurfaceEvidence()
    evidence.previous, evidence.previous_t = frame.copy(), .2
    anchor = _MovingOutline(frame.copy(), ob.box, 1., stopped_box=ob.box,
                            stopped_warp=None if fault == 'no_stop' else np.eye(3),
                            multiple_views=fault != 'no_motion_baseline')
    evidence.compact[key] = anchor
    early = replace(ob, track_id=72 if fault == 'wrong_id' else key,
                    observation_age_s=.1 if fault == 'stale' else 0.)
    now = frame.copy()
    if fault == 'changed':
        now[358:360, 313:321] = 240
    if fault == 'no_road':
        road[361, 315] = 0.
    scene = [early, replace(early)] if fault == 'duplicate' else [early]
    t = .2 if fault == 'same_time' else .248
    evidence.update(now, road, scene, CAM, t, VisualMotion(), .05 if fault == 'moving' else 0.,
                    clear=fault != 'masked', low_height_m=.12)
    assert not early.compact_multiview and not early.compact_ground_match
    assert bool(evidence.compact) == (fault == 'none')
    if fault == 'none':
        assert evidence.compact[key].image is anchor.image
    road.fill(1.)
    evidence.update(frame, road, [ob], CAM, t+.15, VisualMotion(), 0., clear=True, low_height_m=.12)
    assert bool(ob.compact_ground_match) == (fault == 'none')
    assert not ob.low_profile_confirmed


@pytest.mark.parametrize('fault', ['none', 'old', 'moving', 'no_history', 'twice', 'missing', 'masked',
                                   'duplicate', 'occluded', 'changed', 'texture', 'drift', 'turn',
                                   'no_motion', 'reordered', 'reset', 'changed_id', 'rolling_again'])
def test_expired_motion_cannot_vote_or_recreate_a_lost_contact(fault):
    from ruralav.perception.surface_evidence import _MovingOutline

    road = np.ones((480, 640), np.float32)
    image = _asphalt()
    image[358:364, 313:321] = 235
    image[360:362, 309:325] = 235
    image[358:360, 313:321] = (40, 88, 197)
    original = contact(score=0., classification_source='contrast', box=(309, 358, 325, 364))
    key = original.track_id
    evidence = SurfaceEvidence()
    evidence.previous = image.copy()
    evidence.previous_t = .2
    evidence.compact[key] = _MovingOutline(evidence.previous, original.box, 1., multiple_views=fault != 'no_history')

    gap = .41 if fault == 'old' else .37
    stamp = .2 + gap
    delayed = image.copy()
    if fault == 'masked':
        road[360, 311] = 0.
    if fault == 'changed':
        delayed[358:360, 313:321] = 245
    if fault == 'texture':
        delayed[:, :309] = 120
    late = replace(original)
    if fault == 'drift':
        late.box = (312, 358, 328, 364)
        delayed = np.roll(delayed, 3, axis=1)
    scene = [] if fault == 'missing' else [late]
    if fault == 'duplicate':
        scene.append(replace(late))
    assert evidence.update(delayed, road, scene, CAM, stamp, VisualMotion(), .2 if fault == 'moving' else 0.,
                           clear=fault != 'occluded', low_height_m=.12) == ({}, {})
    assert not late.compact_ground_match and not late.compact_multiview and not late.low_profile_confirmed
    assert not evidence.compact and not evidence.baseline and not evidence.growing
    if fault == 'reset':
        evidence.reset()
    road.fill(1.)
    motion = VisualMotion(valid=fault != 'no_motion', observation_dt_s=.15,
                          yaw_rate_deg_s=12. if fault == 'turn' else 0.)
    current = replace(original, track_id=987 if fault == 'changed_id' else key)
    dt = {'reordered': -.05, 'twice': .37}.get(fault, .15)
    evidence.update(image, road, [current], CAM, stamp+dt, motion, .2 if fault == 'rolling_again' else 0.,
                    clear=True, low_height_m=.12)
    assert not evidence.reacquiring
    assert bool(current.compact_ground_match) == (fault == 'none')
    assert bool(current.compact_multiview) == (fault == 'none')
    assert not current.low_profile_confirmed and current.score == 0.


@pytest.mark.parametrize('h, distance, source', [
    (6, .18, 'contrast'), (7, .18, 'contrast'), (10, .22, 'detector'),
    (6, .18, 'late_contrast'), (7, .18, 'late_contrast')])
@pytest.mark.parametrize('fault', ['none', 'duplicate', 'stopped', 'untextured', 'covered', 'changed',
                                   'occupied', 'masked', 'turn', 'repeat_time', 'missing', 'delayed'])
def test_two_measured_advances_are_required_for_short_or_late_contact(h, distance, source, fault):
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
    network = source == 'detector'
    for i, frame in enumerate(frames):
        box, = _contrast_boxes(frame)
        ob = contact(score=.5 if network else 0., classification_source='detector' if network else 'contrast',
                     box=box, compact_box=box if network else None)
        scene = [] if source != 'contrast' and i < 2 else [ob]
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


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('fault', ['none', 'vertical', 'shadow', 'detached', 'wide'])
def test_proposal_includes_only_the_attached_side_column(side, fault):
    from ruralav.perception.hazards import _contrast_boxes

    image = _asphalt()
    image[350:358, 313:321] = 235
    image[352:356, 309:325] = 235
    image[350:352, 313:321] = (35, 65, 220)
    col = 308 if side < 0 else 325
    image[353, col] = 176
    if fault == 'vertical':
        image[349, 316] = 176
    if fault == 'shadow':
        image[350:352, 310:312] = 15
    if fault == 'detached':
        image[353, col+2*side] = 176
    if fault == 'wide':
        image[353, col+side] = 176
    expected = (309, 350, 325, 358)
    if fault == 'none':
        expected = (min(col, 309), 350, max(col+1, 325), 358)
    assert list(_contrast_boxes(image)) == [expected]


@pytest.mark.parametrize('fault', ['none', 'short', 'stale', 'masked', 'other_track', 'duplicate',
                                   'no_flow', 'occluded', 'handoff', 'neighbour', 'missing', 'bad_colour',
                                   'no_advance', 'gap', 'turn', 'reset', 'repeated', 'shrink', 'stopped'])
def test_quantised_motion_needs_a_new_measured_contact_before_ranging(fault):
    from ruralav.perception.passing import registered_component

    evidence = SurfaceEvidence()
    motion = VisualMotion(valid=True, observation_dt_s=.15, yaw_rate_deg_s=0.)
    road = np.ones((480, 640), np.float32)
    asphalt = _asphalt()
    evidence.update(asphalt, road, [], CAM, 0., motion, 1.5, clear=True, low_height_m=.12)

    def draw(width, bottom):
        frame = asphalt.copy()
        x = 322 + width
        frame[bottom-5:bottom, x+4:x+width-4] = 235
        frame[bottom-4:bottom-2, x:x+width] = 235
        frame[bottom-5:bottom-3, x+4:x+width-4] = (40, 88, 197)
        ob = contact(score=0., classification_source='contrast', box=(x, bottom-5, x+width, bottom))
        return frame, ob

    for i, (w, b) in enumerate(((12, 329), (13, 334), (14, 340))):
        if i:
            warp = ego_ground_homography(CAM, 1., .23, 0.)
            asphalt = cv2.warpPerspective(asphalt, warp, (640, 480))
        frame, ob = draw(w, b)
        speed = 0. if i == 1 and fault == 'no_advance' else .23/.15
        evidence.update(frame, road, [ob], CAM, .15*(i+1), motion, speed, clear=True, low_height_m=.12)
        assert not registered_component(ob) and not ob.compact_multiview and not evidence.compact
        assert not ob.low_profile_confirmed
    assert bool(evidence.unresolved) == (fault != 'no_advance')
    if fault == 'reset':
        evidence.reset()
    frame, ob = draw(14, 340)
    if fault != 'short':
        frame[340, 341:345] = 235
        ob.box = (336, 335, 350, 341)
    if fault == 'stale':
        ob.observation_age_s = .1
    if fault == 'masked':
        road[337, 342] = 0.
    if fault == 'no_flow':
        frame[:, :332] = 120
    if fault == 'bad_colour':
        frame[335:337, 340:346] = 235
    if fault == 'turn':
        motion = replace(motion, yaw_rate_deg_s=9.)
    if fault == 'other_track':
        ob.track_id += 1
    if fault == 'handoff':
        ob = replace(ob, score=.5, classification_source='detector', compact_box=ob.box)
    if fault == 'shrink':
        ob.box = (336, 335, 349, 341)
    scene = [] if fault == 'missing' else [ob]
    if fault == 'duplicate':
        scene.append(replace(ob))
    if fault == 'neighbour':
        scene.append(replace(ob, track_id=73, cls='person', box=(351, 328, 365, 345)))
    stamp = {'gap': .86, 'repeated': .15*3}.get(fault, .60)
    evidence.update(frame, road, scene, CAM, stamp, motion, 0. if fault == 'stopped' else .7,
                    clear=fault != 'occluded', low_height_m=.12)
    assert not evidence.unresolved and not ob.low_profile_confirmed
    assert bool(registered_component(ob)) == (fault == 'none')
    assert bool(evidence.compact) == (fault == 'none')
    if fault != 'none':
        road.fill(1.)
        current = contact(score=0., classification_source='contrast', box=(336, 335, 350, 341))
        evidence.update(frame, road, [current], CAM, stamp+.15, motion, 0., clear=True, low_height_m=.12)
        assert not registered_component(current) and not evidence.compact


@pytest.mark.parametrize('fault', ['none', 'range', 'single', 'detector', 'shadow', 'colour',
                                   'shift', 'too_short', 'occluded', 'no_road', 'no_flow'])
def test_resolving_edge_only_keeps_the_motion_reference(monkeypatch, fault):
    from ruralav.perception import pavement_patch

    previous = _asphalt()
    previous[358:364, 309:325] = 235
    previous[358:360, 313:321] = (40, 88, 197)
    image = previous.copy()
    image[357, 316:318] = image[364, 316:318] = 235
    if fault == 'colour':
        image[358:360, 313:321] = 235
    if fault == 'shadow':
        image[354:357, 314:320] = 24
    road = np.ones((480, 640), np.float32)
    if fault == 'no_road':
        road[362, 322] = 0.
    ob = contact(score=0., classification_source='contrast', box=(309, 357, 325, 365),
                 wiper_contact_occluded=fault == 'occluded')
    flow = np.eye(3)
    flow[0, 2] = 1.05 if fault == 'shift' else .3
    monkeypatch.setattr(pavement_patch, '_road_flow', lambda *a: None if fault == 'no_flow' else flow)
    match = compact_ground_match(image, previous, road, ob, [ob], np.eye(3),
                                   anchor_box=(309, 359 if fault == 'too_short' else 358, 325, 364),
                                   multiple_views=fault != 'single', reference_only=fault != 'range',
                                   detector_box=ob.box if fault == 'detector' else None, require_flow=True)
    assert bool(match) == (fault == 'none')
    assert not ob.compact_ground_match and not ob.low_profile_confirmed


def _approach_views():
    from ruralav.types import Obstacle

    image = _asphalt()
    image[384:398, 312:326] = 235
    image[389:393, 307:331] = 235
    image[384:389, 312:326] = (35, 65, 220)
    chip = image[370:409, 300:340]
    chip[:] = cv2.GaussianBlur(chip, (5, 5), .78)
    corners = np.float64([[[307, 384]], [[331, 398]]])
    for d in (.8, .69, .54, .41, .28, .14, .07, 0.):
        warp = np.linalg.inv(ego_ground_homography(CAM, 1., d, 0.))
        box = tuple(np.rint(cv2.perspectiveTransform(corners, warp).ravel()).astype(int))
        ob = Obstacle(41, 'object', .4, box if d else (307., 383.75, 331., 398.), zone='near',
                      distance_m=1.5+d, distance_forward_m=1.5+d, distance_source='ground_depth_fused',
                      distance_target='ground_contact', distance_status='estimated', distance_ground_m=1.5+d,
                      distance_depth_m=1.5+d, distance_ground_depth_relative_error=0., distance_observation_m=1.5+d,
                      compact_multiview=True, compact_ground_match=True, compact_box=box)
        yield cv2.warpPerspective(image, warp, (640, 480)), ob


@pytest.mark.parametrize('fault', ['none', 'occluded', 'duplicate', 'neighbour', 'gap', 'repeat', 'conflict',
                                   'limited', 'lost', 'shrink', 'different_id', 'no_depth', 'changed', 'new_camera'])
def test_road_profile_retains_full_extent_and_requires_current_independent_views(fault):
    from ruralav.perception.road_profile import RoadProfiles
    from ruralav.perception.passing import HazardAssessor, object_size

    profiles = RoadProfiles()
    for i, (image, ob) in enumerate(_approach_views()):
        sizes = profiles.measure(image, [ob], CAM, .8, .2*(i+1), .2*i, .875)
        if i < 3:
            assert not sizes
    assert object_size(CAM, ob.box, (640, 480))[1] > .12
    assert .11 < next(iter(sizes.values()))[1] < .12
    scene = [ob]
    clean, original = image.copy(), replace(ob)
    t = 1.8
    camera = CAM
    if fault == 'occluded':
        ob.wiper_overlap = .1
    if fault == 'duplicate':
        scene.append(replace(ob))
    if fault == 'neighbour':
        scene.append(replace(ob, track_id=64, cls='person', box=(334, 380, 345, 411)))
    if fault == 'gap':
        t = 2.1
    if fault == 'repeat':
        t = 1.6
    if fault == 'conflict':
        ob.distance_conflict = True
    if fault == 'limited':
        ob.distance_limited = True
    if fault == 'lost':
        scene.clear()
    if fault == 'shrink':
        ob.box = (310, 387, 329, 396)
    if fault == 'different_id':
        ob.track_id += 1
    if fault == 'no_depth':
        ob.distance_depth_m = np.nan
    if fault == 'changed':
        image[384:398, 307:331] = 0
    if fault == 'new_camera':
        camera = replace(CAM, pitch=.01)
    current = profiles.measure(image, scene, camera, 0., t, 1.6, .875)
    assert bool(current) == (fault == 'none')
    if not current:
        assert not profiles.measure(clean, [original], CAM, 0., t+.2, t, .875)
    if current:
        assessor = HazardAssessor({}, 640, 480)
        assert assessor._measure(ob, ob, [], scene, CAM, current)[1] < .12
        ob.classification_source = 'contrast'
        ob.score = 0.
        assert assessor._measure(ob, ob, [], scene, CAM, current)[1] > .12
        assert not assessor.current_low_support(scene, CAM, t, profiles=current)
