"""Signal and road evidence must not outlive the exposures that established it."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.lamp_surface import GraphicTrack, extended_amber_print
from ruralav.perception.surface_evidence import NearFieldGuard
from ruralav.pipeline import Pipeline
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import TrafficLamp, TrafficSignal, VisualMotion, RoadGeometry
from test_camera_passage import _asphalt, _view, CAM


@pytest.mark.parametrize('live', [True, False])
@pytest.mark.parametrize('latch', ['none', 'candidate', 'confirmed', 'both'])
def test_gap_cannot_clear_a_live_hold_or_carry_motion_to_another_exposure(live, latch):
    fsm = AdvisoryFSM(load_config())
    fsm.waiting_for_green = latch in ('confirmed', 'both')
    fsm.start_signal_pending = latch in ('candidate', 'both')
    guard = NearFieldGuard(2.9)
    guard.hidden.add(1)
    guard.contacts[2] = (4, 5, 6, 7)
    guard.braking.add(3)
    guard.passage.remaining_m, guard.passage.limit_mps = 3., .4
    guard.passage.span_m, guard.passage.span_s = .01, .1
    guard.passage.view = _view(_asphalt())
    pipe = SimpleNamespace(speed=SimpleNamespace(live=live), fsm=fsm, near_field=guard,
                           reset=lambda: (guard.reset(), fsm.reset()))
    Pipeline._reset_discontinuity(pipe)
    pending = live and latch != 'none'
    assert fsm.start_signal_pending == fsm.waiting_for_green == pending
    assert guard.hidden == ({1, 2, 3} if live else set())
    assert guard.passage.remaining_m == (3. if live else 0.)
    assert guard.passage.view is None and guard.passage.span_m == guard.passage.span_s == 0.
    if pending:
        road = RoadGeometry(status='ok', confidence=.9)
        assert fsm.update(road, [], 2., True, TrafficSignal(), speed_mps=0.).state == 'WAIT'
        assert fsm.start_signal_pending and fsm.waiting_for_green


@pytest.mark.parametrize('bad', [.3, .05, float('nan'), float('inf')])
def test_non_monotonic_sample_breaks_subpixel_baseline_even_with_fresh_next_speed(bad):
    guard = NearFieldGuard(2.9)
    limit = guard.passage
    limit.remaining_m, limit.limit_mps = 2., .38
    frame = _asphalt()
    motion = VisualMotion(valid=True, observation_dt_s=.1, yaw_rate_deg_s=0.)
    for key, t in enumerate((.1, .2, .3, bad, .4)):
        guard.update([], CAM, .875, .12, t, speed_key=key, motion=motion,
                     image=frame, pavement=np.ones(frame.shape[:2], np.float32))
        if key == 2:
            assert limit.span_s > 0.
        if key == 3:
            assert limit.view is None
    assert limit.span_s == limit.span_m == 0.
    assert limit.limit_mps == .38 and limit.remaining_m == 2.


@pytest.mark.parametrize('fault', ['ok', 'red', 'green', 'white', 'dim', 'new_lens', 'move', 'first',
                                   'prior', 'turn', 'short', 'strong', 'margin', 'occluded', 'one'])
def test_corroboration_needs_two_independent_full_faces_and_cannot_extend_itself(fault):
    hsv = np.full((120, 200, 3), (0, 0, 135), np.uint8)
    hsv[42:62, 52:62] = (21, 150, 185)
    hsv[42:62, 54:56] = (15, 155, 183)
    hsv[42:62, 59:61] = (14, 88, 76)
    lamp = TrafficLamp((52, 42, 62, 62), .3, 'yellow', 'arrow', True, 24.)
    previous = None
    for _ in range(1 if fault == 'first' else 2):
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        previous, used = GraphicTrack.observe(frame, lamp, 2, previous, extended_amber_print(frame, lamp, 2))
        assert not used and previous is not None
    hsv[50:52, 52] = (18, 240, 132)
    if fault in ('red', 'green', 'white', 'dim', 'margin'):
        hsv[50, 51 if fault == 'margin' else 56] = {
            'white': (0, 0, 225), 'red': (0, 158, 176), 'green': (64, 150, 178),
            'dim': (19, 236, 125), 'margin': (23, 189, 254)}[fault]
    elif fault == 'one':
        hsv[50, 52] = (21, 150, 185)
    elif fault == 'new_lens':
        hsv[50, 59] = (23, 165, 199)
    elif fault == 'move':
        previous.box = (56, 42, 66, 62)
    elif fault == 'prior':
        previous = None
    elif fault == 'turn':
        lamp.shape = 'arrow_up'
    elif fault == 'short':
        lamp.size_px = 6.
    elif fault == 'strong':
        lamp.score = .65
    elif fault == 'occluded':
        hsv[49:55, 52:62] = (0, 0, 25)
    next_track, used = GraphicTrack.observe(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2, previous, False)
    assert used == (fault == 'ok')
    assert next_track is None


@pytest.mark.parametrize('issue', ['ok', 'red', 'green', 'other', 'early', 'many', 'strong', 'different', 'round'])
def test_unconfirmed_history_cannot_manufacture_more_votes(issue):
    from ruralav.perception.traffic_light import TrafficLightRecognizer
    r = TrafficLightRecognizer(load_config(), 280, 180)
    lamp = TrafficLamp((166, 56, 171, 68), .24, 'yellow', 'unknown', True, 12.)
    phase = issue if issue in ('red', 'green') else 'yellow'
    for i in range(3 if issue == 'many' else 2):
        r.history.append((1.+i*.1, phase, '', [(167 if issue == 'different' else 168.5, 62.)]))
    if issue == 'round':
        lamp.shape = 'round'
    if issue == 'strong':
        lamp.score = .8
    if issue == 'early':
        lamp.size_px = 4.
    before = list(r.history)
    assert r._review_history([lamp, lamp] if issue == 'other' else [lamp]) == (issue == 'ok')
    assert list(r.history) == before


@pytest.mark.parametrize('issue', ['ok', 'red', 'green', 'white', 'new', 'old', 'gap', 'disjoint'])
def test_divided_panel_requires_the_same_full_strokes_and_checks_both_exposures(issue):
    from ruralav.perception.lamp_surface import _registered_artwork
    after = np.full((13, 6, 3), (0, 0, 155), np.uint8)
    after[:, 1:4] = (20, 165, 190)
    before = after.copy()
    if issue == 'gap':
        after[:, 0] = (20, 165, 190)
    elif issue == 'disjoint':
        before[:, 1] = (0, 0, 145)
        after[:, 3] = (0, 0, 145)
    elif issue in ('new', 'old'):
        (after if issue == 'new' else before)[5, 2] = (23, 224, 155)
    elif issue != 'ok':
        after[6, 4] = {'green': (64, 164, 120), 'red': (1, 130, 129), 'white': (0, 0, 245)}[issue]
    assert _registered_artwork(cv2.split(before), cv2.split(after), 5) == (issue == 'ok')


@pytest.mark.parametrize('issue', ['ok', 'flow', 'residual', 'translation', 'shear', 'scale',
                                   'reversal', 'shift', 'stationary', 'stretch', 'height', 'width'])
def test_subpixel_refit_cannot_search_for_a_matching_object(monkeypatch, issue):
    from ruralav.perception import pavement_patch as patch
    image = _asphalt()
    prior = (210, 245, 222, 250)
    box = (212, 252, 225, 257)
    flow = np.float64([[1.08, 0., 212-1.08*210], [0., 1.18, 252-1.18*245], [0., 0., 1.]])
    residual = np.eye(3)
    residual[:2, 2] = (.22, -.15)
    if issue == 'flow':
        flow = None
    elif issue == 'residual':
        residual = None
    elif issue == 'translation':
        residual[0, 2] = .51
    elif issue == 'shear':
        residual[0, 1] = .04
    elif issue == 'scale':
        residual[0, 0] = .96
    elif issue == 'reversal':
        flow[1, 1] = .99
    elif issue == 'shift':
        flow[1, 2] += .75
    elif issue == 'stationary':
        box = prior
    elif issue == 'stretch':
        box = (212, 252, 225, 260)
    elif issue == 'height':
        box = (212, 253, 225, 257)
    elif issue == 'width':
        box = (212, 252, 224, 257)
    calls = []

    def measure(current, aligned, measured, anchor, pad, *, prealigned):
        assert prealigned and current is image and measured == box
        calls.append(anchor)
        return residual

    monkeypatch.setattr(patch, '_road_flow', measure)
    adjusted = patch._refine_short_footprint(image, image, box, prior, 4, flow)
    assert (adjusted is not None) == (issue == 'ok')
    assert len(calls) <= 1
    if issue == 'ok':
        np.testing.assert_allclose(adjusted, residual @ flow)


@pytest.mark.parametrize('face', [True, False])
def test_subpixel_refit_still_requires_a_full_current_face(monkeypatch, face):
    from ruralav.perception import pavement_patch as patch
    image = _asphalt()
    flow = np.float64([[1.08, 0., 212-1.08*210], [0., 1.18, 252-1.18*245], [0., 0., 1.]])
    residual = np.eye(3)
    residual[1, 2] = -.25
    calls = []

    def measure(*args, prealigned=False):
        return residual if prealigned else flow

    def check(*args):
        calls.append(args[-1])
        return face

    monkeypatch.setattr(patch, '_road_flow', measure)
    monkeypatch.setattr(patch, '_projected_face', check)
    assert patch.same_road_component(image, image, (212, 252, 225, 257), (210, 245, 222, 250)) == face
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], residual @ flow)
