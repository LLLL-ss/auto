from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.perception.background_shift import BackgroundShift
from ruralav.perception.detection_trace import DetectionTrace


def scene():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 255, (150, 320, 3), dtype=np.uint8)
    b = cv2.warpAffine(a, np.float32([[1, 0, 9], [0, 1, -3]]), (320, 150))
    return a, b


def test_moves_only_position_when_widely_supported():
    a, b = scene(); estimator = BackgroundShift(); tr = SimpleNamespace(mean=np.arange(8, dtype=float))
    estimator.update(a, [], [tr], 0.); estimator.update(b, [], [tr], .1)
    np.testing.assert_allclose(tr.mean, [9, -2, 2, 3, 4, 5, 6, 7], atol=.15)
    assert estimator.applied_frames == 1
    estimator.reset(); assert estimator.previous is None and estimator.last_shift is None


@pytest.mark.parametrize('case', ['all_objects', 'wiper', 'seek', 'empty_texture', 'same_frame', 'size_change', 'no_tracks', 'object_only'])
def test_abstains_without_reliable_background(case):
    a, b = scene(); g = BackgroundShift(); tr = SimpleNamespace(mean=np.arange(8, dtype=float)); tracks = [tr]
    boxes = [[0, 0, 320, 150]] if case == 'all_objects' else []
    if case == 'empty_texture': a[:] = 0; b[:] = 0
    if case == 'object_only':
        a[:, 80:] = 0; b[:, 80:] = 0  # no agreeing corners over 40% of image width
    g.update(a, boxes, tracks, 0.)
    if case == 'size_change': b = b[:, :-2]
    g.update(a if case == 'same_frame' else b, boxes, [] if case=='no_tracks' else tracks,
             2. if case=='seek' else .1, np.ones(a.shape[:2], np.uint8) if case=='wiper' else None)
    np.testing.assert_equal(tr.mean, np.arange(8)); assert g.last_shift is None
    if case=='wiper': assert g.previous is None


def test_config_is_opt_in_and_rejects_non_boolean():
    assert not load_config()['obstacles']['background_shift']
    assert load_config(overrides={'obstacles':{'background_shift':True}})['obstacles']['background_shift']
    with pytest.raises(ConfigError): load_config(overrides={'obstacles':{'background_shift':'false'}})


def test_trace_separates_current_pending_stale_and_returned(tmp_path):
    tracks = [SimpleNamespace(idx=i,track_id=i+10,frame_id=f,is_activated=ok) for i,f,ok in
              [(1,5,False),(0,4,False),(2,5,True)]]
    tracker = SimpleNamespace(tracked_stracks=tracks,frame_id=5)
    data = np.zeros((3,6)); path=tmp_path/'log.jsonl'
    with DetectionTrace(path,{0:'car'}) as t:
        t.with_tracker(0.,data,data,data,data,[[0,0,4,4,12,.8,0,2]],[],tracker=tracker,shift=(9.,-3.))
    j=json.loads(path.read_text()); assert j['background_shift_px']==[9.,-3.]
    assert [(a['tracker_status'],a['tracker_id']) for a in j['association']]==[
        ('not_returned',None),('pending_confirmation',11),('returned',12)]
