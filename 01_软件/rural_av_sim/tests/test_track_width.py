import json

import numpy as np
import pytest

from ruralav.perception.track_width import observed_vehicle_edges
from ruralav.types import Obstacle
from tools.audit_track_width import narrow_tracks


BOX = (55, 31, 100, 72)
ROW = (30, 30, 130, 70, .91, 2)
NAMES = {0: 'person', 2: 'car', 7: 'truck'}


def refine(box=BOX, row=ROW, others=(), mask=None):
    rows = np.array([*others, row], dtype=np.float32)
    before = rows.copy()
    result = observed_vehicle_edges(box, rows, len(rows)-1, NAMES, (160, 256, 3), mask)
    np.testing.assert_array_equal(rows, before)
    return result


def test_uses_only_current_horizontal_edges_and_preserves_vertical_filter():
    assert refine(others=[(160, 90, 185, 120, .95, 7)]) == (30, 31, 130, 72)


@pytest.mark.parametrize('box,row', [
    ((35, 31, 125, 69), ROW), (BOX, (*ROW[:4], .33, 2)), (BOX, (*ROW[:5], 0)),
    ((55, 18, 100, 72), ROW), ((25, 31, 75, 72), ROW), (BOX, (1, 30, 140, 70, .95, 2)),
    (BOX, (30, 30, 130, 45, .99, 2)), ((72, 40, 60, 60), ROW), (BOX, (*ROW[:4], float('nan'), 2))])
def test_rejects_uncertain_or_unnecessary_change(box, row):
    assert refine(box, row) is None


def test_abstains_when_a_rider_is_inside_or_wiper_touches_the_observed_box():
    assert refine(others=[(38, 35, 42, 45, .3, 0)]) is None
    mask = np.zeros((160, 256), np.uint8); mask[36, 35] = 1
    assert refine(mask=mask) is None
    mask[:] = 0; assert refine(mask=mask) == (30, 31, 130, 72)


def test_audit_pairs_by_input_index_not_order_or_association_score():
    a = dict(box=ROW[:4], cls='car', score=.31)
    track = dict(box=BOX, track_id=7, input_index=1)
    rec = dict(frame=21, t_s=.25, distinct=[dict(a, cls='person'), a], tracked=[track],
               emitted=[dict(source='detector', track_id=7, box=ROW[:4], detector_width_used=True)])
    out, = narrow_tracks([rec]); assert out == (21, .25, 7, 1, 'car', .31, .45, 45., 100., 100., 1)
    del rec['emitted'][0]['detector_width_used']; assert list(narrow_tracks([rec]))[0][-1] == ''
    rec['emitted'][0]['source'] = 'optical_flow'; assert list(narrow_tracks([rec]))[0][-2:] == ('', '')
    track['input_index'] = -1
    with pytest.raises(ValueError, match='frame 21'): list(narrow_tracks([rec]))


def test_optical_flow_does_not_claim_a_new_width_measurement():
    assert not Obstacle(7, 'car', .9, BOX, detection_source='optical_flow').detector_width_used
