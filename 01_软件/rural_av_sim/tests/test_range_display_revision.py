"""Display and measurement-status regressions for the v0.30 maintenance build."""
import csv

import numpy as np
import pytest

from ruralav.export import ObstacleCSV
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput
from ruralav.viz.render import Renderer
from test_range_evidence import car, estimate, feed
from test_range_consistency import ranger
from test_reference_distance import case


def test_distance_line_is_compact_but_details_survive(monkeypatch):
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication
    from ruralav.config import load_config
    from ruralav.gui.panel import InfoPanel

    app = QApplication.instance() or QApplication([])
    panel = InfoPanel()
    renderer = Renderer(load_config())
    lines = []
    monkeypatch.setattr(renderer.tp, 'panel', lambda img, rect, rows, **kw: lines.append(rows[1][2]))
    obs = [car(i, distance_m=10. + i, **fields) for i, fields in enumerate((
        {'distance_conflict': True}, {'distance_limited': True}, {'distance_borrowed': True},
        {'distance_source': 'track_predicted', 'detection_source': 'optical_flow'}))]
    obs.append(car(5))  # unknown must not turn into zero
    result = FrameResult(1, 0., RoadGeometry(), SteeringOutput(), obs)
    renderer._obstacles(np.zeros((720, 1280, 3), dtype=np.uint8), result)
    assert lines == [o.distance_text for o in obs]
    assert lines[-1] == '距离未知'
    try:
        panel.update_result({'result': result, 'proc_ms': 1., 'fps': 16., 'bev': QImage(8, 8, QImage.Format_RGB32)})
        field = panel.vals['distances']
        for o in obs[:4]:
            assert o.distance_text in field.text() and o.distance_caveat not in field.text()
            assert o.distance_caveat in field.toolTip()
    finally:
        panel.close()
        app.processEvents()


@pytest.mark.parametrize('verified', [True, False])
def test_ground_only_status_and_raw_reading_match_export_after_occlusion(tmp_path, verified):
    _, r, ob = case(method='ground', scale=1., verified=verified)
    writer = ObstacleCSV(tmp_path/'objects.csv')
    try:
        writer.write(FrameResult(0, 0., RoadGeometry(), SteeringOutput(), [ob]))
        r.set_reference_scale(.55, [ob]); assert ob.distance_status == 'estimated'
        ob.wiper_contact_occluded = True
        r.update([ob], 1/16.)
        writer.write(FrameResult(1, 1/16., RoadGeometry(), SteeringOutput(), [ob]))
    finally:
        writer.close()
    with (tmp_path/'objects.csv').open(encoding='utf-8-sig') as f:
        seen, hidden = csv.DictReader(f)
    assert seen['distance_status'] == ('measured' if verified else 'estimated')
    assert float(seen['distance_ground_m']) == pytest.approx(7.8)
    assert hidden['distance_status'] == 'unavailable'
    assert not hidden['distance_m'] and not hidden['distance_ground_m'] and not hidden['distance_observation_m']


@pytest.mark.parametrize('via', ['flow', 'target_reset'])
def test_class_change_cannot_reuse_old_height_even_on_alternate_update_paths(via):
    r, _ = ranger(ratio_min_samples=2, flow_coast_s=.2); first = car()
    feed(r, first, 0., g=estimate(30, 0, 1., 'ground_calibrated'))
    state = r.consistency.tracks[1]; state.height_ratio.extend([.6, .6])
    next_ob = car(); next_ob.cls = 'truck'
    if via == 'flow':
        next_ob.detection_source = 'optical_flow'; r.update([next_ob], 1/16.)
    else:
        feed(r, next_ob, 1/16., d=estimate(12, 0, .5, 'metric3d', 'visible_surface'))
    state = r.consistency.tracks[1]
    assert state.cls == 'truck' and not state.height_ratio
    assert r.consistency.method_ratio(state, 'truck', 'height')[1] != 'track'
