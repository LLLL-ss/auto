"""Diagnostic output is opt-in and must not promote estimates into detector observations."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav.perception.detection_trace import DetectionTrace


def test_preserves_scores_input_indices_and_flow_source(tmp_path):
    path = tmp_path / 'trace.jsonl'; names = {2: 'car', 9: 'traffic light'}
    data = np.array([[3, 5, 20, 21, .19, 2], [25, 2, 29, 10, .70, 9]])
    assoc = data[:1].copy(); assoc[0, 4] = .451
    tracks = np.array([[3, 5, 20, 21, 8, .451, 2, 0]])
    obs = SimpleNamespace(box=(4, 6, 21, 22), cls='car', track_id=8, score=.19, detection_source='optical_flow')
    with DetectionTrace(path, names) as trace:
        trace(0., data, data[:1], data[:1], assoc, tracks, [obs])
        trace(.1, [], [], [], [], [], [])
    a, b = [json.loads(s) for s in path.read_text().splitlines()]
    assert a['model'][1]['cls'] == 'traffic light' and len(a['screened']) == 1
    assert a['distinct'][0]['score'] == pytest.approx(.19)
    assert a['association'][0]['association_score'] == pytest.approx(.451) and 'score' not in a['association'][0]
    assert a['tracked'][0]['input_index'] == 0 and a['tracked'][0]['track_id'] == 8
    assert a['emitted'][0]['source'] == 'optical_flow' and b['frame'] == 1 and not b['model']
    with pytest.raises(FileExistsError):
        DetectionTrace(path, names)


@pytest.mark.parametrize('size', [None, 832, 1280])
def test_export_size_is_a_one_run_override(monkeypatch, size):
    import main
    from ruralav import export
    class End(Exception): pass
    original = {'obstacles': {'imgsz': 640}, 'camera_profiles': [{'match': ['clip.mp4'],
                'obstacles': {'imgsz': 960, 'conf': .47}, 'wiper': {'enabled': True}}]}
    def load(path):
        assert path == 'my-camera.yaml'
        return original
    def stop(cfg, *args, **kwargs):
        from ruralav.config import apply_camera_profile
        matched, _ = apply_camera_profile(cfg, 'clip.mp4')
        assert cfg['obstacles']['imgsz'] == (size or 640)
        assert matched['obstacles'] == {'imgsz': size or 960, 'conf': .47}
        assert matched['wiper']['enabled']
        raise End
    monkeypatch.setattr(main, 'load_config', load)
    monkeypatch.setattr(export, 'export_session', stop)
    args = ['process', 'clip.mp4', '--config', 'my-camera.yaml']
    if size is not None: args += ['--detector-size', str(size)]
    with pytest.raises(End):main.main(args)
    assert original['obstacles']['imgsz'] == 640 and original['camera_profiles'][0]['obstacles']['imgsz'] == 960


def test_bad_export_size_is_not_silently_rounded():
    import main
    with pytest.raises(SystemExit) as error: main.main(['process', 'clip.mp4', '--detector-size', '1279'])
    assert error.value.code == 2
