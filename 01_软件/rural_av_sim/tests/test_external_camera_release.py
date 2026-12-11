"""Offline horizon evidence and source-specific calibration regressions."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav import config
from ruralav.geometry import horizon
from ruralav.geometry.calibration import build_camera, load_calibration
from ruralav.perception.ranging import ObstacleRanger


def test_unique_sampling_keeps_long_video_grid():
    assert np.array_equal(horizon._sample_indices(19210, 300), np.linspace(.02*19210, .98*19210, 300).astype(int))
    assert horizon._sample_indices(64, 300).tolist() == list(range(1, 63))
    assert horizon._sample_indices(0, 300).size == 0


def test_three_source_frames_cannot_become_fifteen_votes(monkeypatch):
    class Capture:
        idx = 0
        def get(self, key):
            return {horizon.cv2.CAP_PROP_FRAME_COUNT: 3, horizon.cv2.CAP_PROP_FRAME_WIDTH: 100,
                    horizon.cv2.CAP_PROP_FRAME_HEIGHT: 60}[key]
        def set(self, _, i): self.idx = i
        def read(self):
            self.idx += 1
            return self.idx != 2, None if self.idx == 2 else self.idx-1
        def release(self): pass
    seen = []
    monkeypatch.setattr(horizon.cv2, 'VideoCapture', lambda _: Capture())
    monkeypatch.setattr(horizon, '_vp_u_from_scan', lambda *args: (50., 25.))
    scan = SimpleNamespace(ok=True, width_zero_v=25., width_fit_n=20, width_fit_rel_rms=.01)
    result = horizon.estimate_vanishing_point(config.load_config(), 'short.mp4',
            SimpleNamespace(predict=seen.append), SimpleNamespace(reset=lambda: None, extract=lambda *args: scan))
    assert result['failed'] and result['n_width_frames'] == result['n_sampled'] == 2
    assert result['n_unique_selected'] == 3 and seen == [0, 2]


def test_cache_identity_and_cache_only_mode(tmp_path, monkeypatch):
    cfg = config.load_config(overrides={'device': 'cpu', 'camera': {'auto_horizon_dir': str(tmp_path)}})
    a, b = [tmp_path / part / 'clip.mp4' for part in ('a', 'b')]
    for f in (a,b): f.parent.mkdir(); f.write_bytes(b'clip')
    pa = horizon.cache_path(cfg, a)
    assert pa != horizon.cache_path(cfg, b)
    a.write_bytes(b'new clip'); assert pa != horizon.cache_path(cfg, a)
    assert horizon.cache_path(cfg, a) != horizon.cache_path(config.deep_merge(cfg, {'camera': {'horizon_ratio': .51}}), a)
    (tmp_path/'clip.json').write_text('{"vp_u": 12345}')
    with pytest.raises(RuntimeError, match='匹配'): horizon.load_or_estimate(cfg, a, None, None)
    calls = []
    def estimate(*args): calls.append(1); return {'failed': True}
    monkeypatch.setattr(horizon, 'estimate_vanishing_point', estimate)
    assert horizon.load_or_estimate(cfg, a, 1, 1) is None
    assert horizon.load_or_estimate(cfg, a, None, None) is None and calls == [1]
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('height', [375,376])
def test_kitti_intrinsics_and_range_only_height(height):
    cfg = config.load_config('configs/kitti_20110926_cam02_ground.yaml')
    calib = load_calibration(cfg); cam = build_camera(cfg, 1242, height, calib, None)
    ranger = ObstacleRanger(cfg, cam, calib)
    assert cam.cx == 609.5593 and cam.cy == 172.854 and cam.fx == cam.fy == 721.5377
    assert not cam.calibrated and cam.unit == 'h' and cam.height_m == 1
    assert ranger.height_m == 1.65 and ranger.estimated and ranger.origin == 'camera_ground'
    with pytest.raises(ValueError, match='分辨率'): build_camera(cfg, 621, 188, calib, None)
    with pytest.raises(ValueError, match='分辨率'): build_camera(cfg, 1242, 376, {**calib,'allow_even_right_bottom_padding':False}, None)


@pytest.mark.parametrize('intr', [{'fx': 100.}, {'fx': -1, 'fy': 20, 'cx': 0, 'cy': 0},
                                  {'fx': 2, 'fy': float('nan'), 'cx': 0, 'cy': 0}])
def test_bad_intrinsics_fail_before_use(intr):
    with pytest.raises(ValueError, match='内参'): build_camera(config.load_config(), 24, 16, {'intrinsics': intr}, None)


def test_camera_preset_not_contaminated_by_local_display_preference(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PROJECT_ROOT', tmp_path)
    (tmp_path/'configs').mkdir(); config.save_reference_scale(.55)
    preset = config.DEFAULT_CONFIG.with_name('kitti_20110926_cam02_ground.yaml')
    def scale(cfg): return cfg['obstacles']['distance']['reference_scale']
    assert scale(config.load_config(preset)) == 1.
    assert scale(config.load_config(preset, {'obstacles':{'distance':{'reference_scale':.75}}})) == .75
    assert scale(config.load_config(config.DEFAULT_CONFIG)) == .55
