"""Replay the start guard with fresh steering and no vehicle connections."""
from pathlib import Path

import pytest

from ruralav.config import load_config
from tools.check_camera_starts import audit


@pytest.mark.parametrize('profile', ['client_carla.yaml', 'client_lane.yaml', 'client_vision.yaml'])
def test_camera_start_audit_holds_on_red_and_can_release_on_confirmed_green(tmp_path, profile):
    cfg = load_config(Path(__file__).resolve().parents[3] / '09_模拟软件' / 'CARLA' / profile)
    cfg['vehicle']['transport']['dry_run'] = True
    rows = [dict(captured=t, ready=t + .05, advice='CRUISE', raw=raw, light=light, turning=False)
            for t, raw, light in [(10., 'red', 'none'), (10.2, 'none', 'none'), (10.4, 'green', 'green')]]
    result = audit(cfg, rows, tmp_path)
    assert [row[2] for row in result] == ['hold', 'hold', 'cruise']
    assert result[0][3] and not result[-1][3]
