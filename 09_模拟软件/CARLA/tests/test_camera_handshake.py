"""Run one timer tick of each acceptance entry with an in-memory vehicle panel."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gui_run
from traffic import smoke_start as smoke
from ruralav import config


@pytest.fixture
def panel(monkeypatch, tmp_path):
    # No Qt event loop, model, camera or TCP connection. Keep the actual STA
    # parser and both entry points' decision to match or engage.
    class Timer:
        def __init__(self, window):
            self.timeout = NS(connect=lambda callback: setattr(self, 'tick', callback))

        def start(self, interval):
            self.tick()

    state = dict(usable=True, engaged=False, failed=0)
    button = NS(isEnabled=lambda: True, isChecked=lambda: state['engaged'],
                click=lambda: state.update(engaged=True))

    class Window:
        vehicle = NS(link=NS(snapshot=state.copy), auto_button=button)
        worker = NS(playing=True, lane_follower=None, pipe=NS(local_camera=None))
        _carla_preview = None
        show = resize = setAttribute = _on_frame = lambda *args: None

    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('RURALAV_ENTRY_SMOKE', str(tmp_path))
    monkeypatch.setattr(gui_run, 'BASE', tmp_path)
    monkeypatch.setattr(gui_run, 'read_state', lambda: pytest.fail('No external state reads in this test'))
    monkeypatch.setattr(gui_run._Screenshots, 'capture', lambda self, widget, name: None)
    monkeypatch.setattr(config, 'vehicle_settings_path', lambda: tmp_path / 'vehicle_adjustment.json')
    for name, module in {
        'ruralav.pipeline': NS(),
        'ruralav.gui.main_window': NS(MainWindow=Window),
        'ruralav.gui.worker': NS(PlaybackWorker=NS(_emit=lambda *args: None)),
        'PyQt5.QtCore': NS(Qt=NS(WA_DontShowOnScreen=0), QTimer=Timer),
        'PyQt5.QtWidgets': NS(QApplication=NS(topLevelWidgets=lambda: []), QDialog=object),
        'main': NS(main=lambda argv: Window().show() or 0),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state


@pytest.mark.parametrize('mode', ['full', 'vision'])
@pytest.mark.parametrize('fields, ready', [
    ('NAV=0 LANE=1 VTL=14 BLOCK=none', True),
    ('NAV=1 GUIDE=6 VTL=14 BLOCK=none', False),
    ('NAV=0 LANE=1 VTL=14 BLOCK=none GUIDE=6', False),
    ('NAV=0 LANE=1 VTL=14 BLOCK=none LAT=0', False),
    ('NAV=0 LANE=1 VTL=14 BLOCK=red', False),
    ('NAV=0 LANE=1 BLOCK=none', False),
])
def test_preview_and_drive_require_the_same_camera_handshake(panel, mode, fields, ready, tmp_path, monkeypatch):
    panel['last_reply'] = (f'STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET CARLA=1 {fields} '
                           'HIT=0 FRAME=40')
    vision = mode == 'vision'
    profile = smoke.HERE.parent / smoke.start.client_profile(vision, vision)
    (tmp_path / 'request.json').write_text(json.dumps(dict(mode=mode, seconds=10)), encoding='utf8')
    assert smoke.probe(['live', 'http://127.0.0.1:18080/video', *([] if vision else ['--speed', '10']),
                        '--no-record', '--connect-vehicle', '--autoplay', '--config', str(profile)]) == 0
    status, = [row for row in smoke.read_events(tmp_path / 'gui.jsonl') if row['event'] == 'status']
    assert not status['engaged']

    output = tmp_path / 'guicamera'
    output.mkdir()
    monkeypatch.setattr(sys, 'argv', ['gui_run.py', 'camera', *(['--live-vision'] if vision else [])])
    assert gui_run.run() == 0
    record = json.loads((output / 'records.jsonl').read_text(encoding='utf8'))
    assert (status['matched'], record['engaged']) == (ready, ready)
