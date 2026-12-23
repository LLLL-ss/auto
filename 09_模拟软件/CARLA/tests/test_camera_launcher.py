"""The standalone camera entry should use the same live launcher as the GUI."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import start_simulation as sim
from traffic import start


@pytest.mark.parametrize('argv, fps, client', [([], 30, False),
                                               (['--local-lane', '--with-client', '--fps', '24'], 24, True)])
def test_standalone_camera_has_shared_capture_and_render_cadence(monkeypatch, argv, fps, client):
    def collect(options):
        args = start.parse_args(options)
        runtime = start.Runtime()
        runtime._spawn = lambda cmd, **kw: (cmd, kw['env'])
        engine, _ = runtime.start_engine(Path('engine.exe'), args, {})
        server, env = runtime.start_server(args, {})
        gui, _ = runtime.start_client(args, {})
        assert args.with_client is client
        assert (args.vehicles, args.walkers) == (0, 0)
        assert '--carla-local-lane' in server
        assert env['RURALAV_CAMERA_FPS'] == str(fps)
        assert f'-fps={fps}' in engine and f'-ExecCmds=t.MaxFPS {fps}' in engine
        assert Path(gui[-1]).name == 'client_vision.yaml'
        assert '--speed' not in gui
        return 0

    monkeypatch.setattr(start, 'main', collect)
    monkeypatch.setattr(sys, 'argv', ['start_simulation.py', *argv])
    monkeypatch.setattr(sim, 'find_carla_executable', lambda: None)
    assert sim.main() == 0
