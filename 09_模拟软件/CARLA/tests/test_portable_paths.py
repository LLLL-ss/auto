"""Exercise a relocated checkout without starting CARLA or connecting to a vehicle."""
from pathlib import Path
import os
import runpy
import shutil
import subprocess
import sys
import venv

import pytest

HERE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('external', [False, True])
def test_runtime_paths_in_relocated_checkout(tmp_path, monkeypatch, external):
    root = tmp_path / '项目 副本'
    sim = root / '09_模拟软件/CARLA'
    packaged = root / '09_模拟软件/CARLA_0.9.16'
    for source in (HERE, HERE / 'traffic', HERE.parents[1] / '车载服务端/vserver',
                   HERE.parents[1] / '01_软件/rural_av_sim/ruralav', HERE.parent / 'CARLA_0.9.16'):
        target = root / source.relative_to(HERE.parents[1])
        target.mkdir(parents=True)
        for script in source.glob('*.py'):
            shutil.copyfile(script, target / script.name)
    runtime = tmp_path / '外部 运行包' if external else packaged
    if external:
        monkeypatch.setenv('RURALAV_CARLA_ROOT', str(runtime))
    else:
        monkeypatch.delenv('RURALAV_CARLA_ROOT', raising=False)
    setup = runpy.run_path(str(packaged / '准备Python接口.py'))
    assert setup['TARGET'] == runtime / 'PythonAPI/site-packages'
    setup['TARGET'].mkdir(parents=True)
    (setup['TARGET'] / 'carla.py').write_text('# Offline API stub\n', encoding='utf-8')
    # A fresh interpreter prevents an earlier test's imports hiding a stale checkout path.
    check = '''
from pathlib import Path
import sys
runtime = Path(sys.argv[1])
here = Path.cwd()
sys.path.insert(0, str(here.parents[1] / '车载服务端'))
from traffic import start
from vserver import carla_adapter
import collect_map_split as collect
import run_acceptance as runner
assert start.Runtime().root == runtime
assert runner.API == collect.CARLA_PYTHON == runtime / 'venv/Scripts/python.exe'
assert collect.START == here / 'traffic/start.py' and collect.GUI == here / 'gui_run.py'
assert Path(carla_adapter._load_carla().__file__) == runtime / 'PythonAPI/site-packages/carla.py'
'''
    subprocess.run([sys.executable, '-B', '-E', '-c', check, str(runtime)], cwd=sim, check=True)


def test_old_install_script_uses_its_own_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv('RURALAV_CARLA_ROOT', raising=False)
    script = tmp_path / 'prepare_python_api.py'
    shutil.copyfile(HERE / script.name, script)
    assert runpy.run_path(str(script))['RUNTIME'] == tmp_path / 'runtime'


def test_interaction_can_be_executed_from_another_directory(tmp_path):
    subprocess.run([sys.executable, '-B', '-E', HERE / 'traffic/interaction.py', '--help'],
                   cwd=tmp_path, check=True, capture_output=True)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows command scripts')
def test_vision_shortcut_forwards_to_project_launcher(tmp_path):
    script = Path('09_模拟软件/CARLA/启动灯组复核.cmd')
    (tmp_path / script.parent).mkdir(parents=True)
    shutil.copyfile(HERE / script.name, tmp_path / script)
    (tmp_path / '启动软件.cmd').write_bytes(b'@echo %*\r\n')
    run = subprocess.run([os.environ['COMSPEC'], '/d', '/c', str(script), '--map', 'Town07'],
                         cwd=tmp_path, capture_output=True, timeout=10)
    assert run.returncode == 0 and run.stdout.strip() == b'--carla --live-vision --map Town07'


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows command scripts')
@pytest.mark.parametrize('external', [False, True])
def test_server_shortcuts_respect_runtime_location_without_launching_engine(tmp_path, external):
    sim = tmp_path / '09_模拟软件/CARLA'
    packaged = sim.parent / 'CARLA_0.9.16'
    runtime = tmp_path / '外部 运行包' if external else packaged
    env = os.environ.copy()
    env.pop('RURALAV_CARLA_ROOT', None)
    if external:
        env['RURALAV_CARLA_ROOT'] = str(runtime)
    venv.EnvBuilder(with_pip=False).create(runtime / 'venv')
    for folder, target in ((sim, 'start_simulation.py'), (packaged, 'traffic/start.py')):
        folder.mkdir(parents=True, exist_ok=True)
        shortcut = folder / '启动仿真车端.cmd'
        shutil.copyfile(HERE.parent / folder.name / shortcut.name, shortcut)
        entry = sim / target
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text('import os, sys\nfrom pathlib import Path\n'
                         'assert Path(sys.prefix) == Path(os.environ["RURALAV_CARLA_ROOT"]).resolve() / "venv"\n'
                         'print(*sys.argv[1:])\n', encoding='utf-8')
        run = subprocess.run([os.environ['COMSPEC'], '/d', '/c', str(shortcut.relative_to(tmp_path)), '--offscreen'],
                             cwd=tmp_path, env=env, input=b'\n', capture_output=True, timeout=10)
        assert run.returncode == 0 and run.stdout.strip().endswith(b'--offscreen'), run.stderr
