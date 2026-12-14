"""Offline acceptance tests for the optional, manual-output entry smoke test."""
from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from traffic import smoke_start as smoke


def frame(i, *, mode='full', **changes):
    return {'event': 'frame', 'wall': 100. + i, 'playing': True, 'matched': True, 'usable': True,
            'shape': [480, 640, 3], 'sha256': f'digest-{i % 5}', 'frame': 10+i,
            'engaged': False, 'checked': False, 'failed': 0, 'latency_ms': 108., 'status_frame': 120+i, **changes}


def actor(kind, aid, distance, speed):
    return {'kind': kind, 'id': aid, 'alive': True, 'distance_m': distance, 'speed_mps': speed}


def passing_case(mode='full', seconds=10):
    states = [{'mode': 'CARLA', 'gear': 'N', 'speed_kmh': 0., 'collision_count': 0, 'backend_ok': True,
               'local_lane': mode == 'lane', 'route_enabled': mode == 'full', 'frame_sequence': 10+i}
              for i in range(3)]
    session = [dict(event='ready', state=states[0]),
               *[dict(event='state', wall=100.+i, state=states[1 if i < 5 else 2]) for i in range(11)]]
    samples = []
    for index in range(11):
        rows = [actor('vehicle', i, index*1., 4.) for i in range(16)]
        rows += [actor('walker', i+20, index*.4, 1.3) for i in range(24)]
        samples.append(dict(event='traffic', wall=100.+index, sample={'actors': rows}))
    session += samples
    session += [dict(event='removed', unresolved=[]), *
                [dict(event='launch', name=name) for name in ('CARLA', '车载服务端', '识别客户端')], *
                [dict(event='stopped', name=name, code=0) for name in ('识别客户端', '车载服务端', 'CARLA')]]
    gui = [dict(event='start')]
    gui += [frame(i, mode=mode) for i in range(11)]
    gui += [dict(event='status', checked=False, engaged=False, failed=0) for _ in range(3)]
    gui += [dict(event='close', errors=[]), dict(event='exit', code=0)]
    return gui, session, ['AT+STA']*8


def test_both_modes_can_pass_without_automatic_output():
    for mode in ('full', 'lane'):
        gui, session, commands = passing_case(mode)
        result = smoke.evaluate(gui, session, commands, seconds=10, mode=mode, ports={}, exit_code=0)
        assert result['passed'], result
        assert result['frames'] == 11 and result['distinct_rgb'] == 5
        assert result['traffic']['vehicle']['moving'] == 16
        assert result['traffic']['walker']['moving'] == 24


def test_parser_supports_each_entry_and_requires_sustained_observation():
    with pytest.raises(SystemExit) as result:
        smoke.main(['--help'])
    assert result.value.code == 0
    with pytest.raises(SystemExit):
        smoke.main(['--seconds', '9'])


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows command scripts')
@pytest.mark.parametrize(('entry', 'arguments', 'target', 'expected'), [
    ('启动实时画面.cmd', [], '01_软件/rural_av_sim/main.py', ['live', '0']),
    ('启动实时画面.cmd', ['1', '--speed', '15'], '01_软件/rural_av_sim/main.py', ['live', '1', '--speed', '15']),
    ('启动软件.cmd', ['--fast', '录像 1.mp4'], 'launch.py', ['--fast', '录像 1.mp4']),
    ('01_软件/运行全部实验.cmd', [], 'launch.py', ['--reproduce']),
])
def test_daily_scripts_resolve_python_entry_and_forward_arguments(tmp_path, entry, arguments, target, expected):
    # Run real CMD files in a separate project with a recorder in place of the application.
    script = tmp_path / entry
    script.parent.mkdir(parents=True, exist_ok=True)
    assert (smoke.start.PROJECT / entry).is_file()
    shutil.copyfile(smoke.start.PROJECT / entry, script)
    result = tmp_path / 'args.json'
    recorder = tmp_path / target
    recorder.parent.mkdir(parents=True, exist_ok=True)
    recorder.write_text('import os, json, sys, pathlib\n'
                        'pathlib.Path(os.environ["ENTRY_RESULT"]).write_text(json.dumps(sys.argv[1:]))\n')
    env = dict(os.environ, PYTHON_HOME=str(Path(sys.executable).parent), ENTRY_RESULT=str(result))
    run = subprocess.run([os.environ['COMSPEC'], '/d', '/c', str(script), *arguments],
                         cwd=tmp_path.parent, env=env, input=b'\n', capture_output=True, timeout=10)
    deadline = time.monotonic() + 3.
    while not result.exists() and time.monotonic() < deadline:
        time.sleep(.03)  # The offline GUI uses asynchronous pythonw.exe.
    assert result.exists(), (run.stdout, run.stderr)
    assert json.loads(result.read_text()) == expected


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows command scripts')
def test_simulator_entry_resolves_the_organized_runtime_and_passes_map(tmp_path):
    for entry in ('启动模拟车辆.cmd', '09_模拟软件/CARLA_0.9.16/启动仿真车端.cmd'):
        script = tmp_path / entry
        script.parent.mkdir(parents=True, exist_ok=True)
        assert (smoke.start.PROJECT / entry).is_file()
        shutil.copyfile(smoke.start.PROJECT / entry, script)
    recorder = tmp_path / 'CARLA' / 'traffic' / 'start.py'
    recorder.parent.mkdir(parents=True)
    recorder.write_text('import sys, json; print(json.dumps(sys.argv[1:]))')
    run = subprocess.run([os.environ['COMSPEC'], '/d', '/c', str(tmp_path / '启动模拟车辆.cmd'),
                          '--local-lane', '--map', 'Town07'], cwd=tmp_path.parent, input=b'\n',
                         capture_output=True, timeout=12)
    args = smoke.start.parse_args(json.loads(run.stdout.decode('utf-8')))
    assert args.carla_map == 'Town07' and args.local_lane and args.with_client and args.offscreen


@pytest.mark.parametrize('mode', ['full', 'lane'])
def test_smoke_launches_the_same_camera_entry_in_both_modes(monkeypatch, tmp_path, mode):
    # Stop at the OS boundary, before any simulator, hardware or network access.
    if sys.platform != 'win32':
        pytest.skip('Windows command scripts')
    monkeypatch.setattr(smoke, 'occupied', lambda: {})
    class StopBeforeLaunch(Exception):
        pass

    def capture(command, **kwargs):
        assert command[3] == '启动模拟车辆.cmd'
        assert (kwargs['cwd'] / command[3]).is_file()
        args = smoke.start.parse_args(command[4:])
        assert args.local_lane is (mode == 'lane')
        assert args.no_browser and args.with_client
        raise StopBeforeLaunch

    monkeypatch.setattr(subprocess, 'Popen', capture)
    with pytest.raises(StopBeforeLaunch):
        smoke.run_entry(mode, tmp_path / mode, 10)


def test_no_gui_rgb_or_limited_camera_time_fails():
    gui, session, commands = passing_case()
    gui[:] = [g for g in gui if g['event'] != 'frame']
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full', ports={}, exit_code=0)
    assert not result['passed'] and any('camera frames' in p for p in result['problems'])
    gui, session, commands = passing_case()
    gui[:] = [g for g in gui if g['event'] != 'frame' or g['wall'] < 104]
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full', ports={}, exit_code=0)
    assert not result['passed']


@pytest.mark.parametrize('change', [
    {'engaged': True}, {'checked': True}, {'matched': False}, {'usable': False},
    {'shape': [20, 30, 3]}, {'sha256': None}, {'playing': False}, {'latency_ms': 750.}, {'latency_ms': None},
])
def test_gui_health_and_inactive_controls_are_required(change):
    gui, session, commands = passing_case()
    gui[1].update(change)
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full', ports={}, exit_code=0)
    assert not result['passed']


def test_any_driving_command_fails_the_manual_only_invariant():
    gui, session, commands = passing_case()
    commands.append('AT+C200')
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full', ports={}, exit_code=0)
    assert not result['passed']


def test_background_actors_must_move_in_each_category():
    gui, session, commands = passing_case()
    for record in session:
        if record['event'] != 'traffic':
            continue
        for a in record['sample']['actors']:
            a['distance_m'] = 0.
            a['speed_mps'] = 0.
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full', ports={}, exit_code=0)
    assert not result['passed']
    assert result['traffic']['vehicle']['moving'] == result['traffic']['walker']['moving'] == 0


@pytest.mark.parametrize('field,value', [('gear', 'D'), ('speed_kmh', 1.), ('collision_count', 1),
                                         ('backend_ok', False), ('frame_sequence', 10),
                                         ('local_lane', True), ('route_enabled', False)])
def test_service_mode_health_neutral_and_frame_motion_are_required(field, value):
    gui, session, commands = passing_case('full')
    for row in session:
        if row['event'] in ('ready', 'state'):
            row['state'][field] = value
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full', ports={}, exit_code=0)
    assert not result['passed']


def test_all_actors_processes_ports_and_cleanup_must_be_proven():
    gui, session, commands = passing_case()
    session[:] = [row for row in session if row['event'] != 'removed']
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full',
                            ports={'tcp/18080': [10]}, exit_code=1)
    assert not result['passed'] and result['remaining_ports']
    gui, session, commands = passing_case()
    traffic = next(row for row in session if row['event'] == 'traffic')
    traffic['sample']['actors'] = traffic['sample']['actors'][:-1]
    result = smoke.evaluate(gui, session, commands, seconds=10, mode='full', ports={}, exit_code=0)
    assert not result['passed']


def test_process_name_is_separate_from_event_name(tmp_path):
    path = tmp_path / 'session.jsonl'
    with path.open('w', encoding='utf-8') as stream:
        smoke.event(stream, 'launch', name='CARLA')
    record, = smoke.read_events(path)
    assert (record['event'], record['name']) == ('launch', 'CARLA')


def test_event_reader_rejects_truncated_json(tmp_path):
    target = tmp_path / 'partial.jsonl'
    target.write_bytes(b'{"event":"start"')
    with pytest.raises(ValueError):
        smoke.read_events(target)
