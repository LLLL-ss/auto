"""Exercise daily traffic-launch lifecycle without CARLA or a GUI."""
from __future__ import annotations

from pathlib import Path
import json
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import traffic.start as launcher


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now


class Process:
    def __init__(self, name, events, returncode=None):
        self.name, self.events, self.returncode = name, events, returncode

    def poll(self):
        return self.returncode


class Traffic:
    def __init__(self, events, *, error=None):
        self.events, self.error, self.samples = events, error, 0

    def next_snapshot(self):
        self.sleep(.1)
        return object()

    def next_sample(self):
        return self.sample(self.next_snapshot())

    def sample(self, snapshot):
        assert snapshot is not None
        self.events.append('sample')
        if self.error:
            raise self.error
        self.samples += 1
        return {'frame': self.samples + 1, 'sim_s': float(self.samples), 'actors': [], 'warnings': []}

    def close_and_verify(self):
        self.events.append('traffic-close')
        return []


class Runtime:
    def __init__(self, *, mode=False, stream=True, server_exit=None, client_exit_after=3,
                 client_exit_code=0, traffic_error=None):
        self.events = []
        self.root = HERE.parent / 'CARLA_0.9.16'
        self.clock_obj = Clock()
        self.clock = self.clock_obj
        self.args_seen = None
        self.stream_ready, self.server_exit = stream, server_exit
        self.client_exit_after, self.client_exit_code = client_exit_after, client_exit_code
        self.traffic_error, self.mode = traffic_error, mode
        self.sleeps = 0
        self.processes = []
        self.traffic = None
        self.job = None
        self.outputs = []

    def output(self, value):
        self.outputs.append(value)

    def preflight(self):
        self.events.append('preflight')
        return Path('fake-engine.exe')

    def start_engine(self, executable, args, env):
        self.args_seen = args
        self.events.append('start-CARLA')
        proc = Process('CARLA', self.events)
        self.processes.append(proc)
        return proc

    def start_server(self, args, env):
        self.events.append('start-server')
        proc = Process('server', self.events, self.server_exit)
        self.processes.append(proc)
        return proc

    def stream(self):
        return self.stream_ready, 'ready' if self.stream_ready else ''

    def state(self):
        self.events.append('state')
        return {'mode': 'CARLA', 'gear': 'N', 'backend_ok': True, 'local_lane': self.mode,
                'frame_sequence': self.sleeps + 1, 'speed_kmh': 0.,
                'route_enabled': not self.mode, 'route_available': not self.mode,
                'route_error': '', 'watchdog_fired': False, 'watchdog_count': 0, 'collision_count': 0}

    def connect_carla(self):
        self.events.append('connect-local-CARLA')
        client = SimpleNamespace(get_available_maps=lambda: [
            '/Game/Carla/Maps/Town10HD_Opt', '/Game/Carla/Maps/Town07',
            'Carla/Maps/Town07_Opt', 'Carla/Maps/Town10HD', '/Game/Carla/Maps/OpenDriveMap',
            'Carla/Maps/Town07', 'Carla/Maps/TestMaps/Empty'])
        return client, object()

    def start_traffic(self, client, world, state, args):
        self.events.append('start-traffic')
        self.traffic = Traffic(self.events, error=self.traffic_error)
        self.traffic.sleep = self.sleep
        self.args_seen = args
        return self.traffic, {'frame': 1, 'sim_s': 0., 'actors': [], 'warnings': [],
                              'vehicles': args.vehicles, 'walkers': args.walkers}

    def open_traffic(self, state, args):
        client, world = self.connect_carla()
        traffic, initial = self.start_traffic(client, world, state, args)
        return traffic, initial, client.get_available_maps()

    def open_dashboard(self):
        self.events.append('open-local-dashboard')

    def start_client(self, args, env):
        self.events.append('start-client')
        proc = Process('client', self.events)
        self.processes.append(proc)
        return proc

    def stop(self, process, *, graceful=False):
        self.events.append('stop-' + process.name + ('-graceful' if graceful else ''))
        if process.returncode is None:
            process.returncode = 0

    def sleep(self, seconds):
        self.clock_obj.now += seconds
        self.sleeps += 1
        client = next((p for p in self.processes if p.name == 'client'), None)
        if client and self.sleeps >= self.client_exit_after:
            client.returncode = self.client_exit_code


class Job:
    def __init__(self, events):
        self.events = events

    def close(self):
        self.events.append('job-close')

    def owns_ports(self, *ports):
        return True


def run(monkeypatch, runtime, argv=()):
    monkeypatch.setattr(launcher, 'ProcessJob', lambda: Job(runtime.events))
    return launcher.main(list(argv), runtime=runtime)


def test_cli_defaults_and_override_values():
    default = launcher.parse_args([])
    assert (default.vehicles, default.walkers, default.seed) == (16, 24, 42)
    assert default.with_client
    assert not launcher.parse_args(['--no-client']).with_client
    assert launcher.parse_args(['--no-client', '--with-client']).with_client
    local = launcher.parse_args(['--vehicles', '3', '--walkers', '4', '--seed', '99', '--local-lane'])
    assert (local.vehicles, local.walkers, local.seed, local.local_lane) == (3, 4, 99, True)
    with pytest.raises(SystemExit) as error:
        launcher.main(['--help'], runtime=Runtime())
    assert error.value.code == 0
    for args in (['--vehicles', '-1'], ['--walkers', '-1']):
        with pytest.raises(SystemExit):
            launcher.parse_args(args)


@pytest.mark.parametrize('local_lane', [False, True])
def test_validates_mode_before_connecting_or_spawning(local_lane):
    full = {'mode': 'CARLA', 'gear': 'N', 'backend_ok': True, 'local_lane': False,
            'route_enabled': True, 'route_available': True}
    launcher.validate_state(full, local_lane=False)
    lane = {'mode': 'CARLA', 'gear': 'N', 'backend_ok': True, 'local_lane': True,
            'route_enabled': False, 'route_available': False}
    launcher.validate_state(lane, local_lane=True)
    with pytest.raises(RuntimeError):
        launcher.validate_state(full if local_lane else lane, local_lane=local_lane)


@pytest.mark.parametrize(('local_lane', 'argv'), [(False, []), (True, ['--local-lane'])])
def test_full_session_starts_only_local_traffic_and_manual_output_then_cleans_up(monkeypatch, local_lane, argv):
    runtime = Runtime(mode=local_lane, client_exit_after=4)
    assert run(monkeypatch, runtime, argv) == 0
    events = runtime.events
    assert events.index('start-CARLA') < events.index('start-server') < events.index('state')
    assert events.index('state') < events.index('connect-local-CARLA') < events.index('start-traffic')
    assert events.index('start-traffic') < events.index('start-client')
    assert 'traffic-close' in events and events.index('traffic-close') < events.index('stop-client')
    assert events.index('stop-client') < events.index('stop-server-graceful') < events.index('stop-CARLA')
    assert events.index('job-close') > events.index('stop-CARLA')
    assert runtime.args_seen.local_lane is local_lane
    assert runtime.args_seen.vehicles == 16 and runtime.args_seen.walkers == 24
    assert any('手动点击' in text for text in runtime.outputs)


@pytest.mark.parametrize('kind', ['vehicles', 'walkers'])
def test_missing_traffic_is_reported_and_released_before_launch(monkeypatch, kind):
    runtime = Runtime()
    start = runtime.start_traffic

    def partial(*args):
        traffic, report = start(*args)
        report[kind] -= 1
        return traffic, report

    runtime.start_traffic = partial
    assert run(monkeypatch, runtime) == 1
    assert 'traffic-close' in runtime.events and 'start-client' not in runtime.events


def test_standalone_0916_starts_background_without_starting_client(monkeypatch):
    runtime = Runtime(traffic_error=KeyboardInterrupt())
    assert run(monkeypatch, runtime, ['--no-client']) == 0
    assert 'start-traffic' in runtime.events and 'start-client' not in runtime.events
    assert 'traffic-close' in runtime.events


def test_unready_camera_aborts_before_traffic_and_cleans_simulator(monkeypatch):
    runtime = Runtime(stream=False, server_exit=2)
    assert run(monkeypatch, runtime) == 1
    assert 'start-traffic' not in runtime.events and 'start-client' not in runtime.events
    assert 'stop-server-graceful' in runtime.events and 'stop-CARLA' in runtime.events
    assert runtime.events[-1] == 'job-close'


def test_wait_for_two_stationary_frames_after_ego_spawn(monkeypatch):
    runtime = Runtime(client_exit_after=7)
    state = runtime.state
    runtime.state = lambda: dict(state(), speed_kmh=.86 if runtime.sleeps == 0 else 0.)
    assert run(monkeypatch, runtime) == 0
    assert runtime.events[:runtime.events.index('start-traffic')].count('state') == 3


@pytest.mark.parametrize('change', [dict(speed_kmh=.86), dict(frame_sequence=1)])
def test_never_start_with_moving_ego_or_stale_camera(monkeypatch, change):
    runtime = Runtime()
    state = runtime.state
    runtime.state = lambda: dict(state(), **change)
    assert run(monkeypatch, runtime) == 1
    assert 'start-traffic' not in runtime.events


def test_wrong_or_unsafe_owned_service_aborts_before_spawning_traffic(monkeypatch):
    runtime = Runtime()
    runtime.state = lambda: {'mode': 'CARLA', 'gear': 'N', 'backend_ok': True, 'local_lane': False,
                             'route_enabled': True, 'route_available': True,
                             'collision_count': 1}
    assert run(monkeypatch, runtime) == 1
    assert 'start-traffic' not in runtime.events
    assert 'stop-server-graceful' in runtime.events and 'stop-CARLA' in runtime.events


def test_sampling_failure_still_stops_all_processes(monkeypatch):
    runtime = Runtime(traffic_error=RuntimeError('snapshot unavailable'), client_exit_after=100)
    assert run(monkeypatch, runtime) == 1
    assert 'traffic-close' in runtime.events
    assert runtime.events.index('traffic-close') < runtime.events.index('stop-server-graceful')
    assert runtime.events.index('stop-server-graceful') < runtime.events.index('stop-CARLA')
    assert runtime.events[-1] == 'job-close'


def test_client_launch_failure_cleans_background_before_server_and_engine(monkeypatch):
    runtime = Runtime()
    def failure(args, env):
        runtime.events.append('start-client')
        raise OSError('GUI unavailable')
    runtime.start_client = failure
    assert run(monkeypatch, runtime) == 1
    assert 'traffic-close' in runtime.events
    assert runtime.events.index('traffic-close') < runtime.events.index('stop-server-graceful')
    assert runtime.events[-1] == 'job-close'


def test_unexpected_client_exit_also_releases_session(monkeypatch):
    runtime = Runtime(client_exit_after=2, client_exit_code=7)
    assert run(monkeypatch, runtime) == 1
    assert runtime.events.index('traffic-close') < runtime.events.index('stop-server-graceful')
    assert runtime.events[-1] == 'job-close'


def test_server_arguments_are_local_and_correct(monkeypatch):
    runtime = launcher.Runtime(root=HERE.parent / 'CARLA_0.9.16')
    runtime.job = Job([])
    seen = {}
    runtime._spawn = lambda command, **kwargs: seen.update(command=command, kwargs=kwargs) or 'server'
    args = launcher.parse_args(['--local-lane', '--capture'])
    assert runtime.start_server(args, {}) == 'server'
    command = seen['command']
    assert command[0].endswith('python.exe') and command[1:3] == ['run.py', '--carla']
    assert '--carla-local-lane' in command
    assert '--carla-capture-dir' in command
    assert '--port' in command and '28002' in command and '18080' in command
    assert '--com' not in command and '--baud' not in command


def test_selected_map_drives_server_and_only_default_town_uses_point_83():
    runtime = launcher.Runtime()
    runtime._spawn = lambda command, **kwargs: command
    for name, index in [('Town07', None), ('Town02_Opt', None), ('Town10HD_Opt', '83')]:
        command = runtime.start_server(launcher.parse_args(['--map', name]), {})
        assert command[command.index('--carla-map')+1] == name
        if index is None:
            assert '--carla-spawn-index' not in command
        else:
            assert command[command.index('--carla-spawn-index')+1] == index
    args = launcher.parse_args(['--map', 'Town07', '--carla-spawn-index', '0'])
    command = runtime.start_server(args, {})
    assert command[command.index('--carla-spawn-index')+1] == '0'
    with pytest.raises(SystemExit):
        launcher.parse_args(['--map', '../Town07'])


@pytest.mark.parametrize('outcome', ['success', 'unavailable', 'rollback'])
def test_qt_switch_keeps_window_and_replaces_simulator_camera_and_traffic(monkeypatch, outcome):
    runtime = Runtime(client_exit_after=30)
    maps, seen = [], []
    start_client, start_server = runtime.start_client, runtime.start_server
    target = 'Town12' if outcome == 'unavailable' else 'Town07'

    def server(args, env):
        runtime.mode = args.local_lane
        maps.append((args.carla_map, args.local_lane))
        runtime.server_exit = 1 if outcome == 'rollback' and args.carla_map == 'Town07' else None
        return start_server(args, env)

    def client(args, env):
        folder = Path(env['RURALAV_CARLA_SESSION'])
        runtime.folder = folder
        seen.append(json.loads((folder / 'state.json').read_text(encoding='utf-8')))
        (folder / 'request.json').write_text(json.dumps(
            dict(id='test1', map_name=target, local_lane=True)), encoding='utf-8')
        return start_client(args, env)

    def sample(self, snapshot):
        seen.append(json.loads((runtime.folder / 'state.json').read_text(encoding='utf-8')))
        return {'frame': 1}

    runtime.start_client, runtime.start_server = client, server
    monkeypatch.setattr(Traffic, 'sample', sample)
    assert run(monkeypatch, runtime) == 0
    assert seen[0]['maps'] == ['Town07', 'Town07_Opt', 'Town10HD', 'Town10HD_Opt']
    assert seen[0]['map_name'] == 'Town10HD_Opt'
    assert seen[-1]['id'] == 'test1' and seen[-1]['ready']
    assert bool(seen[-1]['error']) == (outcome != 'success')
    assert seen[-1]['map_name'] == ('Town07' if outcome == 'success' else 'Town10HD_Opt')
    assert seen[-1]['local_lane'] == (outcome == 'success')
    expected = [('Town10HD_Opt', False)]
    if outcome != 'unavailable':
        expected.append(('Town07', True))
    if outcome == 'rollback':
        expected.append(('Town10HD_Opt', False))
    assert maps == expected
    assert runtime.events.count('start-client') == 1
    assert runtime.events.count('start-CARLA') == runtime.events.count('stop-CARLA') == len(expected)
    if len(expected) > 1:
        assert runtime.events.index('traffic-close') < runtime.events.index('stop-CARLA')
        assert runtime.events.index('stop-CARLA') < runtime.events.index('start-CARLA', 2)
    assert runtime.events.count('traffic-close') == runtime.events.count('start-traffic')
    assert runtime.events.count('stop-server-graceful') == len(expected)
    assert not runtime.folder.exists()


def test_map_with_limited_sidewalks_still_opens_and_reports_shortfall(monkeypatch):
    runtime = Runtime(client_exit_after=6)
    start = runtime.start_traffic

    def sparse(*args):
        traffic, report = start(*args)
        report.update(walkers=0, warnings=['No sidewalks'])
        return traffic, report

    runtime.start_traffic = sparse
    assert run(monkeypatch, runtime, ['--map', 'Town07']) == 0
    assert 'start-client' in runtime.events
    assert 'No sidewalks' in runtime.outputs


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows job object')
def test_job_recognises_its_listener_and_reaps_real_child_on_close():
    # This is a disposable local TCP listener with no simulator or vehicle client.
    code = ("import socket, time; s=socket.socket(); s.bind(('127.0.0.1',0)); "
            "s.listen(); print(s.getsockname()[1], flush=True); time.sleep(10)")
    job = launcher.ProcessJob()
    process = subprocess.Popen([sys.executable, '-B', '-c', code], stdout=subprocess.PIPE,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        job.attach(process)
        port = int(process.stdout.readline())
        assert job.owns_ports(port)
        with socket.socket() as unrelated:
            unrelated.bind(('127.0.0.1', 0))
            unrelated.listen()
            with pytest.raises(RuntimeError):
                job.owns_ports(unrelated.getsockname()[1])
            job.close()
            process.wait(timeout=3.)
            assert unrelated.getsockname()[1] > 0
    finally:
        job.close()
        launcher.sim.stop_process(process)
        process.stdout.close()


@pytest.mark.parametrize('local_lane', [True, False])
def test_qt_arguments_use_only_the_simulator_and_require_manual_engagement(local_lane):
    runtime = launcher.Runtime()
    runtime._spawn = lambda command, **kwargs: command
    command = runtime.start_client(launcher.parse_args(['--local-lane'] if local_lane else []), {})
    assert command[2:4] == ['live', 'http://127.0.0.1:18080/video']
    expected = ([] if local_lane else ['--speed', '10']) + [
        '--no-record', '--connect-vehicle', '--autoplay', '--config']
    assert command[4:-1] == expected
    assert Path(command[-1]) == HERE / ('client_vision.yaml' if local_lane else 'client_carla.yaml')


def test_cleanup_continues_on_bad_background_exit(monkeypatch):
    runtime = Runtime()
    def failure(self):
        self.events.append('traffic-close')
        raise RuntimeError('missing actor')
    monkeypatch.setattr(Traffic, 'close_and_verify', failure)
    run(monkeypatch, runtime)
    assert runtime.events[-4:] == ['stop-client', 'stop-server-graceful', 'stop-CARLA', 'job-close']


def test_keyboard_interrupt_releases_processes(monkeypatch):
    runtime = Runtime(traffic_error=KeyboardInterrupt(), client_exit_after=100)
    assert run(monkeypatch, runtime) == 0
    assert runtime.events[-5:] == ['traffic-close', 'stop-client', 'stop-server-graceful', 'stop-CARLA', 'job-close']


def test_timeout_reaps_simulation_without_other_sessions(monkeypatch):
    runtime = Runtime(stream=False)
    assert run(monkeypatch, runtime) == 1
    assert runtime.clock() == 90.
    assert runtime.events[-3:] == ['stop-server-graceful', 'stop-CARLA', 'job-close']
    assert 'connect-local-CARLA' not in runtime.events


def test_port_conflict_cannot_start_a_server_or_stop_other_processes(monkeypatch):
    runtime = Runtime()
    def foreign(self, *ports):
        raise RuntimeError('foreign listener')
    monkeypatch.setattr(Job, 'owns_ports', foreign)
    assert run(monkeypatch, runtime) == 1
    assert runtime.events == ['preflight', 'start-CARLA', 'stop-CARLA', 'job-close']


@pytest.mark.parametrize('mode, actor_count', [('Town01', 1), ('Town10HD_Opt', 0), ('Town10HD_Opt', 2)])
def test_traffic_refuses_other_map_and_ambiguous_ego(mode, actor_count):
    runtime = launcher.Runtime()
    actor = SimpleNamespace(attributes={'role_name': 'ruralav_ego'}, id=12)
    world = SimpleNamespace(get_map=lambda: SimpleNamespace(name='/Game/' + mode),
                            get_actors=lambda: SimpleNamespace(filter=lambda query: [actor] * actor_count))
    with pytest.raises(RuntimeError):
        runtime.start_traffic(object(), world, {'map_name': mode}, launcher.parse_args([]))


def test_engine_opens_the_requested_map_directly():
    runtime = launcher.Runtime()
    runtime._spawn = lambda command, **kwargs: command
    command = runtime.start_engine(Path('CarlaUE4-Win64-Shipping.exe'), launcher.parse_args(['--map','Town06']), {})
    assert command[1] == '/Game/Carla/Maps/Town06'


class NativeTraffic:
    def next_snapshot(self):
        return 102

    def sample(self, snapshot):
        return dict(frame=snapshot)

    def close_and_verify(self):
        return [7]


def open_test_scene(fail):
    if fail:
        raise RuntimeError('camera mismatch')
    return NativeTraffic(), {'frame': 101}, ['Town01']


def test_each_scene_releases_its_native_traffic_process():
    job = launcher.ProcessJob()
    try:
        for _ in range(2):
            worker, initial, maps = launcher.TrafficProcess.open(job, open_test_scene, False)
            assert initial == {'frame': 101} and maps == ['Town01']
            assert worker.next_sample() == {'frame': 102}
            assert worker.close_and_verify() == [7]
            assert not worker.process.is_alive()
        with pytest.raises(RuntimeError, match='camera mismatch'):
            launcher.TrafficProcess.open(job, open_test_scene, True)
    finally:
        job.close()


def test_interrupted_tick_does_not_hide_cleanup_result():
    job = launcher.ProcessJob()
    try:
        worker, _, _ = launcher.TrafficProcess.open(job, open_test_scene, False)
        worker.pipe.send('tick')  # Interrupt before the sample is consumed.
        assert worker.close_and_verify() == [7]
        assert not worker.process.is_alive()
    finally:
        job.close()


@pytest.mark.parametrize('reply', ['error', 'sample', 'ready'])
def test_cleanup_still_rejects_failure_or_second_unexpected_reply(reply):
    replies = iter([('sample', {}), (reply, 'unexpected'), ('closed', [])])
    worker = launcher.TrafficProcess()
    worker.pipe = SimpleNamespace(poll=lambda timeout: True, recv=lambda: next(replies))
    with pytest.raises(RuntimeError, match='unexpected'):
        worker._receive('closed', 1.)


def test_cleanup_requires_confirmation_within_original_deadline(monkeypatch):
    from traffic import scene_process

    clock = Clock()
    waits = []

    def poll(timeout):
        waits.append(timeout)
        clock.now += .75
        return len(waits) == 1

    monkeypatch.setattr(scene_process, 'time', SimpleNamespace(monotonic=clock))
    worker = launcher.TrafficProcess()
    worker.pipe = SimpleNamespace(poll=poll, recv=lambda: ('sample', {}))
    with pytest.raises(TimeoutError, match='closed'):
        worker._receive('closed', 1.)
    assert waits == [1., .25]

