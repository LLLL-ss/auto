import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic import dynamic_run as dr, observe


class Process:
    pid = 123
    returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        self.returncode = 0
        return self.returncode


def log(*args, **kwargs):
    pass


def test_first_complete_sample_not_empty_file(tmp_path, monkeypatch):
    case = dr.DynamicScenario('moving_lead')
    filename = tmp_path/'interaction.jsonl'
    filename.touch()
    chunks = iter(['{"case":"moving_lead",', '"actor_id":13,"frame":101}\n'])
    def sleep(dt):
        with filename.open('a') as stream:
            stream.write(next(chunks))
    monkeypatch.setattr(dr.time, 'sleep', sleep)
    monkeypatch.setattr(dr.runner, 'launch', lambda *args: Process())
    case.prepare(tmp_path, log)
    assert (tmp_path/'traffic_version.json').is_file()
    assert case.latest['actor_id'] == 13
    (tmp_path/'actor_removed.json').write_text('{"actor_id":13,"case":"moving_lead"}')
    case.close(log)
    assert (tmp_path/'remove_actor').exists() and case.actor is None


def test_startup_rejects_dead_child(tmp_path, monkeypatch):
    case = dr.DynamicScenario('crossing')
    proc = Process()
    proc.returncode = 4
    monkeypatch.setattr(dr.runner, 'launch', lambda *args: proc)
    with pytest.raises(RuntimeError, match='exited 4'):
        case.prepare(tmp_path, log)


def test_observer_allows_runner_files_only(tmp_path):
    (tmp_path/'monitor.jsonl').touch()
    (tmp_path/'traffic.log').touch()
    observe.check_output(tmp_path)
    for name in ['ambient.jsonl','interaction.jsonl','remove_actor','actor_removed.json']:
        marker = tmp_path/name
        marker.touch()
        with pytest.raises(RuntimeError):
            observe.check_output(tmp_path)
        marker.unlink()


def test_projection_uses_ego_and_only_one_camera_offset():
    pose = SimpleNamespace(get_inverse_matrix=lambda: [[1,0,0,0],[0,1,0,0],[0,0,1,0]])
    points = [SimpleNamespace(x=11.6,y=0,z=1.35),SimpleNamespace(x=11.6,y=1,z=.35)]
    actor = SimpleNamespace(bounding_box=SimpleNamespace(get_world_vertices=lambda p: points))
    state = SimpleNamespace(get_transform=lambda: pose)
    assert observe.actor_box(actor,state,pose) == [320.,240.,346.85,266.85]


@pytest.mark.parametrize('fault', ['dead','power','gui','traffic','healthy'])
def test_watch_both_streams_even_without_route(tmp_path, monkeypatch, fault):
    case = dr.DynamicScenario('ambient', 1, 1)
    proc = Process()
    case.actor = proc
    case.folder = tmp_path
    case.marker = tmp_path/'ambient.jsonl'
    case.latest = {'frame': 0, 'ego_travel_m': 0.}
    case.offset = 0
    score = []
    clock = [0.]
    def tick(dt=0.):
        clock[0] += dt
        t = clock[0]
        assert t < 100
        if t == 0. or fault != 'gui':
            with (tmp_path/'records.jsonl').open('a') as f:
                f.write(json.dumps(dict(wall=t, t=t, engaged=True, usable=True, playing=True, connection='online'))+'\n')
        if t == 0. or fault != 'traffic':
            with case.marker.open('a') as f:
                f.write(json.dumps(dict(wall=t, frame=round(10*t)+1, ego_travel_m=2*t))+'\n')
        if t > 0. and fault=='dead':
            proc.returncode = 17
    tick()
    def power():
        score.append(clock[0])
        if fault=='power':
            raise RuntimeError('power disconnected')
        return True
    monkeypatch.setattr(dr.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(dr.time, 'sleep', tick)
    monkeypatch.setattr(dr.runner,'check_power',power)
    monkeypatch.setattr(dr.runner,'state',lambda record: dict(speed_kmh=7., lateral_m=.1, brake_at=0.,
        collision_count=0, watchdog_count=0, watchdog_fired=False, route_progress_pct=None))
    monkeypatch.setattr(dr.runner,'safe_state',lambda *args: None)
    if fault == 'healthy':
        case.monitor(tmp_path, (), log)
        assert case.outcome == 'observed' and len(score) >= 2
        assert 30 <= case.latest['ego_travel_m'] <= 60
    else:
        with pytest.raises((RuntimeError, TimeoutError), match={'dead':'exited','power':'power','gui':'GUI','traffic':'traffic'}[fault]):
            case.monitor(tmp_path, (), log)


def test_cleanup_requires_correct_actor(tmp_path):
    case = dr.DynamicScenario('crossing')
    case.actor = Process()
    case.pid = case.actor.pid
    case.folder = tmp_path
    case.latest = {'actor_id': 245}
    (tmp_path/'actor_removed.json').write_text('{"actor_id":46,"case":"crossing"}')
    with pytest.raises(RuntimeError, match='cleanup'):
        case.close(log)


def test_missing_traffic_files_cannot_be_scored(tmp_path):
    case = dr.DynamicScenario('ambient')
    for name in ['frames.jsonl','records.jsonl','ambient.jsonl']:
        (tmp_path/name).write_text('{"engaged":false}')
    (tmp_path/'telemetry.csv').write_text('x_m,y_m\n0,1\n')
    with pytest.raises(ValueError, match='truncated'):
        case.evaluate(tmp_path,tmp_path)
