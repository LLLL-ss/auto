"""Offline fixtures for gui_run + paint traces, no simulator or client imports."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'audit_capture.py'


@pytest.fixture
def capture(tmp_path):
    # Startup has a vertical speed spike. After engagement the vehicle turns
    # through a right angle, covering 6 + 8 m despite the route counter reset.
    return dict(
        telemetry=[dict(wall_time=i + 100, frame=1000 + i, speed_kmh=v, x_m=x, y_m=y,
                        on_road=True, collision_count=0, route_progress_pct=p)
                   for i, (v, x, y, p) in enumerate([(60, 0, 0, 0), (0, 0, 0, 0), (24, 6, 0, 99),
                                                      (30, 6, 8, 0), (0, 6, 8, 0)])],
        records=[dict(wall=t, engaged=t >= 101, playing=t >= 101, usable=True, connection='online')
                 for t in [100, 101, 102, 103]],
        frames=[dict(wall=t, frame=i, engaged=t >= 101, playing=t >= 101, proc_ms=35,
                     latency_ms=120 if t >= 101 else 8000, analysis_fps=100)
                for i, t in enumerate([100, 101, 102, 103])],
        paints=[dict(t=101 + i / 2, seq=2 * i + 1, delay=10 + i) for i in range(5)],
        shown=[dict(t=101 + i / 4, seq=i + 1, frame=1 + i // 4) for i in range(9)],
    )


def run_audit(tmp_path, capture, *args, directory=False):
    gui = tmp_path / 'gui'
    gui.mkdir(exist_ok=True)
    csv_path = tmp_path / 'telemetry.csv'
    for name, rows in capture.items():
        if name == 'telemetry':
            with csv_path.open('w', encoding='utf-8-sig', newline='') as out:
                writer = csv.DictWriter(out, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        else:
            (gui / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    result = subprocess.run([sys.executable, '-B', '-X', 'utf8', SCRIPT, tmp_path if directory else csv_path,
                             gui, *args], capture_output=True, encoding='utf-8')
    assert result.stdout, result.stderr
    report = json.loads(result.stdout)
    assert result.returncode == (0 if report['ok'] else 1)
    assert report['ok'] == (not report['problems'])
    return report


def test_counts_unique_paints_and_analysis_in_the_engaged_window(tmp_path, capture):
    report = run_audit(tmp_path, capture, directory=True)
    assert report['ok'], report
    assert report['window']['seconds'] == 2
    assert report['distance_m'] == 14 and report['max_kmh'] == 30
    assert report['display']['unique'] == 5 and report['display']['fps'] == 2
    assert report['display']['frame_ms']['p95'] == 500
    assert report['display']['latency_ms']['p50'] == 12
    assert report['analysis']['fps'] == 1
    assert report['analysis']['latency_ms']['max'] == 120
    assert report['analysis']['proc_ms']['p95'] == 35


def test_subwindow_does_not_hide_collision_or_off_road_after_output_stops(tmp_path, capture):
    capture['telemetry'][-1].update(collision_count=1, on_road=False)
    report = run_audit(tmp_path, capture, '--start-s', '0', '--end-s', '1')
    assert report['window']['seconds'] == 1
    assert report['distance_m'] == 6 and report['max_kmh'] == 24
    assert {'collision', 'off_road'} <= set(report['problems'])
    assert report['collision_count'] == report['off_road_samples'] == 1


def test_gui_collision_latch_counts_even_if_csv_ends_early(tmp_path, capture):
    capture['records'][0]['collision_hits'] = None  # connection not ready yet
    capture['records'][-1].update(collision_latched=True, collision_hits=1, engaged=False)
    report = run_audit(tmp_path, capture)
    assert 'collision' in report['problems']
    assert report['collision_count'] == 1 and report['max_kmh'] == 24


def test_late_analysis_after_gui_teardown_is_outside_drive(tmp_path, capture):
    capture['frames'].append(dict(frame=4, wall=103.5, engaged=None, playing=True))
    report = run_audit(tmp_path, capture)
    assert report['ok'] and report['analysis']['unique'] == 3


def test_spawn_speed_and_preview_fps_cannot_pass_as_driving(tmp_path, capture):
    for row in capture['telemetry'][1:]:
        row.update(speed_kmh=0, x_m=0, y_m=0)
    report = run_audit(tmp_path, capture)
    assert 'no_motion' in report['problems']
    assert report['max_kmh'] == report['distance_m'] == 0


def test_distance_threshold_is_applied_to_actual_path(tmp_path, capture):
    report = run_audit(tmp_path, capture, '--min-distance-m', '15')
    assert 'low_progress' in report['problems']


@pytest.mark.parametrize('name,key,metric', [('paints', 'seq', 'display'), ('frames', 'frame', 'analysis')])
def test_duplicate_id_does_not_inflate_rate(tmp_path, capture, name, key, metric):
    capture[name][-2][key] = capture[name][-3][key]
    report = run_audit(tmp_path, capture)
    assert not report['ok']
    assert report[metric]['duplicates'] == 1
    assert report[metric]['fps'] == (1.5 if metric == 'display' else .5)


def test_only_one_unique_paint_has_no_measurable_fps(tmp_path, capture):
    for row in capture['paints']:
        row['seq'] = 1
    report = run_audit(tmp_path, capture)
    assert not report['ok']
    assert report['display'] == dict(unique=1, duplicates=4, fps=None)


def test_logging_gap_rejects_incomplete_window_even_with_enough_unique_paints(tmp_path, capture):
    capture['paints'] = capture['paints'][:2] + capture['paints'][-1:]
    report = run_audit(tmp_path, capture, '--max-gap-s', '1')
    assert report['problems'] == ['paints_gap']


@pytest.mark.parametrize('name', ['telemetry', 'frames', 'records', 'paints', 'shown'])
def test_missing_evidence_never_passes(tmp_path, capture, name):
    del capture[name]
    report = run_audit(tmp_path, capture)
    assert name in str(report['problems'])


@pytest.mark.parametrize('case', ['empty', 'never_engaged', 'disconnect', 'wrong_run', 'mismatched_times',
                                 'bad_number', 'malformed', 'reversed_time', 'unmatched_paint', 'gap',
                                 'reordered_shown', 'bad_control_flag', 'dry_run', 'nonfinite_delay'])
def test_invalid_or_incomplete_data_is_not_a_pass(tmp_path, capture, case):
    if case == 'empty':
        capture['paints'] = []
    elif case == 'never_engaged':
        for row in capture['records']:
            row['engaged'] = False
    elif case == 'disconnect':
        capture['records'][2]['usable'] = False
    elif case == 'wrong_run':
        (tmp_path / 'gui').mkdir()
        (tmp_path / 'gui/scene.json').write_text('{"rgb": "wrong"}')
    elif case == 'mismatched_times':
        for row in capture['telemetry']:
            row['wall_time'] += 1000
    elif case == 'bad_number':
        capture['telemetry'][2]['x_m'] = 'nan'
    elif case == 'malformed':
        capture['frames'][-1] = {'wall': 103}
    elif case == 'reversed_time':
        capture['shown'][-1]['t'] = 102
    elif case == 'unmatched_paint':
        capture['paints'][-1]['seq'] = 555
    elif case == 'gap':
        capture['records'][-1]['wall'] += 8
    elif case == 'reordered_shown':
        capture['shown'][1]['seq'] = 22
    elif case == 'bad_control_flag':
        capture['records'][2]['usable'] = 'False'
    elif case == 'dry_run':
        capture['records'][2]['dry_run'] = True
    elif case == 'nonfinite_delay':
        capture['paints'][1]['delay'] = 'Infinity'
    assert not run_audit(tmp_path, capture)['ok']


@pytest.mark.parametrize('args', [('--start-s', '3'), ('--start-s', '1', '--end-s', '1'),
                                  ('--end-s', '4'), ('--min-distance-m', 'nan')])
def test_empty_or_unavailable_interval_fails(tmp_path, capture, args):
    assert not run_audit(tmp_path, capture, *args)['ok']
