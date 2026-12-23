"""Offline replay must show actual visual evidence separately from the scenario fixture."""
import csv
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic.review_video import align, detected, render, review, representative


def session(base, case='moving_lead', run='dyn01'):
    gui = base / ('gui' + run)
    rgb = base / 'rgb' / ('live-' + run)
    gui.mkdir()
    rgb.mkdir(parents=True)
    frames, actors, telemetry = [], [], []
    for i in range(5):
        wall = 1797200000. + .2 * i
        world = 100 + i * 15
        jpeg = rgb / f'{world:010d}.jpg'
        Image.new('RGB', (640, 480), (35 + i * 20, 55, 65)).save(jpeg)
        os.utime(jpeg, (wall, wall))
        frames.append(dict(wall=wall + .18, frame=i, latency_ms=140., gui_ms=10., render_ms=30.,
                           state='WAIT', engaged=True, playing=True, reason='正前方等待',
                           obstacles=[dict(detection_source='detector', detector_box=[50, 50, 150, 150]),
                                      dict(detection_source='tracker', box=[300, 300, 350, 350])]))
        telemetry.append([wall, world, 8., .5, 0, 1.5, .15])
        if case == 'ambient':
            actors.append(dict(wall=wall, frame=world, vehicles=10, walkers=5, moving_vehicles=7, moving_walkers=3))
        else:
            phase = 'crossing' if case == 'crossing' else 'braking'
            actors.append(dict(case=case, wall=wall, frame=world, phase=phase, gap_m=6.,
                               actor_box=[175, 155, 250, 255], actor_speed_kmh=3.5))
    def save(name, data):
        (gui / name).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in data), encoding='utf-8')
    save('frames.jsonl', frames)
    save('ambient.jsonl' if case == 'ambient' else 'interaction.jsonl', actors)
    save('result.json', [dict(run=run, passed=False, scenario=case,
                              metrics=dict(interaction=dict(braking=dict(gui_frame=2))))])
    with (rgb / 'telemetry.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['wall_time', 'frame', 'speed_kmh', 'brake', 'collision_count', 'wheel_deg', 'lateral_m'])
        writer.writerows(telemetry)
    return gui, rgb


@pytest.mark.parametrize('case', ['moving_lead', 'crossing', 'ambient'])
def test_world_vision_and_fixture_streams_remain_distinct(tmp_path, case):
    session(tmp_path, case)
    result, rows = align(tmp_path, 'dyn01')
    assert len(rows) == 5 and not result['passed']
    assert [r['visual']['frame'] for r in rows] == list(range(5))
    assert [int(r['vehicle']['frame']) for r in rows] == [100, 115, 130, 145, 160]
    assert representative(rows, result) == 2
    row = rows[2]
    assert len(detected(row['visual'])) == 1 and row['error'] < .001
    if case == 'ambient':
        assert row['ambient']['moving_vehicles'] == 7 and not row['actor']
    else:
        assert row['actor']['gap_m'] == 6. and not row['ambient']
    output = np.asarray(render(result, row, .5))
    assert output.shape == (720, 1280, 3)
    # Only the real detector box gets an overlay. Tracker and fixture boxes are absent.
    assert output[139, 67, 0] > 200
    assert output[477, 405, 0] < 100
    assert output[281, 236, 0] < 100


def test_unmatched_vision_is_blank_and_telemetry_is_retained(tmp_path):
    gui, rgb = session(tmp_path)
    jpeg = rgb / '0000000130.jpg'
    stamp = jpeg.stat().st_mtime
    os.utime(jpeg, (stamp + 5., stamp + 5.))
    result, rows = align(tmp_path, 'dyn01', start=.3, end=.55)
    assert len(rows) == 1 and not rows[0]['visual'] and rows[0]['error'] is None
    assert rows[0]['actor']['frame'] == 130 and rows[0]['vehicle']['frame'] == '130'
    assert np.asarray(render(result, rows[0], 1.))[139, 67, 0] < 100


def test_encoded_clip_and_index_match_every_input(tmp_path):
    gui, rgb = session(tmp_path, 'crossing')
    summary = review('dyn01', tmp_path)
    assert summary['frames'] == summary['matched'] == 5 and not summary['passed']
    assert summary['representative_rgb'] == 130
    payload = json.loads((gui / 'review.json').read_text(encoding='utf-8'))
    assert [r['rgb'] for r in payload['index']] == [int(p.stem) for p in sorted(rgb.glob('*.jpg'))]
    with Image.open(gui / 'review.png') as preview:
        assert preview.size == (1280, 720)
    cap = cv2.VideoCapture(str(gui / 'review.mp4'), cv2.CAP_FFMPEG)
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(5.)
        for i in range(5):
            ok, image = cap.read()
            assert ok and int(image[550, 520, 2]) == pytest.approx(35 + i * 20, abs=9)
        assert not cap.grab()
    finally:
        cap.release()
    with pytest.raises(FileExistsError):
        review('dyn01', tmp_path)


def test_invalid_inputs_never_create_media(tmp_path):
    gui, _ = session(tmp_path)
    with pytest.raises(ValueError, match='轮号'):
        review('../dyn01', tmp_path)
    with pytest.raises(ValueError, match='起止'):
        review('dyn01', tmp_path, start=3., end=2.)
    (gui / 'frames.jsonl').write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='自动输出'):
        review('dyn01', tmp_path)
    assert not list(gui.glob('review.*'))
