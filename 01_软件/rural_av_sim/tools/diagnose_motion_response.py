"""Save actual LK correspondences and baseline quality around reported turn failures."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.selfcalib.egomotion import egomotion
from ruralav.types import Obstacle

ROOT = PROJECT.parents[1]
OUT = ROOT / '07_整理记录/转向响应与掉线修复'


def baseline_class():
    path = OUT / '修改前_v0.3.1/ruralav/perception/motion.py'
    spec = importlib.util.spec_from_file_location('ruralav.perception._baseline_motion', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VisualMotionTracker


def collect(label, start, end, camera, video, obstacles=()):
    tracker = baseline_class()(load_config(), camera)
    fit = tracker._fit
    arrays, rows = {}, []
    current = {}
    pu, pv = camera.ground_to_image([1e6 * camera.height_m], [0.])

    def capture(a, b, dt):
        arrays[f'a_{current["idx"]}'] = a
        arrays[f'b_{current["idx"]}'] = b
        if len(a) >= tracker.min_inliers:
            mid, flow = (a+b)/2, b-a
            em = egomotion({'n_frames': 1, 'frame': np.zeros(len(a), int),
                            'u': mid[:, 0], 'v': mid[:, 1], 'du': flow[:, 0], 'dv': flow[:, 1]},
                           camera.fx, camera.cx, camera.cy, float(pu[0]), float(pv[0]),
                           min_inliers=tracker.min_inliers, max_sd_omega=.0015, include_roll=True)
            current['raw'] = {k: float(em[k][0]) for k in
                              ['omega', 'q', 'roll', 'sd_omega', 'n_inlier', 'sigma_px', 'gamma', 'delta']}
            current['raw']['rate'] = np.degrees(em['omega'][0])/dt
        return fit(a, b, dt)

    tracker._fit = capture
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    first, last = round(start*fps), round(end*fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    try:
        for idx in range(first, last):
            ok, img = cap.read()
            if not ok:
                raise RuntimeError((str(video), idx))
            current = {'idx': idx}
            obs = [Obstacle(**o) for o in obstacles[idx]] if len(obstacles) > idx else []
            m = tracker.update(img, idx/fps, obs)
            rows.append({'frame': idx, 'time': idx/fps, 'valid': m.valid, 'direction': m.direction,
                         'rate': m.yaw_rate_deg_s, 'angle': m.turn_angle_deg, 'note': m.note,
                         'n': m.n_tracks, 'inliers': m.n_inliers, 'sd': m.sd_rate_deg_s,
                         'raw': current.get('raw')})
            if idx % 32 == 0:
                print(label, idx, m.valid, m.note, flush=True)
            if label == 'reported' and idx in [round(t*fps) for t in [478, 481, 484, 487, 488, 490]]:
                cv2.imencode('.jpg', img)[1].tofile(str(OUT/f'original_{idx}.jpg'))
    finally:
        cap.release()
    arrays['meta'] = json.dumps({'fps': fps, 'video': str(video), 'first': first, 'last': last,
                                 'camera': camera.__dict__}, ensure_ascii=False)
    np.savez_compressed(OUT/f'{label}_tracks.npz', **arrays)
    (OUT/f'{label}_baseline.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(label, 'valid', sum(r['valid'] for r in rows), '/', len(rows), flush=True)
    for sec in range(int(start), int(end)):
        rr = [r for r in rows if sec <= r['time'] < sec+1]
        raw = [r['raw']['rate'] for r in rr if r['raw']]
        print(sec, 'valid', sum(r['valid'] for r in rr), '/', len(rr),
              'raw rate', round(float(np.median(raw)), 2) if raw else None,
              'fail reasons', sorted({r['note'] for r in rr if not r['valid']}), flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    with np.load(ROOT/'07_整理记录/识别优化_12秒/inputs.npz') as data:
        meta = json.loads(str(data['meta']))
        obstacles = json.loads(str(data['obstacles']))
    camera = CameraModel(**meta['camera'])
    video = ROOT/'02_原始数据/行车录像/云E29729_1.mp4'
    collect('reported', 474, 495, camera, video)
    collect('opening', 0, 32, camera, video, obstacles)
