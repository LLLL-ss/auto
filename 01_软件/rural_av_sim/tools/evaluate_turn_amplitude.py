"""Compare recent heading change with cumulative yaw on the reported video.

Uses the full B0/B2/YOLO/depth pipeline and a frozen pre-change result set.
This verifies implementation/consistency, not physical wheel-angle accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import pickle
import sys
import time

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.export import FrameCSV, SteeringCSV
from ruralav.pipeline import Pipeline
from ruralav.types import VehicleTurn
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS, Renderer
from benchmark_turn_response import fingerprint

RECORD = APP.parents[1] / '07_整理记录/转向幅度优化_v0.9.6_20261108'


class LegacyView:
    """Render the historical definition explicitly, without changing result data."""
    def __init__(self, result):
        self.__dict__.update(result.__dict__)

    @property
    def vehicle_turn(self):
        m = self.motion
        if m.valid and m.direction in ('straight','left','right'):
            value = 0. if m.direction == 'straight' else m.turn_angle_deg
            return VehicleTurn(True, value, m.direction, m.confidence, m.note)
        return VehicleTurn(note=m.note)


def finite_equal(a,b):
    return bool(np.isclose(a,b, equal_nan=True, rtol=0., atol=1e-9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=RECORD/'baseline_results.pkl')
    args = parser.parse_args()
    with args.baseline.open('rb') as handle:
        baseline = pickle.load(handle)
    dest = RECORD / 'full_pipeline'
    dest.mkdir(exist_ok=True)
    source = VideoSource(baseline['video'])
    pipe = Pipeline(load_config(), baseline['video'], source.width, source.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    spec = importlib.util.spec_from_file_location(
        'ruralav.viz.render_before_amplitude', RECORD/'修改前_v0.9.5/ruralav/viz/render.py')
    old_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_module)
    old_renderer = old_module.Renderer(pipe.cfg, pipe.cam)
    video = cv2.VideoWriter(str(dest/'7分50至8分05_前后对照.mp4'),
                            cv2.VideoWriter_fourcc(*'mp4v'), source.fps, (1280,410))
    assert video.isOpened()
    fcsv = FrameCSV(dest/'frames.csv',12)
    scsv = SteeringCSV(dest/'steering.csv')
    rows, results, mismatch = [], [], []
    geometry_mismatch = []
    source.seek(baseline['first'])
    begun = time.perf_counter()
    layers = {**DEFAULT_LAYERS, 'bev':False}
    try:
        for k, old in enumerate(baseline['results']):
            idx, image = source.read()
            assert idx == old.frame_idx and image is not None
            result = pipe.process(idx, source.time_of(idx), image)
            results.append(result)
            a,b = old.motion,result.motion
            if (a.valid != b.valid or a.direction != b.direction or
                    not finite_equal(a.turn_angle_deg,b.turn_angle_deg) or
                    not finite_equal(a.raw_yaw_rate_deg_s,b.raw_yaw_rate_deg_s)):
                mismatch.append(idx)
            values = lambda r: (r.road,r.steer,r.obstacles,r.corridor_px,r.road_mask)
            if fingerprint(*values(old)) != fingerprint(*values(result)):
                geometry_mismatch.append(idx)
            turn = result.vehicle_turn
            rows.append(dict(frame=idx, t=result.t_s, valid=turn.valid,
                             direction=turn.direction,
                             before_cumulative_deg=old.motion.turn_angle_deg,
                             after_local_deg=turn.angle_deg,
                             after_cumulative_deg=result.motion.turn_angle_deg,
                             window_s=result.motion.local_turn_window_s,
                             raw_yaw_rate_deg_s=result.motion.raw_yaw_rate_deg_s))
            fcsv.write(result,result.timing_ms)
            scsv.write(result)
            if 470. <= result.t_s < 485. or idx == 7724:
                left = cv2.resize(old_renderer.draw(image,LegacyView(old),layers),(640,360))
                right = cv2.resize(renderer.draw(image,result,layers),(640,360))
                comparison = np.zeros((410,1280,3), np.uint8)
                comparison[50:,:640] = left
                comparison[50:,640:] = right
                renderer.tp.panel(comparison,(0,0,1280,50),[
                    (14,7,f'修改前：整次累计偏转 {a.turn_angle_deg:+.1f}°',24,(235,235,235)),
                    (654,7,f'修改后：近1秒偏转 {turn.angle_deg:+.1f}°',24,(100,240,150))],alpha=1.)
                if 470. <= result.t_s < 485.:
                    video.write(comparison)
                if idx == 7724:
                    cv2.imencode('.png',comparison)[1].tofile(str(dest/'8分02秒_角度前后对照.png'))
                    with (dest/'screenshot_result.pkl').open('wb') as handle:
                        pickle.dump(dict(result=result, image=image, cfg=pipe.cfg,
                                         camera=pipe.cam, history=results[-480:]),handle)
            if k % 96 == 0:
                print(idx, round(result.t_s,2), round(a.turn_angle_deg,2),
                      round(turn.angle_deg,2), flush=True)
    finally:
        fcsv.close()
        scsv.close()
        video.release()
        source.close()
    target = [r for r in rows if 470 <= r['t'] < 485]
    report = dict(scope='Two actual full-default-pipeline runs of identical frames',
                  frames=len(rows), target_frames=len(target),
                  motion_mismatch_frames=mismatch,
                  geometry_mismatch_frames=geometry_mismatch,
                  fps=source.fps, elapsed_s=time.perf_counter()-begun,
                  target_cumulative_max_abs_deg=max(abs(r['before_cumulative_deg']) for r in target if r['valid']),
                  target_local_max_abs_deg=max(abs(r['after_local_deg']) for r in target if r['valid']),
                  screenshot=next(r for r in rows if r['frame']==7724),
                  frames_data=rows,
                  limitation='No measured wheel-angle or IMU truth; old/new angles have different, explicit definitions.')
    (dest/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='frames_data'},ensure_ascii=False,indent=2),flush=True)
    assert not mismatch, mismatch[:20]
    assert not geometry_mismatch, geometry_mismatch[:20]


if __name__ == '__main__':
    main()
