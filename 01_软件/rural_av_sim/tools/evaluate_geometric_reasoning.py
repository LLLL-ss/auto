"""Paired geometry-only replay; no detector rerun or steering ground truth."""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import validate_corridor_stability_release as validation
from ruralav.config import load_config
from ruralav.pipeline import _guidance_road_and_occlusion
from ruralav.perception.preview_verge import preview_road
from ruralav.planning.road_guidance import VisibleRoadGuidance, PavementSupportedMotionGuidance
from ruralav.planning.guidance_selection import RoadGuidanceSelector, RoadMotionGuidanceSelector, GuidanceRangeFilter
from ruralav.planning.corridor_steering import CorridorSteeringEstimator

ROOT = APP.parents[1]
INPUT = ROOT/'07_整理记录/走廊锚定与路口恢复_v0.18.3_20261109/validation/before'
OUT = ROOT/'07_整理记录/TopoMLP几何推理实验/validation'


def check_support(guide, mask, hidden, width, height):
    mask = np.asarray(mask) >= .5
    if guide.source == 'wiper_road_guidance' and hidden is not None:
        mask |= cv2.resize(np.asarray(hidden, np.uint8), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    raster = np.zeros(mask.shape, np.uint8)
    pixels = guide.polygon_px*[mask.shape[1]/width, mask.shape[0]/height]
    cv2.fillPoly(raster, [np.rint(pixels).astype(np.int32)], 1)
    covered = raster > 0
    assert np.any(covered)
    fraction = float(mask[covered].mean())
    assert fraction >= .99, fraction
    assert np.all(mask[cv2.erode(raster, np.ones((3, 3), np.uint8)) > 0])
    n = len(guide.center_ground)
    widths = np.linalg.norm(guide.polygon_ground[:n]-guide.polygon_ground[n:][::-1], axis=1)
    assert np.allclose(widths, guide.width_m, atol=1e-6)
    return fraction


def replay(payload, enabled, destination):
    cfg = copy.deepcopy(payload['cfg'])
    cfg['road_guidance'].update(load_config()['road_guidance'])
    cfg['road_guidance']['topology_reasoning'] = enabled
    camera = copy.deepcopy(payload['frames'][0]['cam'])
    kw = dict(stabilize_extent=False)
    primary = VisibleRoadGuidance(cfg, camera, payload['selfcal'], payload['vehicle'], **kw)
    preview = VisibleRoadGuidance(cfg, camera, payload['selfcal'], payload['vehicle'], **kw)
    motion = PavementSupportedMotionGuidance(cfg, camera, payload['selfcal'], payload['vehicle'], **kw)
    selector, sources = RoadGuidanceSelector(), RoadMotionGuidanceSelector()
    ranges = GuidanceRangeFilter(cfg, camera.height)
    steering = CorridorSteeringEstimator(cfg, vehicle=payload['vehicle'])
    rows, elapsed = [], []
    for f in payload['frames']:
        inputs, result = copy.deepcopy(f['inputs']), f['result']
        args, kwargs = inputs['preview_args'], inputs['preview_kwargs']
        geometry = preview_road(*args, **kwargs)
        frame_road, hidden = _guidance_road_and_occlusion(geometry, args[3],
            inputs['preview']['kwargs']['occlusion_mask'], result.obstacles, camera.width, camera.height)
        timestamp, speed = inputs['primary']['args'][1:]
        for tracker in (primary, preview, motion):
            tracker.cam = copy.deepcopy(f['cam'])
        motion.visible.cam = copy.deepcopy(f['cam'])
        started = time.perf_counter()
        a = primary.update(*inputs['primary']['args'], **inputs['primary']['kwargs'])
        b = preview.update(frame_road, timestamp, speed, occlusion_mask=hidden,
                           transform=inputs['preview']['kwargs']['transform'])
        guide = selector.update(a, b, timestamp)
        supplement = motion.update(result.prediction, timestamp, (args[3] >= .5).astype(np.uint8), speed)
        guide = ranges.update(sources.update(guide, supplement, cfg, timestamp), timestamp)
        turn = steering.update(result.prediction, timestamp, guide)
        elapsed.append(1000.*(time.perf_counter()-started))
        fraction = None
        if guide.valid:
            if guide.source == 'pavement_supported_motion_preview':
                mask, occlusion = args[3], None
            elif selector.branch == 'primary':
                mask = inputs['primary']['args'][0].support_mask
                occlusion = inputs['primary']['kwargs'].get('occlusion_mask')
            else:
                mask, occlusion = frame_road.support_mask, hidden
            fraction = check_support(guide, mask, occlusion, camera.width, camera.height)
        row = validation.row_from_result(replace(result, road_guidance=guide, steering_wheel_turn=turn),
                                         np.zeros((1, 1, 3), np.uint8))
        row.update(current_band_support=fraction, geometry_replay_ms=elapsed[-1])
        row.pop('input_sha256', None)
        rows.append(row)
        if len(rows) % 32 == 0:
            print(destination.name, enabled, len(rows), flush=True)
    stats = validation.metrics(rows, (camera.height, camera.width))
    stats['geometry_replay_ms'] = dict(median=float(np.median(elapsed)), p95=float(np.percentile(elapsed, 95)))
    validation.write_json(destination/'observations.json', rows)
    validation.write_csv(destination/'observations.csv', rows)
    validation.write_json(destination/'metrics.json', stats)
    return rows, stats


def main():
    report = {'limitation': 'Paired replay of saved planner inputs, not full detector evaluation. No synchronized trajectory or steering truth. Geometry mask support is not physical safety proof.', 'cases': {}}
    for name in ('reported_intersection', 'reported_straight'):
        source = INPUT/name/'planner_inputs.pkl'
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        with source.open('rb') as stream:
            payload = pickle.load(stream)
        outputs, metrics = {}, {}
        for mode, enabled in (('before', False), ('after', True)):
            outputs[mode], metrics[mode] = replay(payload, enabled, OUT/mode/name)
        a, b = outputs['before'], outputs['after']
        assert [r['frame'] for r in a] == [r['frame'] for r in b]
        common = {x['frame'] for x, y in zip(a, b) if x['displayed_available'] and y['displayed_available']}
        common_angles = {x['frame'] for x, y in zip(a, b) if x['steering_valid'] and y['steering_valid']}
        camera = payload['frames'][0]['cam']
        item = dict(input_sha256=digest.hexdigest(), frame_count=len(a), metrics=metrics,
            common_geometry={m: validation.geometry_metrics(rows, (camera.height, camera.width), common) for m, rows in outputs.items()},
            common_angles={m: validation.adjacent_angle_metrics(rows, common_angles) for m, rows in outputs.items()})
        for key in ('guidance_valid', 'steering_valid', 'displayed_available'):
            item[key+'_changes'] = dict(gained=[x['frame'] for x, y in zip(a, b) if not x[key] and y[key]],
                                      lost=[x['frame'] for x, y in zip(a, b) if x[key] and not y[key]])
        item['changed_geometry_frames'] = [x['frame'] for x, y in zip(a, b) if x['guidance_center_ground'] != y['guidance_center_ground']]
        report['cases'][name] = item
        validation.write_json(OUT/'comparison.json', report)
        print(json.dumps(validation.clean({name: item}), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
