"""Audit road/reference/corridor geometry on real frames from all four recordings.

Sparse scans deliberately reset state at each sample. Continuous windows verify
temporal behaviour separately. Metrics are consistency checks, not labelled
accuracy. --source-root loads a frozen ruralav package with live model resources.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / '07_整理记录/直行路径与走廊修复_v0.9.9_20261108'
VIDEOS = ROOT / '02_原始数据/行车录像'
CASES = [
    ('reported', '云E29729_1', 184., 192.),
    ('29729_1_straight_250', '云E29729_1', 248., 252.),
    ('29729_1_turn_12', '云E29729_1', 10., 16.),
    ('29729_1_turn_345', '云E29729_1', 343., 347.),
    ('29415_1_straight_250', '云E29415_1', 248., 252.),
    ('29415_1_straight_750', '云E29415_1', 748., 752.),
    ('29415_1_bend_515', '云E29415_1', 513., 517.),
    ('29415_2_straight_250', '云E29415_2', 248., 252.),
    ('29415_2_straight_750', '云E29415_2', 748., 752.),
    ('29415_2_bend_918', '云E29415_2', 916., 920.),
    ('29729_2_straight_200', '云E29729_2', 198., 202.),
    ('29729_2_straight_660', '云E29729_2', 658., 662.),
    ('29729_2_bend_114', '云E29729_2', 110., 118.),
    ('29729_2_bend_300', '云E29729_2', 298., 302.),
]


def image(path, bgr):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, bgr)
    if not ok:
        raise RuntimeError(f'Could not encode {path}')
    encoded.tofile(str(path))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
                    encoding='utf-8')


def points_metrics(points):
    if points is None:
        return None
    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 3:
        return {'points': len(p)}
    # A projected straight road is a straight image line, independent of FOV.
    fit = np.polyfit(p[:, 1], p[:, 0], 1)
    residual = p[:, 0] - np.polyval(fit, p[:, 1])
    u = p[:, 0]
    return {'points': len(p), 'near': p[np.argmax(p[:, 1])].tolist(),
            'far': p[np.argmin(p[:, 1])].tolist(),
            'max_line_residual_px': float(np.max(np.abs(residual))),
            'reversal_px': float(max(0., min(u[0], u[-1])-u.min(),
                                     u.max()-max(u[0], u[-1])))}


def metrics(result, camera):
    g = result.road
    mask = result.road_mask
    polygon = result.corridor_px
    row = {'frame': result.frame_idx, 't': result.t_s, 'status': g.status,
           'reason': g.reason, 'confidence': g.confidence, 'source': g.geometry_source,
           'path_model': g.path_model, 'parts': g.conf_parts,
           'width': g.width, 'x_near': g.x_near, 'x_far': g.x_far,
           'center': points_metrics(g.center_px), 'reference': points_metrics(g.ref_px),
           'center_points': None if g.center_px is None else g.center_px.tolist(),
           'reference_points': None if g.ref_px is None else g.ref_px.tolist(),
           'corridor': None if polygon is None else polygon.tolist(),
           'motion': {'valid': result.motion.valid, 'direction': result.motion.direction,
                      'rate': result.motion.yaw_rate_deg_s,
                      'raw_rate': result.motion.raw_yaw_rate_deg_s},
           'road_heading_deg': result.steer.road_heading_deg,
           'pipeline_ms': result.timing_ms.get('pipeline')}
    if polygon is not None and mask is not None:
        h, w = mask.shape
        raster = np.zeros((h, w), np.uint8)
        cv2.fillPoly(raster, [np.rint(polygon * [w/camera.width, h/camera.height]).astype(np.int32)], 1)
        n = np.count_nonzero(raster)
        row['corridor_area_mask_px'] = n
        row['corridor_outside_mask_fraction'] = float(np.count_nonzero(raster & (mask == 0))/max(1, n))
        row['corridor_left'] = points_metrics(polygon[:len(polygon)//2])
        row['corridor_right'] = points_metrics(polygon[len(polygon)//2:])
    return row


def snapshot(source, dest):
    if dest.exists():
        raise FileExistsError(f'Frozen source already exists: {dest}')
    dest.mkdir(parents=True)
    shutil.copytree(source/'ruralav', dest/'ruralav', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(source/'configs', dest/'configs')
    files = {}
    for path in sorted((dest/'ruralav').rglob('*.py')):
        files[str(path.relative_to(dest))] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(dest/'source_sha256.json', files)


def comparison(before_label, after_label, dest):
    """Compare identical indexed frames; preserve unavailable outputs in counts."""
    before = json.loads((RECORD/before_label/'frames.json').read_text(encoding='utf-8'))
    after = json.loads((RECORD/after_label/'frames.json').read_text(encoding='utf-8'))
    lookup = {(r['video'], r['case'], r['frame']): r for r in before}
    pairs = [(lookup[(r['video'], r['case'], r['frame'])], r) for r in after
             if (r['video'], r['case'], r['frame']) in lookup]
    if len(pairs) != len(before) or len(pairs) != len(after):
        raise ValueError('Before/after frame coverage differs; do not compare unmatched runs')
    def stats(rows):
        refs = [r['reference'] for r in rows if r['reference']]
        centers = [r['center'] for r in rows if r['center']]
        corridors = [r for r in rows if r['corridor']]
        residual = [r['max_line_residual_px'] for r in refs if 'max_line_residual_px' in r]
        return {'frames': len(rows), 'reference_available': len(refs), 'center_available': len(centers),
                'corridor_available': len(corridors),
                'reference_reversal_gt25px': sum(r.get('reversal_px', 0.) > 25 for r in refs),
                'center_reversal_gt25px': sum(r.get('reversal_px', 0.) > 25 for r in centers),
                'reference_line_residual_median_px': float(np.median(residual)) if residual else None,
                'corridor_outside_mask_gt5percent': sum(r.get('corridor_outside_mask_fraction', 0.) > .05 for r in corridors)}
    result = {'before': before_label, 'after': after_label, 'matched_frames': len(pairs),
              'scope': 'Geometric consistency, no physical lane/vehicle truth. Sparse samples reset state.',
              'all': {'before': stats([a for a, b in pairs]), 'after': stats([b for a, b in pairs])},
              'videos': {video: {'before': stats([a for a, b in pairs if a['video'] == video]),
                                 'after': stats([b for a, b in pairs if b['video'] == video])}
                         for video in sorted({a['video'] for a, b in pairs})}}
    straight = [(a, b) for a, b in pairs if a['motion']['valid'] and a['motion']['direction'] == 'straight'
                and abs(a['motion']['raw_rate']) < 2.]
    result['baseline_motion_straight'] = {'before': stats([a for a, b in straight]),
                                           'after': stats([b for a, b in straight])}
    save_json(dest/'comparison.json', result)
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
    candidates = sorted(pairs, key=lambda pair: (pair[0]['reference'] or {}).get('max_line_residual_px', 0.), reverse=True)
    # Window runs save three representative frames per case, while metric
    # candidates are often between them. Use the nearest saved frame so the
    # contact sheet remains useful instead of silently producing blank tiles.
    def nearest_image(label, row):
        candidates = list((RECORD/label).glob(f"{row['case']}_*.jpg"))
        if not candidates:
            return None
        def frame_no(path):
            try: return abs(int(path.stem.rsplit('_', 1)[1]) - int(row['frame']))
            except (ValueError, IndexError): return 10**9
        return min(candidates, key=frame_no)
    chosen = []
    seen = set()
    for pair in candidates:
        representative = nearest_image(before_label, pair[0])
        if representative is None or representative.name in seen:
            continue
        seen.add(representative.name)
        chosen.append(pair)
        if len(chosen) == 16:
            break
    image_mapping = []
    for offset in range(0, len(chosen), 4):
        part = chosen[offset:offset+4]
        sheet = Image.new('RGB', (1280, 392*len(part)), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, (a, b) in enumerate(part):
            saved_before = nearest_image(before_label, a)
            saved_frame = int(saved_before.stem.rsplit('_', 1)[1])
            draw.text((8, j*392+4), f"{a['video']} {a['case']} / 图示帧{saved_frame}  修改前 / 修改后", font=font, fill='black')
            image_mapping.append({'metric_candidate_frame': a['frame'], 'displayed_frame': saved_frame,
                                  'case': a['case'], 'video': a['video']})
            for col, label in enumerate((before_label, after_label)):
                path = nearest_image(label, a)
                if path is not None and path.exists():
                    with Image.open(path) as sample:
                        sheet.paste(sample.resize((640, 360)), (col*640, j*392+30))
        sheet.save(dest/f'consistency_candidates_{offset//4+1}.jpg', quality=92)
    save_json(dest/'contact_sheet_frames.json', image_mapping)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def audit_cached(label, dest):
    """Re-evaluate current corridor gate on cached native results, without GPU."""
    from ruralav.config import load_config, apply_camera_profile
    from ruralav.geometry.calibration import build_camera, load_calibration, vehicle_params
    from ruralav.selfcalib.store import load_selfcal
    from ruralav.perception.obstacles import build_corridor
    source = RECORD/label
    rows = []
    for path in sorted(source.glob('*_results.pkl')):
        case = path.stem[:-len('_results')]
        raw = json.loads((source/(case+'.json')).read_text(encoding='utf-8'))
        video = raw[0]['video']
        metadata = json.loads((source/(video+'_pipeline.json')).read_text(encoding='utf-8'))
        cfg, profile = apply_camera_profile(load_config(), VIDEOS/(video+'.mp4'))
        calib = load_calibration(cfg)
        selfcal = load_selfcal(cfg, profile, 1280, 720)
        camera = build_camera(cfg, 1280, 720, calib, metadata.get('vanishing_point'), selfcal)
        with path.open('rb') as handle:
            results = pickle.load(handle)
        for result in results:
            if camera.H is None:
                camera.pitch = math.atan((camera.cy-result.horizon_v)/camera.fy)
            old = result.corridor_px
            new = build_corridor(result.road, camera, cfg, vehicle_params(calib))
            row = {'case': case, 'video': video, 'frame': result.frame_idx,
                   'previous_corridor': old is not None, 'current_corridor': new is not None,
                   'gate_removed': old is not None and new is None}
            if old is not None and new is not None and old.shape == new.shape:
                row['reprojection_delta_max_px'] = float(np.max(np.abs(old-new)))
            result.corridor_px = new
            row['after_metric'] = metrics(result, camera).get('corridor_outside_mask_fraction')
            rows.append(row)
        print(case, sum(r['gate_removed'] for r in rows if r['case'] == case), flush=True)
    save_json(dest/'cached_corridor_gate.json', {'input_label': label, 'frames': len(rows),
        'previous_available': sum(r['previous_corridor'] for r in rows),
        'current_available': sum(r['current_corridor'] for r in rows),
        'removed': sum(r['gate_removed'] for r in rows),
        'scope': 'CPU reevaluation on cached full-pipeline road results; models and road geometry are unchanged.',
        'rows': rows})


def render_pair(before_label, after_label, case, dest):
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    from PIL import Image, ImageDraw, ImageFont
    with (RECORD/after_label/'reported_result.pkl').open('rb') as handle:
        info = pickle.load(handle)
    result_sets = {}
    for label in [before_label, after_label]:
        with (RECORD/label/(case+'_results.pkl')).open('rb') as handle:
            result_sets[label] = {r.frame_idx: r for r in pickle.load(handle)}
    ids = sorted(set.intersection(*(set(v) for v in result_sets.values())))
    rows = json.loads((RECORD/after_label/(case+'.json')).read_text(encoding='utf-8'))
    video = VideoSource(VIDEOS/(rows[0]['video']+'.mp4'))
    renderer = Renderer(info['cfg'], info['camera'])
    writer = cv2.VideoWriter(str(dest/'comparison.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), video.fps, (1920, 540))
    if not writer.isOpened():
        raise RuntimeError('Cannot open paired comparison video')
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
    video.seek(ids[0])
    for idx in ids:
        if video.next_idx != idx:
            video.seek(idx)
        got, frame = video.read()
        if frame is None or got != idx:
            raise RuntimeError('Paired video frame mismatch')
        panes = []
        for label in [before_label, after_label]:
            visual = renderer.draw(frame, result_sets[label][idx], {'bev': False})
            visual = cv2.resize(visual, (960, 540))
            panes.append(visual)
        combined = np.hstack(panes)
        canvas = Image.fromarray(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas)
        for j, text in enumerate(['修改前', '修改后']):
            draw.rectangle((960*j+6, 6, 960*j+220, 39), fill='black')
            draw.text((960*j+13, 8), f'{text}  第{idx}帧', font=font, fill='white')
        combined = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        writer.write(combined)
        if idx == 3004:
            image(dest/'reported_comparison.jpg', combined)
    writer.release()
    video.close()
    save_json(dest/'render_validation.json', {'frames': len(ids), 'fps': video.fps,
        'first': ids[0], 'last': ids[-1], 'before': before_label, 'after': after_label,
        'scope': 'Both cached native results rendered on identical original source frames, current renderer.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['windows', 'scan', 'compare', 'audit-cached', 'render-pair'])
    parser.add_argument('--label', required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--video', action='append')
    parser.add_argument('--interval', type=float, default=30.)
    parser.add_argument('--warmup', type=int, default=32)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--freeze-source', action='store_true')
    parser.add_argument('--geometry-only', action='store_true')
    parser.add_argument('--before')
    parser.add_argument('--after')
    args = parser.parse_args()
    RECORD.mkdir(parents=True, exist_ok=True)
    if args.action == 'compare':
        if not args.before or not args.after:
            parser.error('compare requires --before and --after labels')
        dest = RECORD/args.label
        dest.mkdir(parents=True, exist_ok=False)
        comparison(args.before, args.after, dest)
        return
    if args.action == 'audit-cached':
        sys.path.insert(0, str(APP))
        if not args.after:
            parser.error('audit-cached requires --after input label')
        dest = RECORD/args.label
        dest.mkdir(parents=True, exist_ok=False)
        audit_cached(args.after, dest)
        return
    if args.action == 'render-pair':
        sys.path.insert(0, str(APP))
        if not args.before or not args.after:
            parser.error('render-pair requires --before and --after labels')
        dest = RECORD/args.label
        dest.mkdir(parents=True, exist_ok=False)
        render_pair(args.before, args.after, (args.case or ['reported'])[0], dest)
        return
    source = args.source_root or APP
    if args.freeze_source:
        source = RECORD/(args.label+'_source')
        snapshot(APP, source)
    sys.path.insert(0, str(source))
    os.environ['RURALAV_RESOURCE_DIR'] = str(APP)
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer

    dest = RECORD/args.label
    if dest.exists():
        raise FileExistsError(f'Diagnostics are immutable; choose a new label: {dest}')
    dest.mkdir()
    cfg = load_config(overrides={'obstacles': {'enabled': False, 'distance': {'method': 'ground'}}}
                      if args.geometry_only else None)
    cases = [c for c in CASES if not args.case or c[0] in args.case]
    video_names = args.video or (sorted({c[1] for c in cases}) if args.action == 'windows'
                                  else sorted(p.stem for p in VIDEOS.glob('*.mp4')))
    all_rows = []
    summary = {'action': args.action, 'source': str(source), 'geometry_only': args.geometry_only,
               'warmup_frames': args.warmup, 'scope': 'Real models; geometric consistency only, no labelled truth.',
               'cases': []}
    for video_name in video_names:
        video = VIDEOS/f'{video_name}.mp4'
        src = VideoSource(video)
        pipe = Pipeline(copy.deepcopy(cfg), video, src.width, src.height)
        stages = {}
        original_verge_update = pipe.visible_verge.update
        def observe_verge(*values, **keywords):
            stages['road_before_verge'] = copy.deepcopy(values[0])
            output = original_verge_update(*values, **keywords)
            stages['road_after_verge'] = copy.deepcopy(output)
            return output
        pipe.visible_verge.update = observe_verge
        renderer = Renderer(pipe.cfg, pipe.cam)
        if args.action == 'windows':
            spans = [(name, round(start*src.fps), round(end*src.fps))
                     for name, stem, start, end in cases if stem == video_name]
        else:
            spans = [(f'{video_name}_{idx:05d}', idx, idx+1)
                     for idx in range(round(5*src.fps), src.frame_count, max(1, round(args.interval*src.fps)))]
        for name, first, last in spans:
            pipe.reset()
            src.seek(max(0, first-args.warmup))
            rows = []
            cached = []
            writer = None
            if args.action == 'windows':
                writer = cv2.VideoWriter(str(dest/f'{name}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), src.fps, (960, 540))
                if not writer.isOpened():
                    raise RuntimeError('Cannot create diagnostic video')
            while src.next_idx < last:
                idx, frame = src.read()
                if frame is None:
                    raise RuntimeError(f'Unexpected EOF: {video}:{idx}')
                result = pipe.process(idx, src.time_of(idx), frame)
                if idx < first:
                    continue
                row = metrics(result, pipe.cam)
                row.update(case=name, video=video_name)
                rows.append(row)
                rendered = renderer.draw(frame, result, {'bev': False})
                if writer:
                    writer.write(cv2.resize(rendered, (960, 540)))
                if args.action == 'scan' or idx == 3004 or idx in (first, (first+last)//2, last-1):
                    image(dest/f'{name}_{idx:05d}.jpg', rendered)
                    if idx == 3004:
                        image(dest/'reported_original.jpg', frame)
                        with (dest/'reported_result.pkl').open('wb') as handle:
                            pickle.dump({'result': result, 'image': frame, 'camera': copy.deepcopy(pipe.cam),
                                         'cfg': pipe.cfg, 'stages': stages}, handle, protocol=4)
                if args.action == 'windows':
                    cached.append(copy.deepcopy(result))
            if writer:
                writer.release()
            if cached:
                with (dest/f'{name}_results.pkl').open('wb') as handle:
                    pickle.dump(cached, handle, protocol=4)
            save_json(dest/f'{name}.json', rows)
            all_rows.extend(rows)
            item = {'case': name, 'video': video_name, 'frames': len(rows),
                    'available': sum(r['reference'] is not None for r in rows),
                    'straight_reference_reversal_gt25px': sum(r['reference'] is not None
                        and r['motion']['direction'] == 'straight' and r['reference'].get('reversal_px', 0.) > 25 for r in rows)}
            summary['cases'].append(item)
            save_json(dest/'summary.json', summary)
            print(json.dumps(item, ensure_ascii=False), flush=True)
        save_json(dest/f'{video_name}_pipeline.json', pipe.describe())
        src.close()
        del pipe
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    save_json(dest/'frames.json', all_rows)
    summary['frames'] = len(all_rows)
    save_json(dest/'summary.json', summary)


if __name__ == '__main__':
    main()
