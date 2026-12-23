"""Render camera evidence only from archived sessions. Run e.g. python -B 09_模拟软件/CARLA/traffic/review_video.py lane35.

Use --start 5 --end 18 for a clip in seconds relative to the first engaged camera decision.
No CARLA, GUI, model inference or hardware connection is used. Camera JPEGs are read in
world frame order and played at the sensor's nominal 5 Hz. No interpolated images.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[3] / '01_软件/rural_av_sim/outputs/carla_check'
TITLES = {'moving_lead': '前车制动与再起步', 'crossing': '行人横穿', 'ambient': '动态交通',
          'lead': '前车停车与移除', 'straight': '直道跟线', 'left': '左弯跟线', 'right': '右弯跟线',
          'left_outer': '左外弯跟线', 'right_outer': '右外弯跟线'}
PHASES = {'waiting': '等待触发', 'moving': '前车行驶', 'braking': '前车制动', 'stopped': '前车静止',
          'departing': '前车起步', 'crossing': '横穿中', 'clear': '已让出通道'}
STATES = {'CRUISE': '巡航', 'WAIT': '等待', 'SLOW': '减速', 'STOP': '停车', 'LOST': '丢线'}
WHITE, MUTED, MINT, GOLD, SKY = '#f6fafb', '#a7bfd1', '#54e5b4', '#ffbf53', '#75c9ff'
SIZE = (1280, 720)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig') as source:
        return [json.loads(line) for line in source if line.strip()]


def capture_time(row):
    timing = [row.get(k) for k in ('latency_ms', 'render_ms', 'gui_ms')]
    if any(v is None or not math.isfinite(v) or v < 0 for v in timing):
        return None
    return row['wall'] - sum(timing) / 1000.


def nearest(index, value):
    i = bisect_left(index, value)
    return min(range(max(0, i - 1), min(len(index), i + 1)), key=lambda j: abs(index[j] - value))


def align(base, run, start=0., end=None):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', run):
        raise ValueError('无效轮号')
    if not 0 <= start < math.inf or end is not None and not start < end < math.inf:
        raise ValueError('请检查起止时间')
    gui = base / ('gui' + run)
    rgb = base / 'rgb' / ('live-' + run)
    result = json.loads((gui / 'result.json').read_text(encoding='utf-8-sig'))
    if result.get('run', run) != run:
        raise ValueError('轮号与验收记录不一致')
    frames = [r for r in read_rows(gui / 'frames.jsonl') if r.get('engaged') and r.get('playing')]
    if not frames:
        raise ValueError('无自动输出期间的视觉记录')
    with (rgb / 'telemetry.csv').open(encoding='utf-8-sig', newline='') as stream:
        telemetry = list(csv.DictReader(stream))
    ids = [int(t['frame']) for t in telemetry]
    wall = [float(t['wall_time']) for t in telemetry]
    if not ids or any(a > b for a, b in zip(ids, ids[1:])) or any(a >= b for a, b in zip(wall, wall[1:])):
        raise ValueError('遥测记录为空或顺序错误')
    actors = read_rows(gui / 'interaction.jsonl') or read_rows(gui / 'lead.jsonl')
    ambient = read_rows(gui / 'ambient.jsonl')
    case = result.get('scenario') or (actors[0].get('case', 'lead') if actors else 'ambient' if ambient else '')
    if any(a.get('case', case) != case for a in actors):
        raise ValueError('场景类型与验收记录不一致')
    result['scenario'] = case
    paths = sorted((p for p in rgb.glob('*.jpg') if p.stem.isdigit()), key=lambda p: int(p.stem))
    if not paths:
        raise ValueError('缺少原始相机 JPEG')
    stamps = np.array([p.stat().st_mtime for p in paths])
    times = np.interp([int(p.stem) for p in paths], ids, wall)
    # JPEG is saved immediately after publication. Its modification time is useful
    # for the camera client only while consistent with the telemetry clock.
    reliable = np.abs(stamps - times) <= .25
    keys = sorted((stamps[i], i) for i in np.flatnonzero(reliable))
    clock = [x[0] for x in keys]
    matched = {}
    for r in frames:
        capture = capture_time(r)
        if not clock or capture is None:
            continue
        stamp, i = keys[nearest(clock, capture)]
        error = abs(stamp - capture)
        if error <= .09 and (i not in matched or error < matched[i][0]):
            matched[i] = error, r
    origin = capture_time(frames[0]) or frames[0]['wall']
    stop = frames[-1]['wall'] if end is None else min(frames[-1]['wall'], origin + end)
    if not wall[0] <= origin <= wall[-1]:
        raise ValueError('相机与遥测时间不重合')
    def lookup(rows, tolerance):
        stamps = [r['wall'] for r in rows]
        def at(t):
            if rows:
                sample = rows[nearest(stamps, t)]
                if abs(sample['wall'] - t) <= tolerance:
                    return sample
            return {}
        return at
    actor, traffic = lookup(actors, .2), lookup(ambient, .6)
    records = []
    for i, (path, t) in enumerate(zip(paths, times)):
        frame = int(path.stem)
        if not ids[0] <= frame <= ids[-1] or not origin + start - .05 <= t <= stop:
            continue
        j = nearest(ids, frame)
        error, visual = matched.get(i, (None, {}))
        records.append(dict(path=path, frame=frame, seconds=max(0., t - origin), visual=visual,
                            error=error, vehicle=telemetry[j] if abs(wall[j] - t) <= .2 else {},
                            actor=actor(t), ambient=traffic(t)))
    if not records:
        raise ValueError('所选时段没有原始帧')
    return result, records


@lru_cache(None)
def font(size, bold):
    for file in ('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',
                 'C:/Windows/Fonts/simhei.ttf', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if Path(file).is_file():
            return ImageFont.truetype(file, size)
    raise RuntimeError('需要可用中文字体')


def detected(visual):
    return [ob for ob in visual.get('obstacles', []) if ob.get('detection_source') == 'detector'
            and (ob.get('detector_box') or ob.get('box'))]


def render(result, record, progress):
    v, ego, actor, traffic = (record[k] for k in ('visual', 'vehicle', 'actor', 'ambient'))
    canvas = Image.new('RGB', SIZE, '#101b29')
    with Image.open(record['path']) as raw:
        if raw.size != (640, 480):
            raise ValueError('预期 640×480 相机画面')
        canvas.paste(raw.convert('RGB').resize((864, 648), Image.Resampling.BICUBIC), (0, 72))
    draw = ImageDraw.Draw(canvas)
    def text(x, y, value, size=24, color=WHITE, bold=False, max_px=364):
        face = font(size, bold)
        value = str(value)
        if face.getlength(value) > max_px:
            while value and face.getlength(value + '…') > max_px:
                value = value[:-1]
            value += '…'
        draw.text((x, y), value, fill=color, font=face, anchor='lt')

    case = result.get('scenario')
    draw.rectangle((0, 0, 1280, 71), '#0a1320')
    text(22, 20, TITLES.get(case, '相机回放'), 32, WHITE, True, 365)
    text(400, 25, f"CARLA    /    {result.get('run', '')}    /    RGB #{record['frame']}", 20, MUTED, False, 465)
    text(886, 23, f"+{record['seconds']:.2f} s", 24, WHITE, True, 160)
    status = '验收通过' if result.get('passed') is True else '验收未通过' if result.get('passed') is False else '未判定'
    text(1109, 25, status, 22, MINT if result.get('passed') is True else GOLD, True, 162)
    lane = v.get('lane') or {}
    if lane.get('valid'):
        x = np.linspace(2.25, float(lane['extent_m']), 40)
        right = lane['offset_m'] + x * (lane['slope'] + x * lane['quadratic'])
        points = list(zip(1.35 * (320 + 268.511 * right / x), 72 + 1.35 * (240 + 268.511 * 1.35 / x)))
        draw.line(points, fill='#162e39', width=8)
        draw.line(points, fill=MINT, width=4)
    for ob in detected(v):
        box = ob.get('detector_box') or ob.get('box')
        if len(box) == 4 and all(x is not None and math.isfinite(x) for x in box):
            x1, y1, x2, y2 = box
            if max(0, x1) < min(640, x2) and max(0, y1) < min(480, y2):
                draw.rectangle((max(0, x1 * 1.35), max(72, y1 * 1.35 + 72),
                                min(863, x2 * 1.35), min(719, y2 * 1.35 + 72)), outline=GOLD, width=3)
    for y in (258, 466):
        draw.line((888, y, 1250, y), fill='#33465c', width=2)
    text(888, 94, '车辆遥测', 20, MUTED, True)
    if ego:
        text(888, 130, f"{float(ego['speed_kmh']):.1f}", 58, WHITE, True)
        text(1052, 157, 'km/h', 24, MUTED)
        brake = float(ego['brake'])
        text(888, 210, f'制动  {brake:.0%}', 24, GOLD if brake > .01 else WHITE)
        text(1085, 210, f"碰撞  {ego['collision_count']}", 24, WHITE)
    else:
        text(888, 146, '暂无同步遥测', 27, GOLD)
    text(888, 280, '相机视觉', 20, MINT, True)
    if v:
        text(1080, 281, f"匹配差 {record['error'] * 1000:.0f} ms", 18, MUTED)
        text(888, 318, STATES.get(v.get('state'), v.get('state', '—')), 33, WHITE, True)
        reason = (v.get('reason') or '无附加说明').replace(' car ', '汽车').replace(' person ', '行人')
        text(888, 368, reason, 21, WHITE)
        text(888, 415, f"检测框  {len(detected(v))}     中线  {'有效' if lane.get('valid') else '无'}", 23, MINT)
    else:
        text(888, 326, '无匹配视觉帧', 27, GOLD)
    text(888, 489, '场景真值  /  独立记录', 20, SKY, True)
    if traffic:
        lines = [f"移动车辆   {traffic['moving_vehicles']} / {traffic['vehicles']}",
                 f"移动行人   {traffic['moving_walkers']} / {traffic['walkers']}"]
    elif actor:
        lines = [PHASES.get(actor.get('phase'), '前车在场'), f"纵向间距   {actor['gap_m']:.2f} m"]
        if 'actor_speed_kmh' in actor:
            lines.append(f"{'行人' if case == 'crossing' else '前车'}速度   {actor['actor_speed_kmh']:.1f} km/h")
    elif case in ('lead', 'moving_lead', 'crossing', 'ambient'):
        lines = ['无同步目标记录']
    elif ego and ego.get('lateral_m') and ego.get('wheel_deg'):
        lines = [f"横向偏移量   {abs(float(ego['lateral_m'])):.2f} m",
                 f"前轮转角幅度   {abs(float(ego['wheel_deg'])):.1f}°"]
    else:
        lines = ['无同步记录']
    for i, line in enumerate(lines):
        text(888, 527 + 43 * i, line, 24, WHITE, i == 0)
    text(888, 668, '绿线  视觉拟合', 19, MINT)
    text(1076, 668, '黄框  视觉检测', 19, GOLD)
    draw.rectangle((864, 712, 1279, 719), fill='#2d4151')
    draw.rectangle((864, 712, 864 + int(415 * progress), 719), fill=MINT)
    return canvas


def representative(records, result=None):
    metrics = (result or {}).get('metrics') or {}
    event = (metrics.get('interaction') or {}).get('braking') or metrics.get('lead_braking') or {}
    if event.get('gui_frame') is not None:
        for i, record in enumerate(records):
            if record['visual'].get('frame') == event['gui_frame']:
                return i
    def score(r):
        visual, ego, actor = r['visual'], r['vehicle'], r['actor']
        return (bool(visual), visual.get('blocker_index') is not None,
                actor.get('phase') in ('crossing', 'braking', 'stopped'),
                bool(detected(visual)) and float(ego.get('brake', 0)) > 0 and bool(actor),
                float(ego.get('speed_kmh') or 0.) > 1, abs(float(ego.get('wheel_deg') or 0.)),
                len(detected(visual)))
    return max(range(len(records)), key=lambda i: score(records[i]))


def encode(path, images):
    try:
        import imageio_ffmpeg
    except ImportError:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 5., SIZE)
        if not writer.isOpened():
            raise RuntimeError('无法创建 MP4')
        try:
            for image in images:
                writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return 'mp4v'
    stream = imageio_ffmpeg.write_frames(str(path), SIZE, fps=5., codec='libx264', quality=None,
                                        output_params=['-threads', '1', '-preset', 'veryfast', '-crf', '18',
                                                       '-movflags', '+faststart'])
    try:
        stream.send(None)
        for image in images:
            stream.send(image.tobytes())
    finally:
        stream.close()
    return 'libx264'


def review(run, base=BASE, start=0., end=None, replace=False):
    result, rows = align(base, run, start, end)
    gui = base / ('gui' + run)
    names = ('review.mp4', 'review.png', 'review.json')
    if not replace and any((gui / name).exists() for name in names):
        raise FileExistsError('回放已存在，重新生成请加 --replace')
    selected = representative(rows, result)
    with TemporaryDirectory(dir=gui) as temp:
        out = Path(temp)
        def images():
            for i, row in enumerate(rows):
                frame = render(result, row, (i + 1) / len(rows))
                if i == selected:
                    frame.save(out / 'review.png')
                yield frame
        codec = encode(out / 'review.mp4', images())
        cap = cv2.VideoCapture(str(out / 'review.mp4'), cv2.CAP_FFMPEG)
        try:
            if cap.get(cv2.CAP_PROP_FRAME_COUNT) != len(rows) or not cap.grab():
                raise RuntimeError('输出视频未通过帧数或解码检查')
        finally:
            cap.release()
        summary = dict(run=run, scenario=result.get('scenario'), passed=result.get('passed'), codec=codec,
                       frames=len(rows), nominal_fps=5., matched=sum(bool(r['visual']) for r in rows),
                       representative_rgb=rows[selected]['frame'], start_s=round(rows[0]['seconds'], 3),
                       end_s=round(rows[-1]['seconds'], 3),
                       note='原始相机帧按编号以标称 5 Hz 回放，时间戳来自遥测插值。视觉按采集时间估计匹配，差值上限 90 ms。')
        index = [dict(rgb=r['frame'], seconds=round(r['seconds'], 4), gui=r['visual'].get('frame'),
                      error_ms=round(r['error'] * 1000, 2) if r['error'] is not None else None,
                      telemetry=r['vehicle'].get('frame'), actor=r['actor'].get('frame'),
                      ambient=r['ambient'].get('frame')) for r in rows]
        (out / 'review.json').write_text(json.dumps(dict(**summary, index=index), ensure_ascii=False,
                                                     allow_nan=False, indent=2), encoding='utf-8')
        for name in names:
            (out / name).replace(gui / name)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--end', type=float)
    parser.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(review(**vars(args)), ensure_ascii=False))
