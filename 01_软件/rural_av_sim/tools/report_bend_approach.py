"""Summarise a complete before/after replay and make reviewable comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import Polygon

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
RECORD=PROJECT.parents[1]/'07_整理记录/弯道路径连续优化_v0.9.4_20261108'


def statistics(rows):
    visible=[r for r in rows if r['reference'] is not None]
    outside=invalid=sampled=0
    for row in rows:
        if row['corridor'] is None:continue
        polygon=np.asarray(row['corridor'],np.float32)
        invalid+=not Polygon(polygon).is_valid
        for point in np.asarray(row['reference'])[1:-1]:
            sampled+=1
            outside+=cv2.pointPolygonTest(polygon,tuple(map(float,point)),True)<-1.
    return {'frames':len(rows),'reference_frames':len(visible),
        'corridor_frames':sum(r['corridor'] is not None for r in rows),
        'approach_frames':sum(r['parts'].get('approach_connector',0)>0 for r in rows),
        'distant_only_frames':sum(r['parts'].get('near_approach_unavailable',0)>0 for r in rows),
        'unavailable_reasons':dict(Counter(r['reason'] for r in rows if r['reference'] is None)),
        'invalid_corridors':int(invalid),'outside_reference_samples':int(outside),'tested_reference_samples':sampled,
        'reference_vertical_span_median_px':float(np.median([np.ptp(np.asarray(r['reference'])[:,1]) for r in visible])),
        'pipeline_median_ms':float(np.median([r.get('timing',{}).get('pipeline',np.nan) for r in rows]))}


def main(label):
    before=RECORD/'baseline_target';after=RECORD/label
    old=json.loads((before/'frames.json').read_text(encoding='utf-8'))
    new=json.loads((after/'frames.json').read_text(encoding='utf-8'))
    assert [r['frame'] for r in old]==[r['frame'] for r in new]
    report={'target_before':statistics(old),'target_after':statistics(new),
        'meaning':'Availability and geometric consistency only, not expert-labelled accuracy. Concurrent replay timings are not a performance benchmark.'}
    (RECORD/'target_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
    smallfont=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    caps=[cv2.VideoCapture(str(folder/'annotated.mp4')) for folder in [before,after]]
    writer=cv2.VideoWriter(str(RECORD/'106-124秒_优化前后对比.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),caps[0].get(5),(1920,590))
    examples=[]
    # Include the user's exact problematic frame, successful joins and a
    # rejected frame; do not select only the successful examples.
    selected=[1732,1828,1858,1892,1956]
    missing=next((r['frame'] for r in new if r['reference'] is None),None)
    if missing is not None:selected.append(missing)
    for a,b in zip(old,new):
        frames=[]
        for cap in caps:
            ok,frame=cap.read()
            if not ok:raise RuntimeError('Incomplete comparison video')
            frames.append(frame)
        sheet=Image.new('RGB',(1920,590),'white');draw=ImageDraw.Draw(sheet)
        draw.text((12,10),f"优化前  {a['t']:.2f}秒 / 第{a['frame']}帧",font=font,fill='black')
        description=('近车连接推算' if b['parts'].get('approach_connector') else
                     '近车依据不足，仅远处段' if b['parts'].get('near_approach_unavailable') else
                     '暂不可用' if b['reference'] is None else '当前可见参考段')
        draw.text((972,10),f"优化后  {description}",font=font,fill='#006451')
        for i,frame in enumerate(frames):sheet.paste(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),(960*i,50))
        writer.write(cv2.cvtColor(np.asarray(sheet),cv2.COLOR_RGB2BGR))
        if a['frame'] in selected:
            sheet.save(RECORD/f"对比_{a['frame']:05d}.jpg",quality=94)
            examples.append(sheet.resize((1280,393)))
    for cap in caps:cap.release()
    writer.release()
    contact=Image.new('RGB',(1280,393*len(examples)),'white')
    for i,sheet in enumerate(examples):contact.paste(sheet,(0,393*i))
    contact.save(RECORD/'106-124秒_同帧对比.jpg',quality=92)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--label',default='release_target_final')
    main(p.parse_args().label)
