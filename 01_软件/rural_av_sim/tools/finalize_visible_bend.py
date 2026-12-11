"""Publish full-window comparisons and explicitly count remaining unavailable frames."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.diagnose_bend_geometry import PROJECT,ROOT,RECORD,VIDEO,load_cache


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def stats(rows):
    return {'frames':len(rows),'status':dict(Counter(r['status'] for r in rows)),
        'reference_available':sum(r['reference'] is not None for r in rows),
        'corridor_available':sum(r['corridor'] is not None for r in rows),
        'visible_verge':sum(bool(r['parts'].get('visible_verge')) for r in rows),
        'short_transport':sum(bool(r['parts'].get('verge_hold')) for r in rows),
        'invalid_corridors':sum(r['corridor'] is not None and not Polygon(r['corridor']).is_valid for r in rows)}


def pair_video(before,after,target):
    a,b=cv2.VideoCapture(str(before)),cv2.VideoCapture(str(after))
    fps=a.get(5);writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,580))
    first=1695;selected={1732:'108.3秒：急弯进入',1828:'114.3秒：可见路缘有限',1892:'118.3秒：法向推算',1956:'122.3秒：弯道尾段'}
    panels=[];count=0;font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    while True:
        oa,ia=a.read();ob,ib=b.read()
        if not oa and not ob:break
        assert oa and ob
        frame=np.full((580,1920,3),245,np.uint8);frame[40:,:960]=ia;frame[40:,960:]=ib
        cv2.putText(frame,'BEFORE v0.9.2',(15,28),cv2.FONT_HERSHEY_SIMPLEX,.75,(40,40,40),2)
        cv2.putText(frame,'AFTER v0.9.3 | unavailable sections are retained',(975,28),cv2.FONT_HERSHEY_SIMPLEX,.68,(40,80,30),2)
        writer.write(frame)
        index=first+count
        if index in selected:
            canvas=Image.new('RGB',(1280,428),'white');draw=ImageDraw.Draw(canvas)
            draw.text((12,4),selected[index],font=font,fill='black')
            draw.text((12,34),'调整前',font=font,fill='#555555');draw.text((652,34),'调整后（含暂不可用帧）',font=font,fill='#174a3c')
            canvas.paste(Image.fromarray(cv2.cvtColor(ia,cv2.COLOR_BGR2RGB)).resize((640,360)),(0,68))
            canvas.paste(Image.fromarray(cv2.cvtColor(ib,cv2.COLOR_BGR2RGB)).resize((640,360)),(640,68))
            canvas.save(RECORD/f'对比_{index:05d}.png');panels.append(canvas)
        count+=1
    a.release();b.release();writer.release()
    assert count==288
    sheet=Image.new('RGB',(1280,428*len(panels)),'white')
    for i,panel in enumerate(panels):sheet.paste(panel,(0,i*428))
    sheet.save(RECORD/'106-124秒_逐点对比.png')


def main():
    validation=read(RECORD/'release_validation.json')
    assert validation['version']=='0.9.3' and validation['gui']['success']
    assert 'transport_checks' in validation['export']['folder']
    tests=(RECORD/'validated_tests.log').read_text(encoding='utf-8')
    passed=re.search(r'(\d+) passed',tests);assert passed and 'failed' not in tests
    target=read(RECORD/'validated_target/frames.json')
    cached=load_cache();assert [r['frame'] for r in target]==[r['frame'] for r in cached]
    baseline=[{'frame':r['frame'],'status':r['road_after'].status,'reason':r['road_after'].reason,
        'parts':r['road_after'].conf_parts,'reference':None if r['road_after'].ref_px is None else r['road_after'].ref_px.tolist(),
        'corridor':None if r['corridor'] is None else r['corridor'].tolist()} for r in cached]
    clips=[];all_rows=[]
    for path in sorted((RECORD/'validated_regression').glob('*.json')):
        if path.name=='pipeline.json':continue
        rows=read(path);all_rows+=rows;clips.append({'clip':path.stem,**stats(rows)})
    assert len(clips)==23 and len(all_rows)==3104
    total=stats(all_rows);assert total['invalid_corridors']==0
    for r in all_rows:
        if r['status']=='fail':assert r['reference'] is None and r['corridor'] is None
    width=read(PROJECT/'calib/road_width/云E29729_2.json')
    summary={'version':'0.9.3','source_video':str(VIDEO),'scope_s':[106,124],
        'baseline':stats(baseline),'target':stats(target),'remaining_unavailable':sum(r['reference'] is None for r in target),
        'unavailable_reasons':dict(Counter(r['reason'] for r in target if r['reference'] is None)),
        'regression':total,'windows':len(clips),'unique_regression_source_frames':len({r['frame'] for r in all_rows}),
        'width_observations':len(width['observations']),'validation':validation,'tests_passed':int(passed.group(1)),
        'accuracy_claim':'No labeled centerline truth. Availability and geometry-contract checks are not recognition accuracy.'}
    pair_video(RECORD/'before/annotated.mp4',RECORD/'validated_target/annotated.mp4',RECORD/'106-124秒_完整前后对比.mp4')
    report=['# 云E29729_2：106–124秒几何调整 v0.9.3','',
        '**该段尚未全部恢复为可靠识别。** 本轮调整错误外推、路宽和投影关系，同时撤销缺少依据的输出；不把缺失帧说成修复成功。',
        '关闭旧软件窗口后重新运行“启动软件.cmd”加载本版。','',
        '## 已做的调整','',
        '- 急弯中不再从被画面截断的横向跨度更新单侧路缘的路宽，而使用较早的双侧法向路宽观测。',
        '- 中线与靠右参考路径按同一可见路缘的法向关系生成，走廊按同一参考曲线的法向构建。',
        '- 使用参数化顶点，允许横向展开的道路；不强制把该曲线写为y(x)或接到车辆原点。',
        '- 参数化几何采用独立稳定投影，随路径导出；视觉偏航算法和车辆累计转向角定义保留。',
        '- 仅在当前光流、当前路缘和当前路面同时支持时，允许最长0.15秒的短时输运。',
        '- 路缘、路宽或对应关系不足时明确暂不可用，不无限保持旧线。','',
        '## 目标完整窗口结果','',
        '106–124秒共288帧，调整前后均从约100秒开始恢复历史。完整视频保留所有不可用片段。',
        f"- 调整前参考线可用{summary['baseline']['reference_available']}/288帧；调整后{summary['target']['reference_available']}/288帧。",
        f"- 调整后仍有{summary['remaining_unavailable']}帧参考路径不可用，主要原因为：{summary['unavailable_reasons']}。",
        f"- 其中{summary['target']['short_transport']}帧为经当前观察验证的短时跟踪；其余可用帧不能据此当作真值正确帧。",
        '输出率降低反映保守撤销，不能用它证明识别精度提升。没有专家道路中线/参考路径标注，无法给出绝对定位误差。','',
        '## 跳转与软件检查','',
        f"完整测试{passed.group(1)}项通过，主要新增法向走廊、横向路径、独立投影、因果缓存和跟踪寿命检查。",
        '| 定位检查 | 帧数 | 有参考线 | 与连续播放比较的同形帧 | 最大像素差 | 可用性差异帧 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,item in validation['cases'].items():
        report.append(f"| {name} | {item['frames']} | {item['reference_frames']} | {item['matched_same_shape']} | {item['max_reference_delta_px']:.3f} | {item['availability_differences']} |")
    report+=['',
        '像素比较只对默认模式的两个短窗口中已输出且同形的参考点进行；快速/CPU行的零差值不代表跨后端一致性。',
        'CPU在118秒短窗口没有输出参考线；这属于保守拒绝，不能标成识别通过。GUI播放/后退跳转和参数化CSV/视频导出可运行。','',
        '## 其它弯道','',
        f"检查23个窗口共3104帧次（{summary['unique_regression_source_frames']}个不同源帧）；非法/自交走廊{total['invalid_corridors']}个。",
        '下表只报告可用性，不是准确率。一些其它弯道也有较多撤销，需要后续真值标注和标定才能判断是否可恢复。','',
        '| 窗口 | 帧次 | 参考线可用 | 走廊可用 | 短时跟踪 |','|---|---:|---:|---:|---:|']
    for item in clips:
        report.append(f"| {item['clip']} | {item['frames']} | {item['reference_available']} | {item['corridor_available']} | {item['short_transport']} |")
    report+=['','## 数据与复现','',
        f"路宽缓存包含{len(width['observations'])}条双侧观察，来自同源录像约每秒一张的模型处理；只保存标量宽度/离散度，不保存目标中线模板。",
        '运行时只查当前及更早观察，并检查源文件SHA-256及相机签名；它仍是未完成实测标定的模型估计，不是实测路宽。',
        '- `106-124秒_完整前后对比.mp4`：完整18秒对照，含所有缺失片段。',
        '- `106-124秒_逐点对比.png`：四个同帧例子，含暂不可用帧。',
        '- `validated_target/`：最终连续复现；`validated_regression/`：其它窗口逐帧结果。',
        '- `release_validation.json`和`transport_checks/`：GUI、跳转与导出记录。',
        '- `validated_tests.log`：完整测试结果。',
        '- `修改前/`：v0.9.2原生包与配置备份；其它preview/native目录为中间实验。',
        '- `docs/visible_verge_v093.md`：数据格式与复现命令。','',
        '继续提高这段的绝对准确度，需要可验证的道路边界/中线标注与相机标定，尤其是两侧边界离开视野和道路横向展开的区域。','']
    (RECORD/'调整与剩余问题报告.md').write_text('\n'.join(report),encoding='utf-8')
    (RECORD/'verification_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    paths=[PROJECT/p for p in ['ruralav/__init__.py','ruralav/types.py','ruralav/pipeline.py','ruralav/export.py',
        'ruralav/perception/visible_verge.py','ruralav/perception/motion.py','ruralav/perception/obstacles.py',
        'ruralav/planning/steering.py','ruralav/viz/render.py','ruralav/gui/panel.py','configs/default.yaml',
        'calib/road_width/云E29729_2.json','tests/test_visible_verge.py','tools/run_visible_bend.py','tools/diagnose_bend_geometry.py',
        'tools/calibrate_visible_width.py','tools/validate_visible_bend.py','tools/finalize_visible_bend.py',
        'tools/repair_turn_video.py','docs/visible_verge_v093.md','README.md']]
    paths+=[ROOT/'README_项目总览.md']
    manifest=[{'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    (RECORD/'发布校验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['validation']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
