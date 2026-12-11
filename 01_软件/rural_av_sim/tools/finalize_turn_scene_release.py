"""Verify paired continuous clips and publish local comparisons and evidence."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.turn_scene_experiment import PROJECT,RECORD,VIDEO,WINDOWS
VERIFIED=RECORD/'release_verified'


def read_rows(folder,name):
    return json.loads((folder/(name+'.json')).read_text(encoding='utf-8'))


def metrics(rows):
    status=Counter(r['status'] for r in rows)
    deltas=[abs(a['heading']-b['heading']) for a,b in zip(rows,rows[1:])
            if a['clip']==b['clip'] and b['frame']==a['frame']+1
            and a['status'] in ('ok','low') and b['status'] in ('ok','low')
            and np.isfinite([a['heading'],b['heading']]).all()]
    return {'frames':len(rows),'status':dict(status),
            'reference_available':sum(r['reference'] is not None for r in rows),
            'corridor_available':sum(r['corridor'] is not None for r in rows),
            'reference_reversal_gt64px':sum(r['reference_reversal_px']>64 for r in rows),
            'reference_reversal_gt192px':sum(r['reference_reversal_px']>192 for r in rows),
            'center_reversal_gt192px':sum(r['center_reversal_px']>192 for r in rows),
            'heading_step_p95_deg':float(np.percentile(deltas,95)) if deltas else None,
            'heading_step_gt10deg':sum(d>10 for d in deltas),
            'inferred_guard_frames':sum(bool(r['parts'].get('turn_constrained')) for r in rows),
            'specialist_attempted_frames':sum(bool(r['timing'].get('turn_specialist_attempted')) for r in rows),
            'specialist_adopted_frames':sum(bool(r['timing'].get('turn_specialist_adopted')) for r in rows),
            'invalid_corridor_polygons':sum(r['corridor'] is not None and not Polygon(r['corridor']).is_valid for r in rows)}


def pair_image(before,after,target,title):
    canvas=Image.new('RGB',(1280,428),'white')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    draw=ImageDraw.Draw(canvas);draw.text((14,5),title,font=font,fill='black')
    draw.text((14,33),'优化前',font=font,fill='#555555');draw.text((654,33),'优化后',font=font,fill='#174a3c')
    canvas.paste(Image.open(before).resize((640,360)),(0,68))
    canvas.paste(Image.open(after).resize((640,360)),(640,68))
    canvas.save(target)


def pair_video(name,output,writer=None):
    a=cv2.VideoCapture(str(RECORD/'before'/f'{name}.mp4'))
    b=cv2.VideoCapture(str(VERIFIED/f'{name}.mp4'))
    fps=a.get(cv2.CAP_PROP_FPS)
    owned=writer is None
    if owned:writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,580))
    count=0
    while True:
        oka,imga=a.read();okb,imgb=b.read()
        if not oka and not okb:break
        if oka!=okb:raise ValueError('Comparison videos have different lengths')
        canvas=np.full((580,1920,3),245,np.uint8)
        canvas[40:,:960]=imga;canvas[40:,960:]=imgb
        cv2.putText(canvas,f'BEFORE | {name}',(16,28),cv2.FONT_HERSHEY_SIMPLEX,.75,(40,40,40),2,cv2.LINE_AA)
        cv2.putText(canvas,'AFTER | v0.9.1',(976,28),cv2.FONT_HERSHEY_SIMPLEX,.75,(40,80,30),2,cv2.LINE_AA)
        writer.write(canvas);count+=1
    if owned:writer.release()
    a.release();b.release()
    return count


def main():
    checks=json.loads((RECORD/'release_validation.json').read_text(encoding='utf-8'))
    if 'release_checks_final' not in checks['export']['folder'] or not checks['gui']['success']:
        raise ValueError('Final native GUI/export validation has not completed')
    tests=(RECORD/'tests_release_final.log').read_text(encoding='utf-8')
    passed=re.search(r'(\d+) passed',tests)
    if not passed or 'failed' in tests:raise ValueError('Final unit/regression tests did not pass')
    before,after=[],[];clips=[]
    for name,_,_ in WINDOWS:
        a,b=read_rows(RECORD/'before',name),read_rows(VERIFIED,name)
        if [r['frame'] for r in a]!=[r['frame'] for r in b]:raise ValueError(f'Frame mismatch: {name}')
        before+=a;after+=b
        clips.append({'clip':name,'before':metrics(a),'after':metrics(b)})
    if len(before)!=2368:raise ValueError('Incomplete fixed regression')
    for row in after:
        if row['corridor'] is not None and not np.isfinite(row['corridor']).all():raise ValueError('Nonfinite corridor')
        if row['status']=='fail' and (row['reference'] is not None or row['corridor'] is not None):raise ValueError('Failed road still exports path')
    diffs=[abs(a['motion_rate']-b['motion_rate']) for a,b in zip(before,after) if np.isfinite([a['motion_rate'],b['motion_rate']]).all()]
    summary={'version':'0.9.1','source_video':str(VIDEO),'fixed_windows':len(WINDOWS),
        'scope':'15 turn clips + 3 normal/straight clips; not the entire 20-minute video',
        'metric_scope':'Image reversal is a diagnostic proxy; a real S-bend can reverse direction. No labeled centerline accuracy.',
        'before':metrics(before),'after':metrics(after),'clips':clips,
        'motion_rate_max_abs_delta_deg_s':max(diffs),'speed_benchmark':False,
        'training':json.loads((PROJECT/'models/segformer-b0-turn-scenes-20261108/training_metrics.json').read_text(encoding='utf-8'))}
    (RECORD/'comparison_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    pair_image(RECORD/'before/screenshot_01828.jpg',VERIFIED/'screenshot_01828.jpg',
               RECORD/'第1828帧_优化前后.png','云E29729_2 · 114.30秒 · 同一帧路径对比')
    panels=[]
    for name,frame,title in [('screenshot',1828,'114.30秒：缺边界急弯'),('bend_300',4804,'约300秒：另一处右弯'),
                             ('bend_460',7364,'约460秒：道路转弯'),('bend_780',12484,'约780秒：分割训练留出弯道'),
                             ('bend_1100',17588,'约1100秒：未标注弯道')]:
        a,b=RECORD/'before'/f'{name}_{frame:05d}.jpg',VERIFIED/f'{name}_{frame:05d}.jpg'
        if not a.exists() or not b.exists():continue
        path=RECORD/f'对比_{frame:05d}.png';pair_image(a,b,path,title);panels.append(Image.open(path))
    if panels:
        sheet=Image.new('RGB',(1280,428*len(panels)),'white')
        for i,panel in enumerate(panels):sheet.paste(panel,(0,i*428))
        sheet.save(RECORD/'多弯道_优化前后.png')
        selected=[panels[0]]+([panels[3]] if len(panels)>3 else [])
        compact=Image.new('RGB',(1280,428*len(selected)),'white')
        for i,panel in enumerate(selected):compact.paste(panel,(0,i*428))
        compact.save(RECORD/'关键弯道_前后对比.png')
    video_frames=pair_video('screenshot',RECORD/'截图弯道_优化前后.mp4')
    cap=cv2.VideoCapture(str(RECORD/'before/screenshot.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    combined=cv2.VideoWriter(str(RECORD/'多弯道_优化前后.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,580))
    combined_frames=0
    for name in ['screenshot','bend_078','bend_300','bend_760','bend_780','bend_940','bend_1100']:
        combined_frames+=pair_video(name,None,combined)
    combined.release()
    report=['# 弯道专项优化 v0.9.1','',
            '已完成源码修正、实际微调及连续窗口回放。重新启动根目录“启动软件.cmd”后生效。',
            '当前已打开的旧进程不会自动重载Python模块和模型；本次没有强制关闭用户窗口。','',
            '## 核心结果','',
            f"固定18个窗口共2368帧，含15个弯道窗口及3个普通/直道窗口。截图窗口192帧中，大于64像素的参考路径折返候选由{clips[0]['before']['reference_reversal_gt64px']}帧降至{clips[0]['after']['reference_reversal_gt64px']}帧。",
            '像素阈值对应1280宽录像的5%；它是回钩诊断指标，不能当作车道准确率。',
            '各窗口从指定起点重置历史；累计转向角可能与整段连续播放或短预热跳转不同，前后比较使用相同起点。',
            f"全体窗口中大于192像素的大幅参考路径回钩由{summary['before']['reference_reversal_gt192px']}帧降至{summary['after']['reference_reversal_gt192px']}帧。",
            f"参考路径可用帧：{summary['before']['reference_available']}→{summary['after']['reference_available']}；不可见或无支持时仍可能撤销输出。",
            f"无自交走廊验证：最终非法多边形{summary['after']['invalid_corridor_polygons']}个。",
            f"相同输入窗口的车辆运动偏航速度最大绝对差{summary['motion_rate_max_abs_delta_deg_s']:.9g}°/s；未改动主车辆转向角度算法。",'',
            f"专项模型实际尝试{summary['after']['specialist_attempted_frames']}帧、采用{summary['after']['specialist_adopted_frames']}帧；其余保留原模型或经几何约束处理。",'',
            '| 窗口 | 前/后路径可用帧 | 前/后>64px折返候选 |',
            '|---|---:|---:|']
    for item in clips:
        a,b=item['before'],item['after']
        report.append(f"| {item['clip']} | {a['reference_available']} / {b['reference_available']} | {a['reference_reversal_gt64px']} / {b['reference_reversal_gt64px']} |")
    tr=summary['training']
    report+=['','## 软件检查','',
        f"- 完整测试：{passed.group(1)}项通过，见`tests_release_final.log`。",
        '- 默认GPU、快速、CPU及另外三段录像的源码入口检查通过，见`release_validation.json`。',
        '- GUI完成第1828帧跳转、连续播放及后退跳转，工作线程正常停止。',
        f"- 标准导出{checks['export']['frames']}帧，CSV行数与视频帧数一致，保留专项模型尝试/采用记录。",
        '- 最终界面和标准导出样例位于`release_checks_final/`。','',
        '## 训练及限制','',
        '40张助手视觉复核粗多边形掩膜，24训练/8验证/8测试，按完整弯道分组，12轮，验证集选择第10轮。',
        f"粗标注内部像素的分割代理IoU：验证{tr['baseline_val']['road_iou']:.2%}→{tr['chosen_val']['road_iou']:.2%}，测试{tr['baseline_test']['road_iou']:.2%}→{tr['chosen_test']['road_iou']:.2%}。",
        '边缘11像素不确定带、OSD和选定遮挡不计分；标注不是人工专家真值，全来自同一录像，不是跨路线泛化结论。',
        '上述留出划分仅用于分割网络。固定窗口也用于几何开发和回归，不是完全未参与几何调试的独立测试集。',
        '训练保留19类语义；云E29729_2录像档案加载新B0弯道候选，保留原主模型与独立历史，按当前帧证据择优；其他录像不加载专项模型。默认困难帧保留旧B2复核，快速模式仍跳过B2。原模型文件保留。',
        '有些弯道在边界出画时仍会丢失或缩短中线；S弯可能出现合理的方向反转。未建立道路中线或转向传感器真值，不能宣称实车转向精度。',
        '测试并未逐帧覆盖完整20分钟视频。耗时采集期间有并行诊断任务，不据此宣称速度提升。','',
        '## 文件和复现','',
        '- `before/`：原v0.9.0固定窗口。',
        '- `release_verified/`：最终v0.9.1固定窗口，采用基线+弯道专项候选择优，包含走廊保守平滑与宽度变化约束。',
        '- `第1828帧_优化前后.png`、`关键弯道_前后对比.png`、`多弯道_优化前后.png`：同帧图片对照。',
        f'- `截图弯道_优化前后.mp4`：{video_frames}帧连续对照。',
        f'- `多弯道_优化前后.mp4`：7个弯道连续窗口的{combined_frames}帧对照，约{combined_frames/fps:.1f}秒。',
        '- `dataset/`：原图、粗掩膜、多边形坐标、叠图和来源校验。',
        '- `training.log`及模型目录`training_metrics.json`：实际训练日志和指标。',
        '- `comparison_summary.json`：逐窗口与汇总诊断。',
        '- `修改前/`：被修改旧源码、配置及说明的备份。',
        '- `geometry_only/`、`after/`、`motion_guard_probe/`、`verified/`、`candidate_verified/`、`final/`为中间开发实验；其中直接替换主模型有回归，已弃用；`final/`未跑全，不参与本报告。',
        '- 方法与命令：`01_软件/rural_av_sim/docs/turn_geometry_v091.md`。','']
    (RECORD/'优化报告.md').write_text('\n'.join(report),encoding='utf-8')
    paths=[PROJECT/'ruralav/__init__.py',PROJECT/'ruralav/pipeline.py',PROJECT/'ruralav/export.py',PROJECT/'ruralav/perception/obstacles.py',
        PROJECT/'ruralav/perception/segmentation.py',
        PROJECT/'ruralav/perception/turn_geometry.py',PROJECT/'configs/default.yaml',PROJECT/'tests/test_turn_geometry.py',
        PROJECT/'tools/train_turn_segformer.py',PROJECT/'tools/annotate_turn_scenes.py',PROJECT/'tools/turn_scene_experiment.py',
        PROJECT/'tools/finalize_turn_scene_release.py',PROJECT/'tools/validate_turn_scene_release.py',
        PROJECT/'docs/turn_geometry_v091.md',PROJECT/'README.md',PROJECT.parents[1]/'README_项目总览.md']
    paths+=list((PROJECT/'models/segformer-b0-turn-scenes-20261108').glob('*'))
    manifest=[{'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths if p.is_file()]
    (RECORD/'发布文件校验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('training','clips')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
