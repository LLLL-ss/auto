"""Prepare offline weak-label experiments. Never fit models or package holdouts."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json,shutil,sys,tempfile,zipfile,subprocess
import cv2
import numpy as np
from build_rural_route_split import AUDIT,DATA,HAZARD,FLAGS,read,write,sha,put,require,encode,SPLIT
from release_privacy import redact
from check_training_release import check
CARLA=DATA/'carla_map_split_v1'
WEAK=CARLA/'train/aws_quick_advanced_annotations_v3_16/weak_road'
# These indices refer only to the ordered 822-row review, not future collections.
SKIP={i:'disputed_shoulder' for i in (152,153,154,155,258,259,319,709,711)}
SKIP.update({191:'road_patch',257:'missing_foreground',284:'edge_and_incomplete',311:'possible_rocks',312:'possible_rocks'})
def save(root,rel,msg):
    put(root/rel,msg.encode('utf8'))
def split(rows):
    return dict(Counter(r.get('weak_split',r.get('split')) for r in rows))
def verify_partitions():
    train=read(CARLA/'train/manifest.csv')
    test=read(CARLA/'test/manifest.csv')
    ids={r['sample_id']:r['map'] for r in train}
    valid={f'Town0{i}'+s for i in (1,2,3,4) for s in ('','_Opt')}
    require(len(ids)==len(train)==16005 and set(ids.values())==valid,'CARLA training pool')
    require(len(test)==18831 and len({r['map'] for r in test})==8 and all(
        r['partition']=='test' and r['map'] not in valid and r['sample_id'] not in ids for r in test),'CARLA holdout')
    require(all(ids[r['sample_id']]==r['map'] for r in read(WEAK/'annotation_manifest.csv')),'CARLA manifest')
    meta={Path(x['image']).name:x for x in read(HAZARD/'annotation_manifest.csv')}
    holdout={p.name for p in (HAZARD/'yolo_sol_big/images/test').glob('*.jpg')}
    require(len(holdout)==334 and all(SPLIT[meta[k]['route_group']]=='holdout' for k in holdout),'obstacle test')
    decisions=read(AUDIT/'obstacle_decisions.csv')
    require(len(decisions)==822 and sum(int(x['accepted']) for x in decisions)==269 and
            all(x['source'] not in holdout and x['route']==meta[x['source']]['route_group'] and
                x['split']==SPLIT[x['route']] for x in decisions),'review overlap')
    for x in decisions:
        idx=int(x['sample_id'][-4:])
        if idx in SKIP:
            require(x['decision'] in ('positive','weak_background') and x['split']=='train',idx)
            x['decision']=SKIP[idx]
    write(AUDIT/'obstacle_final_decisions.csv',decisions)
    return decisions

def run(root):
    decisions=verify_partitions()
    found=json.loads((AUDIT/'privacy.json').read_bytes())
    output={};mixed=[];masked=0
    # Copy only hash-listed files so local previews, caches and private metadata cannot leak in.
    car=root/'road/carla_weak'
    for line in (WEAK/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        digest,rel=line.split('  ',1)
        require((WEAK/rel).resolve().is_relative_to(WEAK.resolve()),rel)
        buf=(WEAK/rel).read_bytes()
        require(sha(buf)==digest,rel);put(car/rel,buf)
    put(car/'SHA256SUMS',(WEAK/'SHA256SUMS').read_bytes())
    cr=read(car/'annotation_manifest.csv')
    for x in cr:
        mixed.append(dict(sample_id=x['sample_id'],split=x['weak_split'],domain='carla',route_group=x['map'],
                          osd='none',image=x['image'],mask=x['mask'],image_sha256=x['image_sha256'],
                          mask_sha256=x['mask_sha256'],provider=x['provider'],**FLAGS))
    for name,where,lab in [('rural_ai','road/rural_ai','mask'),('obstacle','obstacle','label')]:
        base=AUDIT/name
        rows=[]
        for r in read(base/'annotation_manifest.csv'):
            if name=='obstacle' and int(r['sample_id'][-4:]) in SKIP:continue
            im=redact(base/r['image'],r,found)
            boxes=found[r['image_sha256']]
            masked+=bool(boxes)
            r['image_sha256']=sha(im)
            target=(base/r[lab]).read_bytes()
            require(sha(target)==r[lab+'_sha256'],r['sample_id'])
            if boxes and lab=='mask':
                a=cv2.imdecode(np.frombuffer(target,np.uint8),0)
                for x,y,u,v,c in boxes:a[y:v,x:u]=255
                target=encode(a,'.png');r['mask_sha256']=sha(target)
            if boxes and lab=='label':
                for line in target.decode().splitlines():
                    c,x,y,w,h=map(float,line.split())
                    for l,t,u,v,_ in boxes:
                        require((x+w/2)*1280<=l or (x-w/2)*1280>=u or (y+h/2)*720<=t or (y-h/2)*720>=v,'privacy conflict '+r['sample_id'])
            put(root/where/r['image'],im);put(root/where/r[lab],target)
            rows.append(r)
        output[name]=rows
        write(root/where/'annotation_manifest.csv',rows)
    rural=output['rural_ai'];obs=output['obstacle']
    mixed.extend(rural)
    require({r['sample_id'] for r in obs}=={r['sample_id'] for r in decisions if r['decision'] in ('positive','weak_background')},'obstacle audit')
    require({r['sample_id'] for r in rural}=={r['sample_id'] for r in read(AUDIT/'rural_decisions.csv') if r['decision']=='keep'},'rural audit')
    put(root/'obstacle/data.yaml',(AUDIT/'obstacle/data.yaml').read_bytes())
    dest=root/'road/mixed_ai'
    for r in mixed:
        base=car if r['domain']=='carla' else root/'road/rural_ai'
        for key in ('image','mask'):put(dest/r[key],(base/r[key]).read_bytes())
    write(dest/'annotation_manifest.csv',mixed)
    counts=Counter()
    for r in obs:
        for line in (root/'obstacle'/r['label']).read_text().splitlines():
            counts[r['split']+'/'+('rock','debris','object')[int(line.split()[0])]]+=1
    neg=Counter(r['split'] for r in obs if r['kind']=='weak_background')
    a,b,c,e=map(split,(cr,rural,mixed,obs))
    info=dict(version='training_release_v2',human_verified=0,training_ready=False,use_for_control=False,
              road=dict(carla_weak=a,rural_ai=b,mixed_ai=c),
              obstacle=dict(images=e,boxes=dict(counts),weak_background=dict(neg)),
              excluded_test=dict(CARLA=18831,obstacle=334),
              rural_decisions=Counter(x['decision'] for x in read(AUDIT/'rural_decisions.csv')),
              obstacle_decisions=Counter(x['decision'] for x in decisions),extra_privacy_frames=masked)
    save(root,'RELEASE_SUMMARY.json',json.dumps(info,ensure_ascii=False,indent=2))
    save(root,'README.md',f"""# 离线视觉实验数据 v2

仅供弱监督实验。原图、供应商原始回答、录像名映射、异物测试集和 CARLA 后八图留在本地。此处的原图指实拍原始未遮挡版本。先在干净解压目录运行 python check_training_release.py，依赖 Python 3.10+ 和 Pillow。校验后再由训练器生成缓存。

## 选择输入

| 任务与目录 | 训练图 | 内部验证图 | 用法 |
|---|---:|---:|---|
| road/mixed_ai | {c['train']} | {c['val']} | 推荐的混合道路分割实验 |
| road/carla_weak | {a['train']} | {a['val']} | 仅 CARLA 的对照组，含原始复核记录 |
| road/rural_ai | {b['train']} | {b['val']} | 仅实拍的对照组 |
| obstacle/data.yaml | {e['train']} | {e['val']} | 独立 YOLO 异物检测实验 |

mixed_ai 已包含前两个单来源集合的全部入选数据，三个目录不要叠加。每个分割目录含 train 和 val，各有 images 和 masks。掩膜 0 为非路面，1 为道路，255 为忽略。用最近邻缩放掩膜，保留 0 类，在损失和指标中排除 255。道路表面不等于本车道，也不能作为车辆控制指令。

## 来源与划分

- CARLA 的 16,005 帧经初标、去重、复审后选用 257 对。Town02、03、04 以及同名 Opt 供训练，Town01 和 Town01_Opt 供内部验证。Town05、06、07、10HD 及对应 Opt 共 18,831 帧独立测试。CARLA 附带的 150 个目标框未穷尽画面目标，不并入异物检测。
- 实拍使用相同视频 SHA-256 和邻近帧推断路段，R1、R3a 供训练，R3b 作内部验证，R2、R3c 全部留出。原始道路候选 156 张，留出 30 张，路段交界 1 张、画面无效 4 张和模型分歧大 43 张均排除。分割保留 advanced 多边形与本地 SegFormer B2 和镜像 B0 共同支持的像素，争议、遮挡和边缘设为 255。局部道路有缺标，不能把忽略像素当作背景。
- 异物原始测试 334 张留在本地。训练与内部验证共 822 张，经 sol 提议、advanced 复核，从 577 框中接受 269 框。再按原提议与复核框 IoU 至少 0.35、尺寸、截断、遮挡、重复及画面复查筛选。冲突帧整图隔离。仅从 sol 和 terra 都无框的均匀抽帧里选用弱背景，训练 {neg['train']} 张，验证 {neg['val']} 张。空标签仍可能漏标。
- 最终训练框 {sum(v for k,v in counts.items() if k.startswith('train/'))} 个，内部验证框 {sum(v for k,v in counts.items() if k.startswith('val/'))} 个。0 rock 为单块落石，1 debris 为堆积物，2 object 为其他实物。object 仅 {counts['train/object']} 个训练框，验证无该类。框仅覆盖已提议目标，近邻帧存在类别分歧。先做小规模对照，不据此报告正式检测精度。
- 实拍文件名使用匿名编号。已遮盖记录仪顶部、右上、底部坐标及适用的侧边提示。另对 {masked} 帧中本地模型检测到的车辆和人物相关区域做像素化，可能漏检。不要公开分发。

## 实验与限制

实拍仅 3 张分割验证图，检测验证也集中在同一次行程，不能代表独立泛化。报告时分开列 CARLA 与实拍、道路 IoU 和各类检测召回，同时记录忽略比例。比较单来源与混合版时固定初始化、训练步数、随机种子和评估流程。保留后八图与实拍留出段，仅在配置固定后做最终评估，不参与调参。所有运行模式复用相同的视觉流程和权重，不为 CARLA 单独调阈值。

道路与异物为 AI 弱标注，人工确认数为 0。human_verified、training_ready、use_for_control 均为 false。原正式训练入口仍有审核要求。数据包不含训练程序、权重或实车测试成绩，未验证双昇腾运行。双目数据另见独立压缩包 stereo_v2.zip。不要使用旧版 v1 包。
""")
    put(root/'check_training_release.py',Path(__file__).with_name('check_training_release.py').read_bytes())
    save(root,'SHA256SUMS',''.join(f'{sha(p.read_bytes())}  {p.relative_to(root).as_posix()}\n' for p in sorted(root.rglob('*')) if p.is_file()))
    print(json.dumps(check(root),indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    dst=ap.parse_args().out
    dst.mkdir(exist_ok=True,parents=True)
    target=DATA/'training_release_v2'
    archive=dst/'training_release_v2.zip'
    require(not target.exists() and not archive.exists(),'release already exists. Use a new version.')
    with tempfile.TemporaryDirectory(dir=DATA,prefix='v2_stage_') as stage:
        root=Path(stage)/target.name
        run(root)
        tmp=Path(stage)/archive.name
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p in sorted(root.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(root.parent).as_posix())
        extracted=Path(stage)/'extract'
        with zipfile.ZipFile(tmp) as z:z.extractall(extracted)
        sample=extracted/root.name
        subprocess.run([sys.executable,'-B',str(sample/'check_training_release.py')],cwd=stage,check=True)
        subprocess.run([sys.executable,'-B',str(sample/'road/carla_weak/check_weak_road.py')],cwd=stage,check=True)
        digest=sha(tmp.read_bytes())
        shutil.copyfile(tmp,archive)
        require(sha(archive.read_bytes())==digest,'archive copy')
        save(dst,archive.name+'.sha256',digest+'  '+archive.name+'\n')
        root.rename(target)
        print(target,archive.stat().st_size,digest)
if __name__=='__main__':main()
