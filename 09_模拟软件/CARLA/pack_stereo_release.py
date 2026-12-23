"""Export precisely the files addressed by the stereo training loader. CPU only."""
import csv, hashlib, io, json, sys, os, zipfile, argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
PROJECT=Path(__file__).resolve().parents[2]
DATA=PROJECT/'datasets'
sys.path.insert(0,str(PROJECT/'01_软件/rural_av_sim/tools/stereo'))
import stereo_data as sd

def check(ok, msg):
    if not ok: raise ValueError(msg)

def generate():
    for group, fn, n in [('kitti2015',sd.kitti2015,200),('kitti2012',sd.kitti2012,194),
                         ('vkitti2',sd.vkitti2,21260),('sceneflow_driving',sd.sceneflow_driving,4400)]:
        samples=fn(str(DATA))
        check(len(samples)==n,group)
        for s in samples:
            row={k:s[k] for k in ('dataset','name','gt_kind','fx','baseline','sparse')}
            row['stage']='synth'
            row['split']='train'
            paths={k:Path(s[k]) for k in ('left','right','gt')}
            if group.startswith('kitti'):
                i=int(paths['left'].stem.split('_')[0])
                row['stage']='kitti'
                if group=='kitti2015' and i%sd.KITTI2015_VAL_EVERY==0: row['split']='val'
                paths['calib']=paths['left'].parent.parent/('calib_cam_to_cam' if group=='kitti2015' else 'calib')/f'{i:06d}.txt'
            for prior in ['priors','priors_616x1064']:
                paths[prior]=Path(sd.prior_path(str(DATA/prior),s))
            for k in ['left','right','gt','calib','priors','priors_616x1064']:
                row[k]=paths[k].relative_to(DATA).as_posix() if k in paths else ''
            yield row,paths

def decode(args):
    row,paths=args
    content={k:p.read_bytes() for k,p in paths.items()}
    def img(k):
        a=cv2.imdecode(np.frombuffer(content[k],np.uint8),cv2.IMREAD_UNCHANGED if k=='gt' else cv2.IMREAD_COLOR)
        check(a is not None,paths[k])
        return a
    left=img('left')
    height,width=left.shape[:2]
    row.update(width=width,height=height)
    check(left.shape==(height,width,3) and img('right').shape==left.shape,paths['left'])
    if row['gt_kind']=='pfm':
        f=io.BytesIO(content['gt'])
        check(f.readline().strip()==b'Pf' and [int(x) for x in f.readline().split()]==[width,height],paths['gt'])
        order='<f4' if float(f.readline())<0 else '>f4'
        gt=np.frombuffer(content['gt'],dtype=order,offset=f.tell()).reshape(height,width)
        check(np.any((np.abs(gt)>0)&np.isfinite(gt)),paths['gt'])
    else:
        gt=img('gt')
        check(gt.shape==(height,width) and gt.dtype==np.uint16 and np.any(gt),paths['gt'])
    for k in ['priors','priors_616x1064']:
        prior=np.load(io.BytesIO(content[k]),allow_pickle=False)
        check(prior.shape==(height//2,width//2) and prior.dtype==np.float16 and
              np.any((prior>0.1)&np.isfinite(prior)),paths[k])
    return row,[(row[k],buf,hashlib.sha256(buf).hexdigest()) for k,buf in content.items()]

def main(out):
    out.mkdir(exist_ok=True,parents=True)
    target=out/'stereo_v2.zip'
    tmp=target.with_suffix('.zip.partial')
    check(not target.exists(),target)
    manifests=io.StringIO(newline='')
    hashes={};counts=Counter();lefts={}
    def add(key,b,h=None):
        check(key not in hashes,key)
        hashes[key]=h or hashlib.sha256(b).hexdigest()
        z.writestr('stereo_v2/'+key,b)
    with zipfile.ZipFile(tmp,'w',allowZip64=True) as z,ThreadPoolExecutor(6) as pool:
        tasks=deque()
        def drain():
            row,files=tasks.popleft().result()
            nonlocal writer
            if writer is None:
                writer=csv.DictWriter(manifests,fieldnames=list(row));writer.writeheader()
            writer.writerow(row)
            a=files[0][2]
            check(lefts.setdefault(a,row['split'])==row['split'],row['name'])
            counts[row['dataset']+'/'+row['split']]+=1
            for k,b,h in files: add(k,b,h)
        writer=None
        for i,item in enumerate(generate(),1):
            tasks.append(pool.submit(decode,item))
            if len(tasks)>16: drain()
            if i%2000==0:print(i,round(z.fp.tell()/2**30,2),'GiB',flush=True)
        while tasks:drain()
        check(sum(counts.values())==26054 and counts['kitti2015/val']==40,counts)
        for name,data in {
            'samples.csv':manifests.getvalue(),
            'summary.json':json.dumps(dict(samples=sum(counts.values()),counts=dict(counts),payload_files=len(hashes),unique_left_files=len(lefts)),indent=2),
            'README.md':"""# 双目深度数据 v2

解压后将 stereo_v2 所在的目录本身（包含 samples.csv、kitti_stereo、vkitti2 等）指定为 --data。路径均相对于该目录。每对图都有左、右、深度或视差真值、两种 Metric3D 深度先验。KITTI 另带逐帧标定。两套先验对应同一图，样本数只算一次。

沿用项目 stereo_data.py 的索引。合成阶段为 vKITTI2 的 21,260 对和 SceneFlow Driving 的 4,400 对。微调阶段为 KITTI 2012 的 194 对和 2015 的 160 对。KITTI 2015 中编号为 5 的倍数的 40 对只做验证。合成阶段的 KITTI 整体评估不可当作微调后的独立测试。不要再随机拆分相邻帧。

校验可在本目录执行 sha256sum -c SHA256SUMS。数据不含训练权重、原下载压缩包或 CARLA 测试图。仅限按原数据源授权范围使用。原训练器依赖 CUDA，本包未做昇腾适配或训练。
"""}.items():
            buf=data.encode('utf8')
            (out/name).write_bytes(buf)
            add(name,buf)
        listing=''.join(f'{v}  {k}\n' for k,v in hashes.items()).encode()
        (out/'SHA256SUMS').write_bytes(listing)
        z.writestr('stereo_v2/SHA256SUMS',listing)
    print('verifying all entries',counts,flush=True)
    with zipfile.ZipFile(tmp) as z:
        check(len(z.namelist())==len(hashes)+1 and z.read('stereo_v2/SHA256SUMS')==listing,'archive index')
        for k,v in hashes.items():
            check(hashlib.sha256(z.read('stereo_v2/'+k)).hexdigest()==v,k)
    digest=hashlib.sha256()
    with tmp.open('rb') as f:
        for buf in iter(lambda:f.read(8*1024*1024),b''):digest.update(buf)
    tmp.rename(target)
    (target.parent/(target.name+'.sha256')).write_text(digest.hexdigest()+'  '+target.name+'\n',encoding='ascii')
    print(target,target.stat().st_size,digest.hexdigest())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    main(ap.parse_args().out)
