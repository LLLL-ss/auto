"""Portable read-only sanity and integrity checks. Requires Python 3.10+ and Pillow."""
from collections import Counter
from pathlib import Path
import csv,hashlib,json,sys,math
from PIL import Image

def require(condition,msg):
    if not condition: raise ValueError(str(msg))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def directory(root):
    return {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
def files(root):
    names=set()
    for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        value,rel=line.split('  ',1)
        p=root/rel
        require(p.resolve().is_relative_to(root.resolve()) and rel not in names and digest(p)==value,rel)
        names.add(rel)
    require(directory(root)==names|{'SHA256SUMS'},'extra or missing files, check a clean extraction')
    return len(names)
def real(r,im,lab=None):
    require(r['osd'] in ('turn','base') and im.size==(1280,720) and not im.getexif(),r['sample_id'])
    require({'R1':'train','R3a':'train','R3b':'val'}[r['route_group']]==r['split'],r)
    bars=[(0,0,1280,96),(1024,80,1280,144),(0,616,544,720)]
    if r['osd']=='turn':bars.append((0,272,240,352))
    for x,y,u,v in bars:
        inside=(x+4,y+4,u-4,v-4)
        require(all(12<=a<=b<=24 for a,b in im.crop(inside).getextrema()),r['sample_id']+' OSD')
        if lab is not None:require(lab.crop((x,y,u,v)).getextrema()==(255,255),r['sample_id']+' OSD mask')
    return bars
def flags(row):
    for k in ('human_verified','training_ready','use_for_control'):
        require(row[k].lower()=='false',k)
def check(root):
    n=files(root)
    summary=json.loads((root/'RELEASE_SUMMARY.json').read_bytes())
    require(summary['training_ready'] is summary['use_for_control'] is False and summary['human_verified']==0,'provenance')
    require(summary['excluded_test']=={'CARLA':18831,'obstacle':334},'sealed data')
    images={};source={};report={}
    for name in ('carla_weak','rural_ai','mixed_ai'):
        base=root/'road'/name
        if name=='carla_weak':files(base)
        entries=rows(base/'annotation_manifest.csv')
        seen={};counts=Counter();expected=set()
        for r in entries:
            flags(r)
            s=r.get('weak_split',r.get('split'));sid=r['sample_id']
            require(s in ('train','val') and sid not in seen and r['annotation_status']=='ai_visual_checked',sid)
            require(r['image']==f'{s}/images/{sid}.jpg' and r['mask']==f'{s}/masks/{sid}.png',sid)
            jpg=base/r['image'];png=base/r['mask']
            require(digest(jpg)==r['image_sha256'] and digest(png)==r['mask_sha256'],sid)
            with Image.open(jpg) as im, Image.open(png) as lab:
                im.load();lab.load()
                require(im.mode=='RGB' and im.size==lab.size and lab.mode=='L',sid)
                hist=lab.histogram()
                require(min(hist[0],hist[1],hist[255])>0 and sum(hist[2:255])==0,sid)
                if 'map' in r or r.get('domain')=='carla':
                    group=r.get('map',r.get('route_group'))
                    require(group in {f'Town0{i}'+v for i in range(1,5) for v in ('','_Opt')} and
                            sid.startswith(group.lower()+'-') and s==('val' if group.startswith('Town01') else 'train') and
                            im.size==(640,480) and r.get('partition','train')=='train',sid)
                    if 'map' in r:require(name=='carla_weak' and digest(base/r['label'])==r['label_sha256'],sid)
                else:
                    require(r['domain']=='real_rural' and sid.startswith('rural_'),sid)
                    real(r,im,lab);group=r['route_group']
            seen[sid]=(s,group,r['image_sha256'],r['mask_sha256'])
            require(images.setdefault(r['image_sha256'],s)==s,'cross-split duplicate '+sid)
            counts[s]+=1;expected.update([r['image'],r['mask']])
        require(len({v[2] for v in seen.values()})==len(seen) and min(counts['train'],counts['val'])>0,name)
        if name=='mixed_ai':require(seen==source,'mixed inputs are not the exact source union')
        else:
            require(not set(seen)&set(source),'reused ID')
            source.update(seen)
        actual={p for p in directory(base) if p.startswith(('train/','val/')) and '/labels/' not in p}
        require(actual==expected and counts==summary['road'][name],name)
        report[name]=dict(counts)
    base=root/'obstacle';expected={'annotation_manifest.csv','data.yaml'}
    require((base/'data.yaml').read_text(encoding='utf8').splitlines()==[
        'train: images/train','val: images/val','names:','  0: rock','  1: debris','  2: object'],'portable YOLO classes')
    counts=Counter();boxes=Counter();bg=Counter();seen=set()
    for r in rows(base/'annotation_manifest.csv'):
        flags(r)
        sid=r['sample_id'];s=r['split']
        require(s in ('train','val') and sid.startswith('obs_') and r['image_sha256'] not in seen,sid)
        require(r['image']==f'images/{s}/{sid}.jpg' and r['label']==f'labels/{s}/{sid}.txt',sid)
        for key in ['image','label']:
            require(digest(base/r[key])==r[key+'_sha256'],sid)
            expected.add(r[key])
        seen.add(r['image_sha256'])
        require(images.setdefault(r['image_sha256'],s)==s,'cross-split duplicate '+sid)
        with Image.open(base/r['image']) as im:
            im.load();bars=real(r,im)
        lines=(base/r['label']).read_text(encoding='ascii').splitlines()
        require(len(lines)==int(r['boxes']) and len(lines)==len(set(lines)),sid)
        if lines:require(r['kind']=='positive' and r['annotation_status']=='ai_visual_checked',sid)
        else:
            require(r['kind']=='weak_background' and r['annotation_status']=='ai_weak_background',sid)
            bg[s]+=1
        for line in lines:
            c,*a=line.split()
            x,y,w,h=map(float,a)
            require(c in ('0','1','2') and all(math.isfinite(v) for v in (x,y,w,h)) and
                    0<w<=1 and 0<h<=1 and w/2<=x<=1-w/2 and h/2<=y<=1-h/2,sid)
            for l,t,u,v in bars:
                require((x+w/2)*1280<=l+.001 or (x-w/2)*1280>=u-.001 or
                        (y+h/2)*720<=t+.001 or (y-h/2)*720>=v-.001,sid+' OSD overlap')
            boxes[s+'/'+('rock','debris','object')[int(c)]]+=1
        counts[s]+=1
    require(directory(base)==expected,'YOLO files')
    report['obstacle']=dict(images=dict(counts),boxes=dict(boxes),weak_background=dict(bg))
    require(report['obstacle']==summary['obstacle'] and all(counts[s]>bg[s] for s in ('train','val')),'YOLO counts')
    require(not any('test' in Path(p).parts or p.endswith('.cache') for p in directory(root)),'test or cache directory')
    return dict(verified_files=n,**report)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    if root.name=='CARLA':root=root.parent/'datasets/training_release_v2'
    print(json.dumps(check(Path(sys.argv[1]) if len(sys.argv)>1 else root),indent=2))
