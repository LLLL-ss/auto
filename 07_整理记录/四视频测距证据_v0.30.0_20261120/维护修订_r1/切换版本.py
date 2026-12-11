"""Switch ONLY the files changed by this release. Dry run by default."""
from pathlib import Path
import argparse, hashlib, json, os, tempfile, zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent.parent
MANIFEST = json.loads((HERE/'版本清单.json').read_text('utf-8'))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def switch(target, project, apply=False):
    meta=MANIFEST['archives'][target]; archive=HERE/meta['zip']
    if digest(archive.read_bytes()) != meta['sha256']: raise ValueError('备份文件校验失败')
    app=project/'01_软件'/'rural_av_sim'; work=[]
    with zipfile.ZipFile(archive) as z:
        for name,pair in MANIFEST['changes'].items():
            dest=app/name
            if not dest.resolve().is_relative_to(app.resolve()): raise ValueError('目标不在软件目录内')
            work.append((dest,pair,z.read(name) if pair[target] else None))
    work.append((project/'README_项目总览.md',MANIFEST['overview'],(HERE/('项目总览_修改'+('前' if target=='before' else '后')+'.md')).read_bytes()))
    work.append((project/'01_软件'/'使用说明.md',MANIFEST['guide'],(HERE/('软件说明_修改'+('前' if target=='before' else '后')+'.md')).read_bytes()))
    plan=[]
    for dest,pair,data in work:
        if dest.is_symlink(): raise ValueError(f'不修改符号链接：{dest}')
        old=digest(dest.read_bytes()) if dest.is_file() else None
        if (digest(data) if data is not None else None)!=pair[target]: raise ValueError(f'备份内容错误：{dest}')
        if old==pair[target]: continue
        if old not in pair.values(): raise ValueError(f'检测到其他修改；未执行切换：{dest}')
        plan.append((dest,data))
    for dest,data in plan:
        print(('移除本版新增文件 ' if data is None else '替换 ')+str(dest.relative_to(project)))
        if apply:
            if data is None: dest.unlink()
            else:
                with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
                    tmp=Path(f.name);f.write(data)
                try: os.replace(tmp,dest)
                finally: tmp.unlink(missing_ok=True)
    return len(plan)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('version',choices=['0.30.0','0.30.0+r1']);a.add_argument('--apply',action='store_true');opts=a.parse_args()
    changed=switch('before' if opts.version=='0.30.0' else 'after',PROJECT,opts.apply)
    print(f'{changed} 项；'+('已执行' if opts.apply else '仅预览，未更改文件。关闭软件后加 --apply 才会执行。'))
if __name__=='__main__': main()
