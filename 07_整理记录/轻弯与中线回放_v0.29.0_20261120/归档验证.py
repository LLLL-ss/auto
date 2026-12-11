"""Build per-file manifests, compare the active software and test both restore directions in a disposable copy."""
from pathlib import Path
import zipfile,hashlib,json,tempfile,shutil,importlib
r=Path(__file__).resolve().parent
h=lambda data:hashlib.sha256(data).hexdigest()

def report(name,obj): (r/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2), encoding='utf-8')

def main():
    stages={};files={}
    for stage,name,version in [('before','v0.28.0_修改前.zip','0.28.0'),('after','v0.29.0_修改后.zip','0.29.0')]:
        with zipfile.ZipFile(r/name) as z:
            assert z.testzip() is None
            assert f'__version__ = "{version}"' in z.read('ruralav/__init__.py').decode('utf-8')
            files[stage]={n:h(z.read(n)) for n in z.namelist()}
        stages[stage]=dict(version='v'+version,zip=name,sha256=h((r/name).read_bytes()),count=len(files[stage]))
        report('源码打包_'+stage+'.json',{**stages[stage],'files':files[stage]})
    changes={n:{k:files[k].get(n) for k in files} for n in sorted(set(files['before'])|set(files['after'])) if files['before'].get(n)!=files['after'].get(n)}
    report('版本清单.json',{'archives':stages,'changes':changes,'overview':{k:h((r/f'项目总览_修改{s}.md').read_bytes()) for k,s in [('before','前'),('after','后')]}})
    m=importlib.import_module('切换版本');a=m.PROJECT/'01_软件'/'rural_av_sim'
    assert all(h((a/n).read_bytes())==v for n,v in files['after'].items());print('活动软件与修改后 ZIP 全部逐文件一致')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);app=p/'01_软件'/'rural_av_sim'
        with zipfile.ZipFile(r/stages['after']['zip']) as z:z.extractall(app)
        shutil.copyfile(r/'项目总览_修改后.md',p/'README_项目总览.md')
        for stage in ['before','after']:
            m.switch(stage,p,True);assert set(files[stage])=={f.relative_to(app).as_posix() for f in app.rglob('*') if f.is_file()}
            assert all(h((app/n).read_bytes())==v for n,v in files[stage].items());assert m.switch(stage,p)==0
            print(stages[stage]['version'],len(files[stage]),'文件清单和 SHA-256 匹配',stages[stage]['sha256'])
        (app/'ruralav/config.py').write_bytes(b'# local edit\n')
        try:m.switch('before',p,True)
        except ValueError:assert (app/'ruralav/__init__.py').read_bytes()==(a/'ruralav/__init__.py').read_bytes();print('存在未知修改时：写入前拒绝切换')
        else:raise AssertionError('冲突保护失败')
if __name__=='__main__':main()
