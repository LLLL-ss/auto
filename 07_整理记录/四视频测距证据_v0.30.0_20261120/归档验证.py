"""Package the active source, audit every entry and exercise rollback/restore in a temporary tree."""
from pathlib import Path
import hashlib,importlib,json,shutil,tempfile,zipfile,subprocess,sys,os
R=Path(__file__).resolve().parent;P=R.parent.parent;APP=P/'01_软件/rural_av_sim'
def digest(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):d.update(b)
    return d.hexdigest()
def save(name,obj): (R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def main():
    old=R/'v0.29.0_修改前.zip';new=R/'v0.30.0_修改后.zip';roots=['ruralav','tests','tools','docs','calib','configs','packaging','third_party'];names={f.relative_to(APP).as_posix() for top in roots for f in (APP/top).rglob('*') if f.is_file() and not {'__pycache__','.pytest_cache'}.intersection(f.parts) and f.suffix not in ('.pyc','.pyo')};names.update(['.gitignore','README.md','main.py','requirements.txt'])
    if not new.exists():
        with zipfile.ZipFile(new,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for name in sorted(names):z.write(APP/name,name)
    files={};archives={}
    for stage,version,zfile in [('before','0.29.0',old),('after','0.30.0',new)]:
        with zipfile.ZipFile(zfile) as z:
            assert z.testzip() is None and f'__version__ = "{version}"' in z.read('ruralav/__init__.py').decode('utf8');files[stage]={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
        archives[stage]={'version':version,'zip':zfile.name,'count':len(files[stage]),'sha256':digest(zfile)};save('源码打包_'+stage+'.json',dict(**archives[stage],files=files[stage]))
    assert files['after']=={n:digest(APP/n) for n in names};print('active == after ZIP (every member):',archives['after'],flush=True)
    changes={n:{k:v.get(n) for k,v in files.items()} for n in sorted(set().union(*files.values())) if files['before'].get(n)!=files['after'].get(n)}
    doc=lambda prefix:{k:digest(R/f'{prefix}_修改{side}.md') for k,side in [('before','前'),('after','后')]}
    save('版本清单.json',dict(archives=archives,changes=changes,overview=doc('项目总览'),guide=doc('软件说明')));m=importlib.import_module('切换版本');assert m.switch('after',P)==0
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);app=root/'01_软件'/'rural_av_sim'
        with zipfile.ZipFile(new) as z:z.extractall(app)
        shutil.copyfile(R/'项目总览_修改后.md',root/'README_项目总览.md');shutil.copyfile(R/'软件说明_修改后.md',root/'01_软件/使用说明.md')
        for stage in ['before','after']:
            m.switch(stage,root,True);actual={f.relative_to(app).as_posix():digest(f) for f in app.rglob('*') if f.is_file()};assert actual==files[stage] and m.switch(stage,root)==0;print('verified restored',stage,len(actual),flush=True)
        env=dict(os.environ,RURALAV_RESOURCE_DIR=str(APP),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',QT_QPA_PLATFORM='offscreen');subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider','tests/test_range_evidence.py'],cwd=app,env=env,check=True)
        conflict=app/'ruralav/types.py';conflict.write_text('# local change',encoding='utf8')
        try:m.switch('before',root,True)
        except ValueError:assert (app/'ruralav/__init__.py').read_bytes()==(APP/'ruralav/__init__.py').read_bytes();print('unknown local changes protected',flush=True)
        else:raise AssertionError('no conflict protection')
    shared=[f for f in (APP/'models').rglob('*') if f.is_file()]+list((P/'02_原始数据/行车录像').glob('*.mp4'))+list(P.glob('*.cmd'))+list(P.glob('*.py'));save('共用资源_SHA256.json',{f.relative_to(P).as_posix():digest(f) for f in shared}); print('external asset hashes:',len(shared),flush=True)
if __name__=='__main__':main()
