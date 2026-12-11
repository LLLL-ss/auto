"""Create a source-only versioned release and independently verify an extracted restore."""
import hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
R=Path(__file__).resolve().parent;P=R.parents[1];APP=P/'01_软件/rural_av_sim'; VERSION='0.31.4'
def sha(b):return hashlib.sha256(b).hexdigest()

def main():
    dest=R/f'rural-av-v{VERSION}-source.zip';manifest=R/f'{VERSION}-manifest.json'
    if dest.exists() or manifest.exists():raise FileExistsError('A release with this version already exists')
    roots=('ruralav','tools','tests','configs','calib','docs','packaging','third_party')
    files={p for d in roots for p in (APP/d).rglob('*') if p.is_file() and not set(p.parts)&{'__pycache__','.git','.pytest_cache'} and p.suffix not in {'.pyc','.pyo'}}
    files.update(APP/x for x in ('.gitignore','main.py','README.md','requirements.txt'));files.update(P.glob('*.cmd'));files.update(APP.parent.glob('*.md'));files.update(P/x for x in ('launch.py','README_项目总览.md','verify_archive.py'))
    for pat in ('*.py','*.md','*.jpg','*.csv','*.json'):files.update(p for p in R.glob(pat) if not p.name.endswith('-manifest.json'))
    for k in ('0035','0039','0046','0052'):files.add(R/'data'/f'{k}_source.json')
    files.update((R/'data').glob('*.py'));files.add(R/'data/labels/sources.json');files.update(R/x for x in ('tests.log','targeted.log'))
    dig={};old=R.parent/'车辆跟踪四片验证_v0.31.3_20261121';m=json.loads((old/'0.31.3-manifest.json').read_text('utf8'));assert sha((old/m['zip']).read_bytes())==m['sha256']
    with tempfile.TemporaryDirectory(dir=R) as temp:
        tmp=Path(temp);zpath=tmp/'candidate.zip';restore=tmp/'restore'
        with zipfile.ZipFile(zpath,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in sorted(files):
                name=p.relative_to(P).as_posix();b=p.read_bytes();dig[name]=sha(b);z.writestr(name,b)
        with zipfile.ZipFile(zpath) as z:
            assert z.testzip() is None;z.extractall(restore)
        assert dig=={p.relative_to(restore).as_posix():sha(p.read_bytes()) for p in restore.rglob('*') if p.is_file()}
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1');env.pop('RURALAV_RESOURCE_DIR',None)
        smoke="from ruralav import __version__; from ruralav.config import load_config; from ruralav.perception.track_width import observed_vehicle_edges as f; import numpy as np; assert __version__=='0.31.4' and not load_config()['obstacles']['observed_vehicle_width']; assert f((55,31,100,72),np.array([[30,30,130,70,.91,2]]),0,{2:'car'},(160,256))==(30.,31.,130.,72.);print(__version__)"
        verified=subprocess.check_output([sys.executable,'-c',smoke],cwd=restore/APP.relative_to(P),env=env,text=True).strip();assert verified==VERSION
        h=sha(zpath.read_bytes());zpath.rename(dest)
    manifest.write_text(json.dumps(dict(version=VERSION,zip=dest.name,sha256=h,file_count=len(dig),restore_test='clean extract; all file SHA-256; import version and default configuration; example width correction',previous_zip_sha256=m['sha256'],files=dig),indent=2,ensure_ascii=False),'utf8');print(f'{VERSION}: {len(dig)} files; {dest.stat().st_size} bytes; SHA-256 {h}')
if __name__=='__main__':main()
