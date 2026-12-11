"""Source snapshot with per-member hash and a clean-directory restore check."""
import hashlib,json,sys,tempfile,zipfile
from pathlib import Path
R=Path(__file__).resolve().parent
P=R.parents[1]; APP=P/'01_软件/rural_av_sim'
def sha(b):return hashlib.sha256(b).hexdigest()
def main(version):
    dest=R/f'rural-av-v{version}-source.zip'
    roots=['ruralav','tools','tests','configs','calib','docs','packaging','third_party']
    files=[p for d in roots for p in (APP/d).rglob('*') if p.is_file() and not set(p.parts)&{'__pycache__','.git','.pytest_cache'} and p.suffix not in {'.pyc','.pyo'}]
    files += [APP/x for x in ['.gitignore','main.py','README.md','requirements.txt']]
    files += [*P.glob('*.cmd'), P/'launch.py',P/'verify_archive.py',P/'README_项目总览.md', *APP.parent.glob('*.md')]
    # Bundle the scoring/collection scripts and compact evidence; never weights, raw clips or labels.
    files += list(R.glob('*.py')) + list(R.glob('*.md')) + list(R.glob('*.jpg'))
    files += [R/p for p in ('data/get_clips.py','data/get_labels.py','data/evaluate.py','full_data/get_clips.py',
                            'metrics.json','paired.csv','全程漏配.csv','crossref-recent.json','pubmed-dates.json',
                            'journal-evidence.json','paper_dates.json','tests.log','targeted.log','default.log')]
    files += list((R/'data').glob('*_source.json')) + list((R/'full_data').glob('*_source.json'))
    files += [R/'data/labels/sources.json']
    hashes={}
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            data=p.read_bytes(); name=p.relative_to(P).as_posix();hashes[name]=sha(data);z.writestr(name,data)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(dest) as z:
        assert z.testzip() is None; z.extractall(tmp);assert hashes=={p.relative_to(tmp).as_posix():sha(p.read_bytes()) for p in Path(tmp).rglob('*') if p.is_file()}
        assert f'__version__ = "{version}"' in (Path(tmp)/APP.relative_to(P)/'ruralav/__init__.py').read_text('utf8')
    (R/f'{version}-manifest.json').write_text(json.dumps(dict(zip=dest.name,sha256=sha(dest.read_bytes()),files=hashes),ensure_ascii=False,indent=2),'utf8');print(version,len(hashes),sha(dest.read_bytes()))
if __name__=='__main__':main(sys.argv[1])
