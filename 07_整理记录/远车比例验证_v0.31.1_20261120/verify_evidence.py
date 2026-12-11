"""Check release ZIP, linked evidence files, and fresh source-video digests; fingerprint inputs/results."""
from pathlib import Path
import re,json,hashlib,zipfile
R=Path(__file__).resolve().parent;P=R.parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((R/'0.31.1-manifest.json').read_text('utf8'));assert sha(R/m['zip'])==m['sha256'];
with zipfile.ZipFile(R/m['zip']) as z:
 assert z.testzip() is None and set(z.namelist())==set(m['files']);assert all(hashlib.sha256(z.read(p)).hexdigest()==v==sha(P/p) for p,v in m['files'].items())
for p in [R/'说明.md',R/'近期一区文献.md',P/'README_项目总览.md',P/'01_软件/使用说明.md',P/'01_软件/rural_av_sim/README.md']:
 text=p.read_text('utf8') if p.parent==R else '\n'.join(p.read_text('utf8').splitlines()[:4]);
 for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',text):
  if '://' not in link:assert (p.parent/link).exists(),(p,link)
for source in (R/'fresh_data').glob('*_source.json'):
 k=source.name[:4];assert sha(R/'fresh_data'/f'KITTI_{k}.mp4')==json.loads(source.read_text('utf8'))['mp4_sha256']
inputs={};base=R.parent/'四序列验证_v0.31.0_20261120/KITTI';hold=R.parent/'四视频测距证据_v0.30.0_20261120/KITTI';
for folder in [base,hold]:
 for p in sorted([*folder.glob('KITTI_*.mp4'),*folder.glob('*_source.json'),*folder.glob('evaluate.py'),*folder.glob('labels/*')]):
  if p.is_file():inputs[str(p.relative_to(P))]=sha(p)
for p in (base/'geometry').rglob('*'):
 if p.is_file():inputs[str(p.relative_to(P))]=sha(p)
files={p.relative_to(R).as_posix():sha(p) for p in sorted(R.rglob('*')) if p.is_file() and not {'chunks','old_code','__pycache__'}.intersection(p.relative_to(R).parts) and p.name!='证据索引.json'};(R/'证据索引.json').write_text(json.dumps({'release':m['sha256'],'prior_evidence_relative_to_project':inputs,'evidence_files':files},indent=2,ensure_ascii=False),'utf8');print('verified',len(m['files']),'source files;',len(files),'evidence files;',len(inputs),'prior inputs/results')
