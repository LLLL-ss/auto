from pathlib import Path
import hashlib,json,re,zipfile
R=Path(__file__).resolve().parent;P=R.parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=json.loads((R/'0.31.2-manifest.json').read_text('utf8'));z=R/m['zip'];assert sha(z)==m['sha256'];old=json.loads((R.parent/'远车比例验证_v0.31.1_20261120/0.31.1-manifest.json').read_text('utf8'));changes={k:('added' if k not in old['files'] else 'modified') for k,v in m['files'].items() if old['files'].get(k)!=v};assert not set(old['files'])-set(m['files']);
with zipfile.ZipFile(z) as a:
 assert a.testzip() is None and set(a.namelist())==set(m['files']);assert all(hashlib.sha256(a.read(f)).hexdigest()==h==sha(P/f) for f,h in m['files'].items())
for p in [R/'说明.md',R/'近期一区论文.md',P/'README_项目总览.md',P/'01_软件/使用说明.md',P/'01_软件/rural_av_sim/README.md']:
 text=p.read_text('utf8') if p.parent==R else '\n'.join(p.read_text('utf8').splitlines()[:4]);
 for url in re.findall(r'\[[^\]]*\]\(([^)]+)\)',text):
  if '://' not in url: assert (p.parent/url).exists(),(p,url)
for s in sorted((R/'四段新视频').glob('*_source.json')):
 k=s.name[:4];h=json.loads(s.read_text('utf8'))['mp4_sha256'];assert sha(R/'四段新视频'/f'KITTI_{k}.mp4')==h
 for a in ['old','normal','detail']:
  params=json.loads((R/'fresh'/a/k/'runtime.json').read_text('utf8'));assert params['video_sha256']==h and params['device']=='cuda';assert params['imgsz']==(1280 if a=='detail' else 832)
 for f in ['frames.csv','objects.csv']:assert sha(R/'fresh/old'/k/f)==sha(R/'fresh/normal'/k/f)
assert sha(R/'cli-0059-final.jsonl')==sha(R/'case/normal/0059/detector.jsonl');assert '1678 passed, 1 xfailed' in (R/'全量测试_发布版.log').read_text('utf8');meta=json.loads(next((R/'命令行导出').rglob('meta.json')).read_text('utf8'));assert meta['pipeline']['obstacle_tracking']['imgsz']==1280;files={p.relative_to(R).as_posix():sha(p) for p in sorted(R.rglob('*')) if p.is_file() and not {'chunks','reference_code','__pycache__'}.intersection(p.relative_to(R).parts) and p.name!='证据索引.json'}; (R/'证据索引.json').write_text(json.dumps(dict(release_sha256=m['sha256'],changes=changes,artifacts=files),indent=2,ensure_ascii=False),'utf8');print('verified',len(files),'artifacts;',len(m['files']),'sources; changes',len(changes))
