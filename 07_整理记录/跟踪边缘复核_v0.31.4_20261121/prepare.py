from pathlib import Path
import hashlib,json,zipfile
R=Path(__file__).resolve().parent;P=R.parents[1];old=R.parent/'车辆跟踪四片验证_v0.31.3_20261121';m=json.loads((old/'0.31.3-manifest.json').read_text('utf8'));h=lambda b:hashlib.sha256(b).hexdigest();assert h((old/m['zip']).read_bytes())==m['sha256'];bad=[s for s,v in m['files'].items() if not (P/s).is_file() or h((P/s).read_bytes())!=v];print('workspace changes versus baseline:', bad);local=R/'reference_code'
with zipfile.ZipFile(old/m['zip']) as arc:
 for s,v in m['files'].items():
  if s.startswith('01_软件/rural_av_sim/ruralav/'):
   b=arc.read(s);assert h(b)==v;p=local/Path(s).relative_to('01_软件/rural_av_sim');p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
