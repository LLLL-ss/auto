from pathlib import Path
import hashlib,json,zipfile,sys
R=Path(__file__).resolve().parent; P=R.parents[1]; OLD=R.parent/'四序列验证_v0.31.0_20261120'; m=json.loads((OLD/'0.31.0-manifest.json').read_text('utf8')); z=OLD/m['zip']; sha=lambda b:hashlib.sha256(b).hexdigest(); assert sha(z.read_bytes())==m['sha256']; diff=[s for s,h in m['files'].items() if not (P/s).is_file() or sha((P/s).read_bytes())!=h];print('workspace differences vs old manifest:',diff,flush=True)
if '--require-clean-baseline' in sys.argv: assert not diff
with zipfile.ZipFile(z) as archive:
 for s,h in m['files'].items():
  if s.startswith('01_软件/rural_av_sim/ruralav/'):
   data=archive.read(s);assert sha(data)==h;out=R/'old_code'/Path(s).relative_to('01_软件/rural_av_sim');out.parent.mkdir(exist_ok=True,parents=True);out.write_bytes(data)
