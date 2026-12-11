"""Scope: recent TPAMI and TIP journal records, ordered by first publication, not citation count."""
from pathlib import Path
import json, requests
P=Path(__file__).resolve().parent
s=requests.Session(); s.trust_env=False
q='(JOURNAL:"IEEE Trans Pattern Anal Mach Intell" OR JOURNAL:"IEEE Trans Image Process") AND (TITLE:"multi-object tracking" OR TITLE:"multiple object tracking" OR TITLE:"multiobject tracking" OR TITLE:"tracking-by-detection" OR TITLE:"small object detection and tracking") AND FIRST_PDATE:[2025-01-01 TO 2026-11-21]'
r=s.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',params=dict(query=q,format='json',resultType='core',pageSize=100),timeout=50);r.raise_for_status(); d=r.json(); res=sorted([{k:i.get(k) for k in ('title','authorString','doi','id','firstPublicationDate','abstractText','journalInfo')} for i in d['resultList']['result']],key=lambda i:i['firstPublicationDate'],reverse=True);assert len(res)==d['hitCount']; (P/'literature.json').write_text(json.dumps(dict(through='2026-11-21',source=r.url,hits=d['hitCount'],papers=res),ensure_ascii=False,indent=2),'utf8')
for i in res: print(i['firstPublicationDate'], i['doi'],i['title'])
