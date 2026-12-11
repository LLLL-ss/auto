"""Current scoped journal search; keep retrieval dates separate from issue dates."""
from pathlib import Path
import requests,json
r=Path(__file__).resolve().parent;s=requests.Session();s.trust_env=False;q='JOURNAL:"IEEE Trans Pattern Anal Mach Intell" AND (TITLE:"small object" OR TITLE:"small-object" OR TITLE:"tiny object" OR TITLE:"tiny-object") AND FIRST_PDATE:[2025-01-01 TO 2026-11-20]';u='https://www.ebi.ac.uk/europepmc/webservices/rest/search';p=dict(query=q,format='json',resultType='core',pageSize=100);resp=s.get(u,params=p,timeout=30);resp.raise_for_status();d=resp.json();a=[{k:i.get(k) for k in ('title','doi','id','firstPublicationDate','journalInfo','authorString','abstractText')} for i in d['resultList']['result']];(r/'论文检索.json').write_text(json.dumps(dict(source=resp.url,count=d['hitCount'],results=a),ensure_ascii=False,indent=2),'utf8');
for i in a:print(i['firstPublicationDate'],i['doi'],i['title'])
