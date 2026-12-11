"""Query first-publication dates (not issue dates) from Europe PMC; retain source metadata."""
import requests,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
journals=['0162-8828','1057-7149']; terms='(TITLE:"multi-object tracking" OR TITLE:"multiple object tracking" OR TITLE:"small object tracking" OR TITLE:"visual object tracking" OR TITLE:"XS-VID" OR TITLE:"bounding box")'
def query(issn):
 s=requests.Session();s.trust_env=False;q=f'ISSN:{issn} AND FIRST_PDATE:[2025-01-01 TO 2026-11-21] AND {terms}';j=s.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',params=dict(query=q,format='json',resultType='core',pageSize=200),timeout=35);j.raise_for_status();res=j.json(); out=[]
 for x in res['resultList']['result']:out.append({k:x.get(k) for k in ('title','authorString','doi','pmid','firstPublicationDate','abstractText','journalInfo')})
 return dict(query=q,url=j.url,count=res['hitCount'],items=sorted(out,key=lambda o:o['firstPublicationDate'] or '',reverse=True))
if __name__=='__main__':
 with ThreadPoolExecutor(2) as pool:result=list(pool.map(query,journals))
 (R/'papers.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),'utf8')
 for a in result:
  print(a['count']);
  for x in a['items'][:18]:print(x['firstPublicationDate'],x['doi'],x['title'])
