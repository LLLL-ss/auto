from pathlib import Path
import requests,json,sys,xml.etree.ElementTree as ET
from datetime import date
R=Path(__file__).resolve().parent
# Search the IEEE journal rather than equating conferences/preprints with Q1.
params={'query':'(JOURNAL:"IEEE Trans Pattern Anal Mach Intell" AND (TITLE_ABS:"monocular depth" OR TITLE_ABS:"monocular 3D object detection" OR TITLE_ABS:"metric depth" OR TITLE_ABS:"depth estimation") AND FIRST_PDATE:[2026-08-01 TO 2026-11-20])','resultType':'core','format':'json','pageSize':100}
s=requests.Session();s.trust_env=False
res=s.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',params=params,timeout=30);res.raise_for_status();obj=res.json(); items=[{k:a.get(k) for k in ('id','title','doi','firstPublicationDate','journalInfo','authorString','abstractText')} for a in obj['resultList']['result']];(R/'检索记录.json').write_text(json.dumps({'query':params,'source_url':res.url,'hitCount':obj['hitCount'],'results':items},ensure_ascii=False,indent=2),'utf8');print('hits',obj['hitCount']);
for a in items:print(a['firstPublicationDate'],a['doi'],a['title'])
