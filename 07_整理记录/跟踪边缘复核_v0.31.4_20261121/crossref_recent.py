from pathlib import Path
import requests,json
s=requests.Session();s.trust_env=False;R=Path(__file__).resolve().parent; result={}
for issn in ('0162-8828','1057-7149'):
 u='https://api.crossref.org/journals/'+issn+'/works';p={'filter':'from-created-date:2026-10-01,until-created-date:2026-11-21','rows':1000,'select':'DOI,title,created,published'};resp=s.get(u,params=p,timeout=30);resp.raise_for_status();m=resp.json()['message'];assert len(m['items'])==m['total-results'];a=[i for i in m['items'] if 'track' in str(i.get('title','')).lower()];print(issn,m['total-results'],[(i['created']['date-time'][:10],i['title']) for i in a]);result[issn]={'query':resp.url,'all':m['total-results'],'matched_title_track':a}
(R/'crossref-recent.json').write_text(json.dumps(result,indent=2),'utf8')
