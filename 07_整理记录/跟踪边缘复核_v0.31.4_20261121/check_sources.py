import requests,json,re,xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from pathlib import Path
R=Path(__file__).resolve().parent;s=requests.Session();s.trust_env=False
ids=['43043741','42848581','41686661','40238618','40030997','41528905'];res=s.get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi',params={'db':'pubmed','id':','.join(ids),'retmode':'xml'},timeout=25);res.raise_for_status();dates={}
for a in ET.fromstring(res.content).findall('PubmedArticle'):
 art=a.find('.//Article');pid=a.findtext('.//PMID');dt=art.find('ArticleDate');dates[pid]={'electronic':'-'.join(dt.findtext(c) for c in ('Year','Month','Day')) if dt is not None else None,'issue':ET.tostring(art.find('Journal/JournalIssue/PubDate'),encoding='unicode'),'url':f'https://pubmed.ncbi.nlm.nih.gov/{pid}/'}
print(dates);(R/'published-dates.json').write_text(json.dumps(dates,indent=2),'utf8')
journal=[]
for url in ['https://sai.jlu.edu.cn/info/1026/5547.htm','https://dce.jlu.edu.cn/info/1066/10439.htm','https://www.sai.sdu.edu.cn/info/1077/1985.htm']:
 try:
  res=s.get(url,timeout=15);res.raise_for_status();text=BeautifulSoup(res.content,'html.parser').get_text(' ',strip=True); fragments=[m.group(0) for m in re.finditer(r'.{0,110}(?:一区|1区).{0,60}', text) if any(x in m.group(0) for x in ('PAMI','Image Processing','期刊','中科院'))];print(url,fragments[:4]);journal.append(dict(url=url,fragments=fragments[:8]))
 except requests.RequestException as e:print(e)
(R/'分区核对.json').write_text(json.dumps(journal,ensure_ascii=False,indent=2),'utf8')
