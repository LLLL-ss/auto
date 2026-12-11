from pathlib import Path
import csv,json,sys,collections
r=Path(sys.argv[1]);prior=r.parent/'四视频测距证据_v0.30.0_20261120/维护修订_r1/回放'
summary=[]
for path in sorted((r/'回放').rglob('核对.json')):
    part=path.parent.relative_to(r/'回放'); s=json.loads(path.read_text('utf8'))
    def counted(p,fields):
        with p.open(encoding='utf-8-sig') as f:return collections.Counter(tuple(row[k] for k in fields) for row in csv.DictReader(f))
    for name,fields in [('box',['frame','cls','x1','y1','x2','y2']),('distance',['frame','cls','x1','y1','x2','y2','distance_m']),('id_distance',['frame','cls','x1','y1','x2','y2','distance_m','track_id'])]:
        a=counted(prior/part/'objects.csv',fields);b=counted(path.with_name('objects.csv'),fields);s[name+'_r1_shared']=sum((a&b).values());s[name+'_r1_oldonly']=sum((a-b).values());s[name+'_r1_newonly']=sum((b-a).values());
    summary.append(s);print(part,s['objects'],s['distance_r1_shared'],s['id_distance_r1_shared'])
(r/'本地与r1配对.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf8')

