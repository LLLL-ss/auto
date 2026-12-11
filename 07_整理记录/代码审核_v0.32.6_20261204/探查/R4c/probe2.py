import sys, runpy, cProfile, pstats, io
sys.argv=['x']
src=open(r'D:/codex_paper/自动驾驶项目/07_整理记录/代码审核_v0.32.6_20261204/探查/R4c/probe1.py',encoding='utf-8').read()
src=src.split('# time verge_observations')[0]
ns={}
exec(compile(src,'p1','exec'),ns)
vf=ns['vf'];vv=ns['vv'];c=max(ns['pv']._candidates(ns['paved'],ns['evidence'],ns['cam'],4.,ns['cfg']),key=lambda c:c['length'])
for label,fn in [('vo',lambda: vf.verge_observations(c['edge'],c['normal'],4.,ns['paved'],ns['cam'],check_width=True)),('nc',lambda: vv.normal_corridor(ns['pr'],ns['cam'],ns['cfg']))]:
    pr=cProfile.Profile();pr.enable()
    for _ in range(10):fn()
    pr.disable();s=io.StringIO();pstats.Stats(pr,stream=s).sort_stats('tottime').print_stats(8);print(label);print(s.getvalue()[-1800:])
