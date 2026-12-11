import csv,sys,numpy as np
r=list(csv.DictReader(open(sys.argv[1],encoding='utf-8-sig')))
for k in ('before','after'):
    v=np.array([float(x[k]) for x in r]); f=v[np.isfinite(v)]; g=f[f>-2.99]
    print(k,'n',len(v),'inf',int((~np.isfinite(v)).sum()),'pre',int((f<=-2.99).sum()),
          'med/p90 finite %.2f/%.2f'%(np.median(f),np.quantile(f,.9)),
          'excl pre %.2f/%.2f'%(np.median(g),np.quantile(g,.9)),
          'inf as 6 p90 %.2f'%np.quantile(np.where(np.isfinite(v),v,6.),.9))
b=np.array([float(x['before']) for x in r]);a=np.array([float(x['after']) for x in r])
print('pre in after but not before',int(((a<=-2.99)&(b>-2.99)).sum()))
