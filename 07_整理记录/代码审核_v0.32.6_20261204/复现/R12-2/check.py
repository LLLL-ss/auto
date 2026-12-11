import csv, sys, math
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8-sig')))
for col in ('suggestion', 'before', 'after'):
    v = np.array([float(r[col]) for r in rows])
    fin = v[np.isfinite(v)]
    early = fin <= -2.99
    print(col, 'n', len(v), 'inf', int((~np.isfinite(v)).sum()), 'at_window_start(<=-2.99)', int(early.sum()))
    print('  median finite %.3f p90 %.3f' % (np.median(fin), np.quantile(fin, .9)))
    print('  median excl start %.3f p90 %.3f' % (np.median(fin[~early]), np.quantile(fin[~early], .9)))
    cen = np.where(np.isfinite(v), v, 6.)
    print('  median inf->6 %.3f p90 %.3f' % (np.median(cen), np.quantile(cen, .9)))
    cen2 = cen[cen > -2.99]
    print('  excl start, inf->6: median %.3f p90 %.3f' % (np.median(cen2), np.quantile(cen2, .9)))
b = [r for r in rows if float(r['after']) <= -2.99 and float(r['before']) > -2.99]
print('start-hit only in after:', [(r['video'], r['t'], r['side'], r['peak'], r['before']) for r in b])
