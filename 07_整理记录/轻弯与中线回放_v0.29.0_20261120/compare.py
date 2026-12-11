"""Compare only paired contiguous frame IDs; pixel motion is not geometric accuracy."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parent
p,q=[pd.read_csv(r/(n+'.csv')).set_index('frame') for n in ('before','final')];assert len(p)==568 and p.index.equals(q.index) and p.index.is_unique
print('相同帧数',len(p))
for i in (2907,12502,14590,14654,14656,14658):
 print(i,'旧',p.dir[i],round(p.angle[i],2),'新',q.label[i],round(q.angle[i],2),'原始',round(q.raw[i],2),'证据分（显示 / 本帧）',round(q.conf[i],2),round(q.evidence[i],2),'走廊年龄',round(q.age[i],3))
for d in [p,q]:
 window=d.loc[14654:14690];idx=window[window.valid.eq(1)&window.angle.abs().le(2.)].index[0];print('出弯首次进入 ±2° 帧/秒',idx,round(d.t[idx]-d.t[14654],3))
 print('单帧处理墙钟 median/p95 (ms)',d.total_ms.quantile([.5,.95]).round(1).to_list(),'1000/平均处理ms',round(1000/d.total_ms.mean(),2))
for col in ('px_near','px_mid','px_far'):
 a=p[col].diff().abs();b=q[col].diff().abs();ok=a.notna()&b.notna()&p.index.to_series().diff().eq(1)
 print(col,'共同相邻对',ok.sum(),'P90 水平位移 px',round(a[ok].quantile(.9),1),round(b[ok].quantile(.9),1),'固定行有线帧',p[col].notna().sum(),q[col].notna().sum())
for low,hi in [(2850,2955),(12485,12519)]: print(low,hi,'各方向计数：',p.loc[low:hi].dir.value_counts().to_dict(),q.loc[low:hi].dir.value_counts().to_dict())
print('分割/道路/规划 内部计时中位数（并行阶段不可相加）',q[['seg_ms','road_ms','plan_ms']].median().round(1).to_dict())
