import time, numpy as np
rng=np.random.default_rng(1)
h,w,edge=360,640,64
for p in (.05,.3,.7):
    d=(rng.random((h,w))<p).astype(np.uint8)
    N=500
    s=time.perf_counter()
    for _ in range(N): a=d.mean(1);b=d[:,:edge].mean(1);c=d[:,-edge:].mean(1)
    t1=(time.perf_counter()-s)/N*1e3
    s=time.perf_counter()
    for _ in range(N): a2=d.sum(1,dtype=np.int32)/w;b2=d[:,:edge].sum(1,dtype=np.int32)/edge;c2=d[:,-edge:].sum(1,dtype=np.int32)/edge
    t2=(time.perf_counter()-s)/N*1e3
    s=time.perf_counter()
    for _ in range(N): a3=np.count_nonzero(d,axis=1)/w
    t3=(time.perf_counter()-s)/N*1e3
    print('p=%.2f mean %.3f ms  int-sum %.3f ms  identical=%s  count_nonzero(full row only) %.3f ms identical=%s'%(p,t1,t2,np.array_equal(a,a2)and np.array_equal(b,b2)and np.array_equal(c,c2),t3,np.array_equal(a,a3)))
