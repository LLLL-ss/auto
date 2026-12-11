import sys, time, math
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
import numpy as np, cv2
from scipy.optimize import lsq_linear

# A: lsq_linear with NaN rhs (road.width NaN -> offset NaN)
try:
    A=np.c_[np.arange(1,6.),np.arange(1,6.)**2]
    r=lsq_linear(A,np.full(5,np.nan),bounds=([0,.001],[.1,.15]),max_iter=30)
    print('A lsq NaN ->',r.success,r.x)
except Exception as e: print('A lsq NaN raises',type(e).__name__,e)

# D: max(.5, nan)
print('D max(.5,nan)=',max(.5,float('nan')))

# E: offset_ratio validation
from ruralav.perception.reference_offset import reference_fraction_from_left
print('E ratio .8 ->',reference_fraction_from_left({'reference_path':{'mode':'keep_right','offset_ratio':.8}}))

# B: wiper row means: current vs cv2.reduce identical?
rng=np.random.default_rng(0)
h,w=360,640
d=(rng.random((h,w))<.3).astype(np.uint8)
edge=64
N=300
t=time.perf_counter()
for _ in range(N):
    f=d.mean(1);l=d[:,:edge].mean(1);r_=d[:,-edge:].mean(1)
t1=(time.perf_counter()-t)/N*1e3
t=time.perf_counter()
for _ in range(N):
    f2=cv2.reduce(d,1,cv2.REDUCE_SUM,dtype=cv2.CV_32S)[:,0]/w
    l2=cv2.reduce(d[:,:edge],1,cv2.REDUCE_SUM,dtype=cv2.CV_32S)[:,0]/edge
    r2=cv2.reduce(d[:,-edge:],1,cv2.REDUCE_SUM,dtype=cv2.CV_32S)[:,0]/edge
t2=(time.perf_counter()-t)/N*1e3
print('B rowmeans numpy %.3f ms vs reduce %.3f ms; identical:'%(t1,t2),np.array_equal(f,f2),np.array_equal(l,l2),np.array_equal(r_,r2))
tw=time.perf_counter()
M=np.array([[1,0,0],[-.3,1,.3*(w-1)/2]],np.float32)
for _ in range(N): cv2.warpAffine(d,M,(w,h),flags=cv2.INTER_NEAREST)
print('B warp %.3f ms'%((time.perf_counter()-tw)/N*1e3))

# B2: full wiper timing on synthetic no-blade and blade frames
from ruralav.perception.wiper import WiperOcclusion
import ruralav.perception.wiper as W
cfg={}
wp=WiperOcclusion(cfg,1280,720)
base=(rng.integers(30,200,(720,1280,3))).astype(np.uint8)
base=cv2.GaussianBlur(base,(31,31),0)
ts=0.
wp.update(base,0.)
times=[]
for k in range(1,40):
    img=base.copy()
    if k%4==2:
        cv2.line(img,(0,300),(1279,420),(10,10,10),60)
    s=time.perf_counter();o=wp.update(img,k/16.);times.append((time.perf_counter()-s)*1e3)
print('B2 wiper ms median %.2f max %.2f'%(np.median(times),max(times)))

# C: approach_path raster check cost
for (eh,ew) in [(576,1024),(360,640)]:
    ev=rng.random((eh,ew)).astype(np.float32)
    pts=np.c_[np.linspace(ew*.4,ew*.7,64),np.linspace(eh*.95,eh*.6,64)].astype(np.int32)
    t=time.perf_counter()
    for _ in range(200):
        raster=np.zeros((eh,ew),np.uint8);cv2.polylines(raster,[pts],False,1,1,cv2.LINE_8);a=np.all(ev[raster>0]>=.5)
    tc=(time.perf_counter()-t)/200*1e3
    t=time.perf_counter()
    for _ in range(200):
        x0,y0=pts.min(0);x1,y1=pts.max(0)
        sub=np.zeros((y1-y0+1,x1-x0+1),np.uint8);cv2.polylines(sub,[pts-[x0,y0]],False,1,1,cv2.LINE_8)
        b=np.all(ev[y0:y1+1,x0:x1+1][sub>0]>=.5)
    tb=(time.perf_counter()-t)/200*1e3
    print('C %dx%d full %.3f ms vs bbox %.3f ms same=%s; worst 108 checks: %.1f ms -> %.1f ms'%(ew,eh,tc,tb,a==b,tc*108,tb*108))
