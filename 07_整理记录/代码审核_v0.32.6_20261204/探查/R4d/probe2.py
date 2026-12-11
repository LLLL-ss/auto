import sys, time
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
import numpy as np, cv2
from ruralav.perception.wiper import WiperOcclusion
rng=np.random.default_rng(0)
wp=WiperOcclusion({},1280,720)
base=cv2.GaussianBlur(rng.integers(30,200,(720,1280,3)).astype(np.uint8),(31,31),0)
wp.update(base,0.)
for k in range(1,25):
    img=base.copy()
    if k%4==2: cv2.line(img,(0,300),(1279,420),(10,10,10),60)
    s=time.perf_counter();o=wp.update(img,k/16.);dt=(time.perf_counter()-s)*1e3
    print(k,'%.1f ms'%dt,o.active,round(o.coverage,3))
