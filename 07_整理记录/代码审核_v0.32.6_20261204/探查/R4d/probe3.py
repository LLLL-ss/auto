import sys, time, cProfile, pstats
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
import numpy as np, cv2
from ruralav.perception.wiper import WiperOcclusion
rng=np.random.default_rng(0)
base=cv2.GaussianBlur(rng.integers(30,200,(720,1280,3)).astype(np.uint8),(31,31),0)
blade=base.copy();cv2.line(blade,(0,300),(1279,420),(10,10,10),60)
def run(kind):
    wp=WiperOcclusion({},1280,720)
    pr=cProfile.Profile()
    for k in range(30):
        wp.reset();wp.update(base,0.)
        pr.enable();wp.update(blade if kind else base,1/16.);pr.disable()
    st=pstats.Stats(pr);st.sort_stats('tottime').print_stats(8)
run(0);run(1)
# step costs on clear frame
s=time.perf_counter()
for _ in range(50): g=cv2.GaussianBlur(cv2.cvtColor(cv2.resize(base,(640,360)),cv2.COLOR_BGR2GRAY),(3,3),0)
print('resize+gray+blur %.2f ms'%((time.perf_counter()-s)/50*1e3))
