import sys
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
import numpy as np, cv2
from ruralav.perception.wiper import WiperOcclusion
wp=WiperOcclusion({},1280,720)
h,w=360,640;c=(w-1)/2
rng=np.random.default_rng(2)
res={}
for top_dark in (False,True):
  g=np.full((h,w),130,np.uint8)+rng.integers(0,20,(h,w)).astype(np.uint8)
  if top_dark: g[:110]=rng.integers(25,50,(110,w)).astype(np.uint8)   # dark foliage band in top of frame
  yy,xx=np.indices((h,w))
  for slope in (.3,.5):
    gg=g.copy()
    blade=np.abs(yy-200-slope*(xx-c))<14
    gg[blade]=8
    M=np.array([[1.,0,0],[-slope,1,slope*c]],np.float32)
    a0=cv2.warpAffine(gg,M,(w,h),flags=cv2.INTER_NEAREST)
    a255=cv2.warpAffine(gg,M,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
    lo,hi=186,214
    exc=slope*c
    print('top_dark=%s slope=%.1f endpoint-test pass=%s  flanked(border0)=%s flanked(border255)=%s'%(top_dark,slope,
        not(lo-exc<.025*h or hi+exc>.975*h), wp._flanked(a0,lo,hi), wp._flanked(a255,lo,hi)))
