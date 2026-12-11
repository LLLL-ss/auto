import sys, time, math
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
import numpy as np, cv2
from ruralav.geometry.camera import CameraModel
from ruralav.viz.text import TextPainter
# 1) H 分支：相机后方的点是否返回 nan
W,H=1280,720
pin=CameraModel(W,H,2280,2280,640,360,math.radians(1.5),math.radians(0.5),1.47,True)
# 由针孔模型构造像素->地面单应
src=np.array([[300,700],[980,700],[560,420],[720,420]],float)
x,y=pin.image_to_ground(src[:,0],src[:,1])
Hm=cv2.getPerspectiveTransform(src.astype(np.float32),np.c_[x,y].astype(np.float32)).astype(float)
hc=CameraModel(W,H,2280,2280,640,360,pin.pitch,pin.yaw,1.47,True,None,Hm)
for X in (10.0,-3.0,-10.0):
    print('pinhole',X,pin.ground_to_image([X],[0.0]),' H',X,hc.ground_to_image([X],[0.0]))
# 2) 地平线附近：投影坐标量级与 int32
u,v=pin.ground_to_image([1e6,1e9],[50.0,5e8])
print('far',u,v)
big=np.array([[100,700],[3e9,10],[1200,700]])
print('int32 cast',big.astype(np.int32).tolist())
# 3) 绘制成本
img=np.random.randint(0,255,(H,W,3),np.uint8)
poly=np.array([[500,719],[780,719],[660,430],[620,430]],np.int32)
def full():
    out=img.copy(); ov=out.copy(); cv2.fillPoly(ov,[poly],(255,160,60)); view=cv2.addWeighted(ov,.14,out,.86,0)
    vis=np.full((H,W),255,np.uint8); cv2.rectangle(vis,(600,500),(700,600),0,-1); cv2.copyTo(view,vis,out); return out
def roi():
    out=img.copy(); x0,y0,w,h=cv2.boundingRect(poly); s=(slice(y0,y0+h),slice(x0,x0+w)); sub=out[s]; ov=sub.copy(); cv2.fillPoly(ov,[poly-[x0,y0]],(255,160,60)); view=cv2.addWeighted(ov,.14,sub,.86,0)
    vis=np.full((h,w),255,np.uint8); cv2.rectangle(vis,(600-x0,500-y0),(700-x0,600-y0),0,-1); cv2.copyTo(view,vis,sub); return out
print('same result', np.array_equal(full(),roi()))
for f in (full,roi):
    t=time.perf_counter();
    for _ in range(200): f()
    print(f.__name__,'ms',(time.perf_counter()-t)/200*1e3)
t=time.perf_counter()
for _ in range(200): img.copy()
print('copy ms',(time.perf_counter()-t)/200*1e3)
tp=TextPainter([r'C:/Windows/Fonts/msyh.ttc'])
out=img.copy()
t=time.perf_counter()
for _ in range(200): tp.panel(out,(8,68,470,220),[(100,74,'左转 +12.34°',28,(255,200,0)),(18,198,'帧 1 t=0.00s 处理 100 ms',15,(170,170,170))])
print('hud panel ms',(time.perf_counter()-t)/200*1e3)
