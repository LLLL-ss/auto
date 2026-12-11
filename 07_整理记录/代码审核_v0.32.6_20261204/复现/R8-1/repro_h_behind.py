import sys, math
import numpy as np
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav.geometry.camera import CameraModel
W,H_=1280,720; f=2280.; pitch=math.radians(3.); h=1.47
pin=CameraModel(W,H_,f,f,W/2,H_/2,pitch,0.,h,True)
# build H (pixel->ground) from pinhole by 4-point fit
us=np.array([100,1180,100,1180,640.]); vs=np.array([500,500,715,715,600.])
gx,gy=pin.image_to_ground(us,vs)
import cv2
Hm,_=cv2.findHomography(np.c_[us,vs],np.c_[gx,gy],0)
if Hm[2]@np.array([W/2,H_-1,1.])<0: Hm=-Hm
hc=CameraModel(W,H_,f,f,W/2,H_/2,pitch,0.,h,True,None,Hm)
for x in (10.,1.,-0.5,-3.,-10.):
    print(x,'pin',pin.ground_to_image([x],[0.]),'H',hc.ground_to_image([x],[0.]))
