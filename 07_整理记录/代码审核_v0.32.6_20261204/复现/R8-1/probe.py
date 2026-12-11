import sys, math
import numpy as np
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
from ruralav.geometry.camera import CameraModel
W,Hh=1280,720; f=2290.; pitch=math.radians(3.); h=1.47
pin=CameraModel(W,Hh,f,f,W/2,Hh/2,pitch,0.,h,True)
# build H (pixel->ground) from pinhole by fitting 4+ correspondences
xs=np.array([8,10,20,40,15,30.]); ys=np.array([-2,2,-3,3,0,1.])
u,v=pin.ground_to_image(xs,ys)
import cv2
Hm,_=cv2.findHomography(np.c_[u,v].astype(np.float64),np.c_[xs,ys].astype(np.float64))
if Hm[2]@np.array([W/2,Hh-1,1.])<0: Hm=-Hm
hc=CameraModel(W,Hh,f,f,W/2,Hh/2,pitch,0.,h,True,None,Hm)
for x in (10.,1.,0.5,-0.5,-3.,-10.):
    print(x,'pin',[float(a[0]) for a in pin.ground_to_image([x],[0.])],'H',[float(a[0]) for a in hc.ground_to_image([x],[0.])])
