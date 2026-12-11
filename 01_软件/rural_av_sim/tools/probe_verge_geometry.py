"""Visual prototype: offset observed ground-plane road verges, without fitting y(x)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.diagnose_bend_geometry import load_cache,RECORD,VIDEO,save_image


def runs(mask):
    ids=np.flatnonzero(mask)
    return np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(ids) else []


def normal_width(road,cam):
    if road.rows_v is None:return None
    keep=(road.row_w>0)&road.left_ok&road.right_ok
    if keep.sum()<5:return None
    l=np.column_stack(cam.image_to_ground(road.left_u[keep],road.rows_v[keep]))
    r=np.column_stack(cam.image_to_ground(road.right_u[keep],road.rows_v[keep]))
    middle=(l+r)/2
    keep=np.isfinite(l).all(1)&np.isfinite(r).all(1)
    l,r,middle=l[keep],r[keep],middle[keep]
    if len(l)<5:return None
    smooth=gaussian_filter1d(middle,1.,axis=0)
    tangent=np.gradient(smooth,axis=0);tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-6)
    delta=l-r
    width=np.abs(delta[:,0]*tangent[:,1]-delta[:,1]*tangent[:,0])/cam.height_m
    return float(np.median(width)),len(width)


def sample_support(points,prob,cam):
    uv=np.column_stack(cam.ground_to_image(points[:,0],points[:,1]))
    h,w=prob.shape;coords=uv*[w/cam.width,h/cam.height]
    finite=np.isfinite(coords).all(1)
    ij=np.rint(np.where(finite[:,None],coords,-1)).astype(int)
    ok=finite&(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
    ids=np.flatnonzero(ok);ok[ids]&=prob[ij[ids,1],ij[ids,0]]>.5
    return ok,uv


def verge_paths(mask,prob,cam,sign,width,nonpaved=None):
    h,w=mask.shape
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return None
    contour=max(contours,key=cv2.contourArea)[:,0,:].astype(float)
    valid=(contour[:,0]>3)&(contour[:,0]<w-4)&(contour[:,1]>cam.horizon_v()*h/cam.height+.04*h)&(contour[:,1]<.97*h)
    if nonpaved is not None:
        smooth=cv2.GaussianBlur(mask.astype(np.float32),(0,0),2.)
        dy,dx=np.gradient(smooth)
        ij=np.rint(contour).astype(int)
        inward=np.c_[dx[ij[:,1],ij[:,0]],dy[ij[:,1],ij[:,0]]]
        inward/=np.maximum(np.linalg.norm(inward,axis=1)[:,None],1e-6)
        outside=np.rint(contour-5.*inward).astype(int)
        inside=(outside[:,0]>=0)&(outside[:,0]<w)&(outside[:,1]>=0)&(outside[:,1]<h)
        confirmed=np.zeros(len(valid),bool);ii=np.flatnonzero(inside)
        confirmed[ii]=nonpaved[outside[ii,1],outside[ii,0]]>.5
        valid&=confirmed
    chunks=runs(valid)
    if len(chunks)>1 and valid[0] and valid[-1]:
        chunks=[np.r_[chunks[-1],chunks[0]]]+chunks[1:-1]
    candidates=[]
    for ids in chunks:
        if len(ids)<30:continue
        uv=(contour[ids]+.5)*[cam.width/w,cam.height/h]-.5
        ground=np.column_stack(cam.image_to_ground(*uv.T))
        finite=np.isfinite(ground).all(1)&(ground[:,0]>1*cam.height_m)&(ground[:,0]<30*cam.height_m)
        for run in runs(finite):
            points=ground[run]
            if len(points)<25:continue
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
            if s[-1]<3*cam.height_m:continue
            origin=np.median(points,axis=0)
            _,_,vt=np.linalg.svd(points-origin,full_matrices=False)
            axis=vt[0];cross=np.array([-axis[1],axis[0]])
            along=(points-origin)@axis;across=(points-origin)@cross
            weights=np.ones(len(points))
            for _ in range(4):
                coef=np.polynomial.polynomial.polyfit(along,across,2,w=weights)
                residual=across-np.polynomial.polynomial.polyval(along,coef)
                scale=max(.03*cam.height_m,1.4826*np.median(np.abs(residual)))
                weights=np.minimum(1.,2.*scale/np.maximum(np.abs(residual),1e-8))
            grid=np.linspace(np.percentile(along,1),np.percentile(along,99),128)
            edge=origin+grid[:,None]*axis+np.polynomial.polynomial.polyval(grid,coef)[:,None]*cross
            derivative=np.polynomial.polynomial.polyval(grid,np.polynomial.polynomial.polyder(coef))
            tangent=axis+derivative[:,None]*cross
            tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-6)
            normal=np.c_[-tangent[:,1],tangent[:,0]]
            plus,_=sample_support(edge+normal*.35*cam.height_m,prob,cam)
            minus,_=sample_support(edge-normal*.35*cam.height_m,prob,cam)
            if minus.sum()>plus.sum():normal=-normal;plus=minus
            outer=plus&((normal[:,1]*sign>0.)|(normal[:,0]<-.5))
            for good in runs(outer):
                if len(good)<20:continue
                e,n=edge[good],normal[good]
                center=e+.5*width*cam.height_m*n
                ref=e+(.75 if sign<0 else .25)*width*cam.height_m*n
                valid,rp=sample_support(ref,prob,cam)
                _,cp=sample_support(center,prob,cam)
                for ids2 in runs(valid):
                    if len(ids2)<15:continue
                    e2,n2,center2,ref2=e[ids2],n[ids2],center[ids2],ref[ids2]
                    if np.median(np.diff(ref2[:,1]))*sign<0:
                        e2,n2,center2,ref2=e2[::-1],n2[::-1],center2[::-1],ref2[::-1]
                    start=int(np.argmin(np.linalg.norm(ref2,axis=1)))
                    e2,n2,center2,ref2=e2[start:],n2[start:],center2[start:],ref2[start:]
                    if len(ref2)<10:continue
                    length=np.linalg.norm(np.diff(ref2,axis=0),axis=1).sum()
                    candidates.append((length,e2,n2,center2,ref2))
    return max(candidates,key=lambda x:x[0]) if candidates else None


def main():
    rows=load_cache();cap=cv2.VideoCapture(str(VIDEO))
    contexts=np.load(RECORD/'nonpaved_context.npz')['nonpaved']
    for r in rows[::16]:
        n=normal_width(r['road'],r['camera'])
        print(round(r['t'],2),'width',n,flush=True)
    for t in [106,108,110,112,114,116,118,120,122,123]:
        ri=min(range(len(rows)),key=lambda i:abs(rows[i]['t']-t));r=rows[ri];cam=r['camera'];sign=np.sign(r['motion'].yaw_rate_deg_s)
        if not np.isfinite(sign):sign=-1.
        cap.set(1,r['frame']);ok,img=cap.read()
        if not ok:raise RuntimeError('Cannot decode prototype frame')
        tiles=[]
        for width in [3.,4.,5.5]:
            envelope=(1.-contexts[ri].astype(float)>.93).astype(np.uint8)
            support=np.maximum(r['prob'].astype(float),.7*envelope)
            painted=img.copy();result=verge_paths(envelope,support,cam,sign,width,contexts[ri])
            if result:
                _,edge,n,center,ref=result
                for points,color in [(edge,(0,190,255)),(center,(255,255,0)),(ref,(255,0,255))]:
                    _,uv=sample_support(points,r['prob'].astype(float),cam)
                    uv=uv[np.isfinite(uv).all(1)]
                    cv2.polylines(painted,[uv.round().astype(np.int32)],False,color,3,cv2.LINE_AA)
            cv2.putText(painted,f't={t}s width={width}h',(20,50),cv2.FONT_HERSHEY_SIMPLEX,1,(20,20,255),2)
            tiles.append(cv2.resize(painted,(640,360)))
        save_image(RECORD/f'normal_probe_{t:03d}.jpg',np.hstack(tiles))
    cap.release()


if __name__=='__main__':main()
