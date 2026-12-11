"""Constrain ambiguous turn polynomials using current evidence, never a frame ID.

Road pixels establish pavement, not the road midpoint when both verges leave
view. A long image-space reversal in that state is not a usable lane estimate.
The fallback is an explicitly inferred, vehicle-tangent path fitted to visible
scan rows with a turn-sign constraint; no speed/steering ground truth is assumed.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import cv2
from scipy.optimize import lsq_linear

from ..types import RoadGeometry
from .quality import mask_support


def reversal_amplitude(points):
    if points is None:
        return 0.
    p=np.asarray(points)
    p=p[np.isfinite(p).all(1)]
    if len(p)<3:return 0.
    u=p[:,0]
    return float(max(0.,min(u[0],u[-1])-u.min(),u.max()-max(u[0],u[-1])))


def local_motion_curvature(motion,prob,cam):
    """Fit a local rigid ground motion when a full projective warp was rejected.

    Only current high-probability pavement matches are used. A scale change,
    small/narrow cluster, poor consensus or insufficient translation rejects
    the observation. The ratio angle/translation does not assume OSD speed.
    """
    if not motion.valid or motion.points_px is None or motion.flow_px is None:return None
    b=np.asarray(motion.points_px,float);a=b-np.asarray(motion.flow_px,float)
    h,w=prob.shape
    uv=np.rint(b*[w/cam.width,h/cam.height]).astype(int)
    keep=np.isfinite(a).all(1)&np.isfinite(b).all(1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    ids=np.flatnonzero(keep);keep[ids]&=prob[uv[ids,1],uv[ids,0]]>=.7
    keep&=np.minimum(a[:,1],b[:,1])>cam.horizon_v()+.12*cam.height
    a,b=a[keep],b[keep]
    if len(a)<12 or np.ptp(b[:,0])<.20*cam.width:return None
    ga=np.column_stack(cam.image_to_ground(*a.T))/cam.height_m
    gb=np.column_stack(cam.image_to_ground(*b.T))/cam.height_m
    keep=np.isfinite(ga).all(1)&np.isfinite(gb).all(1)&(ga[:,0]>.5)&(ga[:,0]<12)&(gb[:,0]>.5)&(gb[:,0]<12)
    ga,gb=ga[keep],gb[keep]
    if len(ga)<12:return None
    affine,inliers=cv2.estimateAffinePartial2D(ga,gb,method=cv2.RANSAC,ransacReprojThreshold=.04,
        maxIters=400,confidence=.995,refineIters=10)
    if affine is None or inliers is None or inliers.mean()<.7:return None
    scale=np.linalg.norm(affine[:,0]);distance=np.linalg.norm(affine[:,2])
    if not .97<scale<1.03 or not .025<distance<2.:return None
    curvature=-np.arctan2(affine[1,0],affine[0,0])/distance
    if not .002<abs(curvature)<.25 or curvature*motion.yaw_rate_deg_s<=0:return None
    return float(curvature)


def prefer_turn_specialist(base,candidate,base_prob,candidate_prob,cam):
    """Select a current-frame candidate without replacing an observed path by loss."""
    if candidate.status not in ('ok','low') or candidate.ref_px is None:return False
    supported=mask_support(candidate,candidate_prob,cam.width,cam.height)
    if supported<.95 or candidate.confidence<.35:return False
    if base.status not in ('ok','low'):return True
    def score(road,prob):
        parts=road.conf_parts
        fold=max(reversal_amplitude(road.center_px),reversal_amplitude(road.ref_px))/cam.width
        return (road.confidence+.15*parts.get('bilateral',0.)+.10*parts.get('inlier_frac',0.)
                -.15*parts.get('inferred_fraction',0.)+.10*mask_support(road,prob,cam.width,cam.height)
                -.35*min(1.,fold/.10))
    return score(candidate,candidate_prob)>score(base,base_prob)+.04


class TurnGeometryGuard:
    def __init__(self,cfg,cam):
        self.cfg,self.cam=cfg,cam
        settings=cfg.get('road',{}).get('turn_guard',{})
        self.enabled=bool(settings.get('enabled',True))
        self.max_reversal=float(settings.get('max_reversal_width_ratio',.04))*cam.width
        self.reset()

    def reset(self):
        self.previous=None
        self.last_t=None

    def update(self,road,motion,prob,t):
        if not self.enabled or not road.usable or road.ref_px is None:
            self.reset();return road
        weak=(road.conf_parts.get('inferred_fraction',0.)>=.15
              or road.conf_parts.get('bilateral',1.)<.6
              or road.conf_parts.get('inlier_frac',1.)<.65)
        folded=max(reversal_amplitude(road.ref_px),reversal_amplitude(road.center_px))>self.max_reversal
        active=(self.last_t is not None and 0<t-self.last_t<=.25 and self.previous is not None)
        credible=(motion.valid and motion.confidence>=.6 and abs(motion.yaw_rate_deg_s)>=3.)
        repaired=road.conf_parts.get('near_pavement_repaired',0.)>.006
        if not weak or not credible or not (folded or active or repaired):
            self.reset();return road
        sign=float(np.sign(motion.yaw_rate_deg_s))
        if active and self.previous[2]!=sign:self.reset();active=False
        measured=local_motion_curvature(motion,prob,self.cam)
        candidate=self._fit(road,prob,sign,measured)
        if candidate is None:
            self.reset()
            if not folded:return road
            # Never retain the known folded path as a successful correction.
            return RoadGeometry(status='fail',reason='弯道边界不足，折返曲线已撤销；继续跟踪车辆转向',
                                unit=road.unit,rows_v=road.rows_v,left_u=road.left_u,right_u=road.right_u,
                                left_ok=road.left_ok,right_ok=road.right_ok,mid_u=road.mid_u,row_w=road.row_w,
                                support_mask=road.support_mask)
        b,c=candidate
        if active:
            dt=t-self.last_t;alpha=1.-np.exp(-dt/.16)
            b=(1.-alpha)*self.previous[0]+alpha*b
            c=(1.-alpha)*self.previous[1]+alpha*c
        result=self._geometry(road,prob,b,c)
        if result is None:
            self.reset();return road if not folded else replace(road,status='fail',confidence=0.,coef=None,
                ref_coef=None,center_px=None,ref_px=None,center_ground=None,ref_ground=None,
                reason='当前可见路面不足，已撤销折返路径')
        self.previous=(b,c,sign);self.last_t=t
        return result

    def _fit(self,road,prob,sign,measured=None):
        if road.rows_v is None or road.row_w is None:return None
        valid=(road.row_w>0)&np.isfinite(road.mid_u)&np.isfinite(road.rows_v)
        # Full-frame rows only prove pavement. Do not train on their synthetic midpoint.
        observed=valid&(road.left_ok|road.right_ok)
        if observed.sum()<3:return None
        x,y=self.cam.image_to_ground(road.mid_u[observed],road.rows_v[observed])
        x,y=x/self.cam.height_m,y/self.cam.height_m
        good=np.isfinite(x)&np.isfinite(y)&(x>.5)&(x<22.)
        if good.sum()<3:return None
        x,y=x[good],y[good]
        width=float(np.clip(road.width/self.cam.height_m,2.,6.))
        offset=width*float(self.cfg['reference_path']['offset_ratio']) if self.cfg['reference_path']['mode']=='keep_right' else 0.
        # y_ref=b*x+c*x^2 passes through the current vehicle origin. This
        # prevents an unconstrained constant term from producing a near U-hook.
        a=np.c_[x,x*x]
        weights=np.sqrt(road.row_w[observed][good])/np.maximum(x,1.)
        bounds=([0.,.001],[.10,.15]) if sign>0 else ([-.10,-.15],[0.,-.001])
        if measured is not None:
            # Locally y'' is curvature at the vehicle tangent. Keep the
            # ambiguous scan fit close to this independently observed motion.
            target=.5*measured
            low,high=sorted((.65*target,1.35*target))
            bounds=([bounds[0][0],max(bounds[0][1],low)],
                    [bounds[1][0],min(bounds[1][1],high)])
        fit=lsq_linear(a*weights[:,None],(y-offset)*weights,bounds=bounds,max_iter=30)
        if not fit.success or not np.isfinite(fit.x).all():return None
        return tuple(map(float,fit.x))

    def _geometry(self,road,prob,b,c):
        hs=self.cam.height_m
        near,_=self.cam.image_to_ground([self.cam.cx],[.94*self.cam.height])
        xn=max(.5,float(near[0]/hs))
        if not np.isfinite(xn):return None
        xs=1./np.linspace(1./xn,1./22.,128)
        width=float(np.clip(road.width/hs,2.,6.))
        offset=width*float(self.cfg['reference_path']['offset_ratio']) if self.cfg['reference_path']['mode']=='keep_right' else 0.
        ref=(b*xs+c*xs*xs)*hs
        center=ref+offset*hs
        rp=np.column_stack(self.cam.ground_to_image(xs*hs,ref))
        cp=np.column_stack(self.cam.ground_to_image(xs*hs,center))
        h,w=prob.shape
        def support(points):
            uv=points*[w/self.cam.width,h/self.cam.height]
            finite=np.isfinite(uv).all(1)
            uv=np.rint(np.where(finite[:,None],uv,-1)).astype(int)
            ok=finite&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
            ids=np.flatnonzero(ok)
            ok[ids]&=prob[uv[ids,1],uv[ids,0]]>=float(self.cfg['segmentation']['prob_threshold'])
            return ok
        ids=np.flatnonzero(support(rp))
        if len(ids)<10:return None
        chunks=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        ids=max(chunks,key=len)
        if len(ids)<10 or xs[ids[-1]]-xs[ids[0]]<1.5:return None
        center_visible=support(cp)
        # Inferred centers may enter the field of view later than the path.
        # Do not draw their perspective offset as a large reverse turn.
        if reversal_amplitude(cp[ids])>self.max_reversal:
            du=np.gradient(cp[:,0])
            center_visible&=du*c<=0.
        xs,ref,center,rp,cp=xs[ids],ref[ids],center[ids],rp[ids],cp[ids]
        cp[~center_visible[ids]]=np.nan
        rc=np.array([0.,b,c/hs,0.]);cc=rc.copy();cc[0]=offset*hs
        parts={**road.conf_parts,'motion_guided':1.,'turn_constrained':1.,'inferred_fraction':1.}
        return replace(road,status='low',confidence=min(.35,road.confidence),
            reason='边界不完整，按当前弯向和可见路面约束路径（推算）',conf_parts=parts,
            coef=cc,ref_coef=rc,x_near=float(xs[0]*hs),x_far=float(xs[-1]*hs),width=width*hs,
            center_px=cp,ref_px=rp,center_ground=np.c_[xs*hs,center],ref_ground=np.c_[xs*hs,ref],
            left_ground=np.c_[xs*hs,center+.5*width*hs],right_ground=np.c_[xs*hs,center-.5*width*hs])
