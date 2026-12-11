"""Visible-verge, normal-offset road geometry for bends with missing verges.

The curve is parametric in its observed verge, not forced through the vehicle
origin or constrained to y(x). Road width is an explicitly uncertain prior
from earlier bilateral observations. No timestamp-specific curve is supplied.
"""
from __future__ import annotations

import hashlib
import json
import math
import copy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import splprep,splev

from ..types import RoadGeometry
from ..config import resolve_path
from .reference_offset import reference_fraction_from_left,reference_fraction_from_edge

_HASH_CACHE={}


def runs(mask):
    ids=np.flatnonzero(mask)
    return np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(ids) else []


def pixel_support(points,prob,cam,threshold=.5):
    uv=np.column_stack(cam.ground_to_image(points[:,0],points[:,1]))
    h,w=prob.shape;ij=uv*[w/cam.width,h/cam.height]
    finite=np.isfinite(ij).all(1)
    ij=np.rint(np.where(finite[:,None],ij,-1)).astype(int)
    ok=finite&(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
    ids=np.flatnonzero(ok);ok[ids]&=prob[ij[ids,1],ij[ids,0]]>=threshold
    return ok,uv


def bilateral_rows(scan,cam,nonpaved=None):
    weight=getattr(scan,'row_w',None)
    if weight is None:weight=getattr(scan,'weight',None)
    if scan.rows_v is None or weight is None:return np.zeros(0,bool)
    keep=(weight>=.95)&scan.left_ok&scan.right_ok
    if nonpaved is not None:
        h,w=nonpaved.shape
        rf=scan.rows_v*h/cam.height;lf=scan.left_u*w/cam.width;rrf=scan.right_u*w/cam.width
        finite=np.isfinite(rf)&np.isfinite(lf)&np.isfinite(rrf)
        rows=np.rint(np.where(finite,rf,0)).astype(int)
        left=np.rint(np.where(finite,lf,0)).astype(int)
        right=np.rint(np.where(finite,rrf,0)).astype(int)
        inside=keep&finite&(rows>=0)&(rows<h)
        lconf=np.zeros(len(keep));rconf=np.zeros(len(keep))
        for offset in [4,8,12]:
            li=left-offset;ri=right+offset
            a=np.flatnonzero(inside&(li>=0)&(li<w));b=np.flatnonzero(inside&(ri>=0)&(ri<w))
            lconf[a]=np.maximum(lconf[a],nonpaved[rows[a],li[a]])
            rconf[b]=np.maximum(rconf[b],nonpaved[rows[b],ri[b]])
        confirmed=(lconf>.35)&(rconf>.35)
        keep&=confirmed
    return keep


def bilateral_width(scan,cam,nonpaved=None):
    keep=bilateral_rows(scan,cam,nonpaved)
    if keep.sum()<8 or np.ptp(scan.rows_v[keep])<.07*cam.height:return None
    left=np.column_stack(cam.image_to_ground(scan.left_u[keep],scan.rows_v[keep]))
    right=np.column_stack(cam.image_to_ground(scan.right_u[keep],scan.rows_v[keep]))
    good=np.isfinite(left).all(1)&np.isfinite(right).all(1)
    left,right=left[good],right[good]
    if len(left)<8:return None
    middle=gaussian_filter1d((left+right)/2,1.,axis=0)
    tangent=np.gradient(middle,axis=0)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
    delta=left-right
    widths=np.abs(delta[:,0]*tangent[:,1]-delta[:,1]*tangent[:,0])/cam.height_m
    value=float(np.median(widths));mad=float(1.4826*np.median(abs(widths-value)))
    if not 1.2<value<10. or mad/value>.25:return None
    return {'width_h':value,'relative_mad':mad/value,'rows':len(widths)}


class WidthHistory:
    def __init__(self,cfg,cam,video_path):
        settings=cfg.get('road',{}).get('visible_verge',{})
        self.maximum_age=float(settings.get('width_max_age_s',30.))
        self.records=[];self.note='在线双侧边界路宽'
        path=settings.get('width_history')
        if path and resolve_path(path).is_file() and video_path is not None:
            data=json.loads(resolve_path(path).read_text(encoding='utf-8'))
            video=Path(video_path).resolve();stat=video.stat()
            key=(str(video),stat.st_size,stat.st_mtime_ns)
            if key not in _HASH_CACHE:
                digest=hashlib.sha256()
                with video.open('rb') as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
                _HASH_CACHE[key]=digest.hexdigest()
            signature=data.get('camera',{})
            if (data.get('source_sha256')==_HASH_CACHE[key]
                    and signature.get('width')==cam.width and signature.get('height')==cam.height
                    and abs(signature.get('fx',0.)/cam.fx-1.)<.01
                    and abs(signature.get('pitch',cam.pitch)-cam.pitch)<.005
                    and abs(signature.get('yaw',cam.yaw)-cam.yaw)<.005
                    and not cam.calibrated and cam.H is None):
                self.records=data.get('observations',[])
                self.note='同源录像中较早双侧边界观测；按时间因果查询'
        self.times=np.array([r['t'] for r in self.records],float)
        self.reset()

    def reset(self):self.online=None

    def update(self,measurement,t):
        if self.online is not None and t<self.online[0]:self.online=None
        if measurement is not None:
            width=measurement['width_h']
            if self.online is not None and 0<t-self.online[0]<1.:
                dt=t-self.online[0];alpha=1.-math.exp(-dt/.8)
                width=self.online[1]+alpha*(width-self.online[1])
            self.online=(t,width,measurement['relative_mad'])

    def at(self,t):
        if len(self.times):
            index=int(np.searchsorted(self.times,t,side='right')-1)
            if index>=0:
                row=self.records[index]
                if 0<=t-row['t']<=self.maximum_age:
                    return float(row.get('filtered_width_h',row['width_h'])),float(t-row['t']),float(row['relative_mad'])
        if self.online is not None and 0<=t-self.online[0]<=self.maximum_age:
            when,width,mad=self.online
            return float(width),float(t-when),float(mad)
        return None


def verge_candidates(paved,evidence,cam,sign,width,diagnostics=None,excluded_boxes=(),reference_fraction=None,allow_local=True):
    h,w=paved.shape
    envelope=(paved>.85).astype(np.uint8)
    envelope=cv2.morphologyEx(envelope,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    contours,_=cv2.findContours(envelope,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return []
    contour=max(contours,key=cv2.contourArea)[:,0,:].astype(float)
    valid=(contour[:,0]>3)&(contour[:,0]<w-4)&(contour[:,1]>cam.horizon_v()*h/cam.height+.04*h)&(contour[:,1]<.97*h)
    for x1,y1,x2,y2 in excluded_boxes:
        valid&=~((contour[:,0]>=x1*w/cam.width-4)&(contour[:,0]<=x2*w/cam.width+4)
                 &(contour[:,1]>=y1*h/cam.height-4)&(contour[:,1]<=y2*h/cam.height+4))
    chunks=runs(valid)
    if len(chunks)>1 and valid[0] and valid[-1]:chunks=[np.r_[chunks[-1],chunks[0]]]+chunks[1:-1]
    output=[]
    for indices in chunks:
        if len(indices)<30:continue
        uv=(contour[indices]+.5)*[cam.width/w,cam.height/h]-.5
        ground=np.column_stack(cam.image_to_ground(*uv.T))
        finite=np.isfinite(ground).all(1)&(ground[:,0]>.5*cam.height_m)&(ground[:,0]<45*cam.height_m)
        for part in runs(finite):
            points=ground[part]
            if len(points)<25:continue
            observed=uv[part]
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(observed,axis=0),axis=1))]
            if arc[-1]<.18*cam.width:continue
            parameter=arc/arc[-1]
            segments=max(1,min(3,int(arc[-1]/350.)))
            knots=np.r_[np.zeros(4),np.linspace(0.,1.,segments+1)[1:-1],np.ones(4)]
            try:tck,_=splprep(observed.T,u=parameter,t=knots,k=3,task=-1,s=0.)
            except (ValueError,TypeError):continue
            fitted_px=np.column_stack(splev(parameter,tck))
            residual_px=np.linalg.norm(fitted_px-observed,axis=1)
            if diagnostics is not None:diagnostics.append({'points':len(points),'span_h':float(np.ptp(points,axis=0).max()/cam.height_m),
                'median_px':float(np.median(residual_px)),'p90_px':float(np.percentile(residual_px,90))})
            if not np.isfinite(residual_px).all() or np.median(residual_px)>7. or np.percentile(residual_px,90)>20.:continue
            grid=np.linspace(.005,.995,192)
            edge_uv=np.column_stack(splev(grid,tck))
            edge=np.column_stack(cam.image_to_ground(*edge_uv.T))
            edge=gaussian_filter1d(edge,1.2,axis=0)
            tangent=np.gradient(edge,axis=0)
            speed=np.linalg.norm(tangent,axis=1)
            acceleration=np.gradient(tangent,axis=0)
            curvature=np.abs(tangent[:,0]*acceleration[:,1]-tangent[:,1]*acceleration[:,0])/np.maximum(speed**3,1e-8)
            tangent/=np.maximum(speed[:,None],1e-8)
            normal=np.c_[-tangent[:,1],tangent[:,0]]
            plus,_=pixel_support(edge+normal*.35*cam.height_m,paved,cam,.8)
            minus,_=pixel_support(edge-normal*.35*cam.height_m,paved,cam,.8)
            if minus.sum()>plus.sum():normal=-normal;plus=minus
            outer=plus&((normal[:,1]*sign>0.)|(normal[:,0]<-.5))
            sections=[]
            for whole in runs(outer):
                sections.append(whole)
                # A long verge can change curvature more than a quadratic
                # represents. Keep the same fit/support thresholds on
                # overlapping local sections instead of rejecting it all.
                if allow_local and len(whole)>=40:
                    for lo,hi in [(0.,2/3),(1/3,1.),(0.,.5),(.25,.75),(.5,1.)]:
                        section=whole[round(lo*len(whole)):round(hi*len(whole))]
                        if len(section)>=20:sections.append(section)
            for section in sections:
                if len(section)<20:continue
                e,n=edge[section],normal[section]
                # Remove verge-texture curvature before taking a road-width
                # offset. Tiny grass/segmentation wiggles must not become
                # cusps or loops several metres inside the carriageway.
                origin=np.median(e,axis=0)
                _,_,basis=np.linalg.svd(e-origin,full_matrices=False)
                axis=basis[0];cross=np.array([-axis[1],axis[0]])
                along=(e-origin)@axis;across=(e-origin)@cross
                if np.ptp(along)<2.*cam.height_m:continue
                coefficient=np.polynomial.polynomial.polyfit(along,across,2,w=1./np.maximum(e[:,0],cam.height_m))
                fitted=origin+along[:,None]*axis+np.polynomial.polynomial.polyval(along,coefficient)[:,None]*cross
                _,fit_px=pixel_support(fitted,evidence,cam);_,observed_px=pixel_support(e,evidence,cam)
                fit_error=np.linalg.norm(fit_px-observed_px,axis=1)
                if np.median(fit_error)>9. or np.percentile(fit_error,90)>24.:continue
                progress=np.linspace(along.min(),along.max(),128)
                e=origin+progress[:,None]*axis+np.polynomial.polynomial.polyval(progress,coefficient)[:,None]*cross
                slope=np.polynomial.polynomial.polyval(progress,np.polynomial.polynomial.polyder(coefficient))
                tangent2=axis+slope[:,None]*cross
                tangent2/=np.linalg.norm(tangent2,axis=1)[:,None]
                n2=np.c_[-tangent2[:,1],tangent2[:,0]]
                inside_plus,_=pixel_support(e+n2*.35*cam.height_m,paved,cam,.8)
                inside_minus,_=pixel_support(e-n2*.35*cam.height_m,paved,cam,.8)
                n=n2 if inside_plus.sum()>=inside_minus.sum() else -n2
                k=np.abs(2*coefficient[2])/(1+slope*slope)**1.5
                if np.max(k)*width*cam.height_m>=.8:continue
                center=e+.5*width*cam.height_m*n
                fraction=(.75 if sign<0 else .25) if reference_fraction is None else reference_fraction
                reference=e+fraction*width*cam.height_m*n
                if np.median(np.diff(reference[:,1]))*sign<0:
                    e,n,center,reference=e[::-1],n[::-1],center[::-1],reference[::-1]
                inside,ref_px=pixel_support(reference,evidence,cam,.5)
                image_step=np.gradient(ref_px[:,0])
                physical_step=np.gradient(reference[:,1])
                inside&=(image_step*sign<=.05)&(physical_step*sign>=-1e-5)
                for segment in runs(inside):
                    if len(segment)<12:continue
                    e2,n2,c2,r2=e[segment],n[segment],center[segment],reference[segment]
                    if np.median(np.diff(r2[:,1]))*sign<0:e2,n2,c2,r2=e2[::-1],n2[::-1],c2[::-1],r2[::-1]
                    first=int(np.argmin(np.linalg.norm(r2,axis=1)))
                    e2,n2,c2,r2=e2[first:],n2[first:],c2[first:],r2[first:]
                    if len(r2)<10:continue
                    length=float(np.linalg.norm(np.diff(r2,axis=0),axis=1).sum())
                    if length<1.*cam.height_m:continue
                    output.append({'length':length,'edge':e2,'normal':n2,'center':c2,'reference':r2,
                                   'fit_px':float(np.median(residual_px))})
    return output


class VisibleVergeTracker:
    def __init__(self,cfg,cam,video_path=None):
        self.cfg,self.cam=cfg,copy.deepcopy(cam)
        self.enabled=(bool(cfg.get('road',{}).get('visible_verge',{}).get('enabled',False))
                      and cfg.get('segmentation',{}).get('backend','segformer')=='segformer')
        self.widths=WidthHistory(cfg,self.cam,video_path)
        self.reset()

    def reset(self):
        self.widths.reset();self.previous=None;self.last_t=None;self.handled=False
        self.tracked=None;self.tracked_t=None;self.observed_t=None

    def _remember(self,road,t):
        self.tracked=road;self.tracked_t=t;self.observed_t=t
        return road

    def _transport(self,motion,paved,evidence,t):
        if (self.tracked is None or self.tracked_t is None or self.observed_t is None
                or not motion.valid or motion.points_px is None or motion.flow_px is None
                or not 0<t-self.tracked_t<=.10 or t-self.observed_t>.15):return None
        b=np.asarray(motion.points_px,float);flow=np.asarray(motion.flow_px,float);a=b-flow
        if len(a)<30:return None
        design=np.c_[a[:,0]/self.cam.width,a[:,1]/self.cam.height,np.ones(len(a))]
        weights=np.ones(len(a))
        for _ in range(4):
            coefficient=np.linalg.lstsq(design*weights[:,None],flow*weights[:,None],rcond=None)[0]
            error=np.linalg.norm(design@coefficient-flow,axis=1)
            scale=max(.3,1.4826*np.median(error))
            weights=np.minimum(1.,2*scale/np.maximum(error,1e-8))
        if np.median(error)>2. or np.mean(error<3.)<.75:return None
        interval=getattr(motion,'observation_dt_s',math.nan)
        if not np.isfinite(interval):
            if '跨帧' in motion.note:return None
            interval=t-self.tracked_t
        ratio=(t-self.tracked_t)/max(interval,1e-6)
        def warp(points):
            uv=np.column_stack(self.cam.ground_to_image(*points.T))
            delta=np.c_[uv[:,0]/self.cam.width,uv[:,1]/self.cam.height,np.ones(len(uv))]@coefficient
            moved=uv+ratio*delta
            return np.column_stack(self.cam.image_to_ground(*moved.T)),moved
        old=self.tracked
        reference,rp=warp(old.ref_ground);center,cp=warp(old.center_ground)
        left,_=warp(old.left_ground);right,_=warp(old.right_ground)
        edge_old=old.visible_edge_px
        if edge_old is None:return None
        finite=np.isfinite(edge_old).all(1)
        if finite.sum()<8:return None
        edge=edge_old[finite]
        edge=edge+ratio*(np.c_[edge[:,0]/self.cam.width,edge[:,1]/self.cam.height,np.ones(len(edge))]@coefficient)
        h,w=paved.shape;mask=(paved>.85).astype(np.uint8)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        boundary=np.ones((h,w),np.uint8)
        for contour in contours:
            p=contour[:,0];keep=(p[:,0]>3)&(p[:,0]<w-4)&(p[:,1]>3)&(p[:,1]<h-4)
            boundary[p[keep,1],p[keep,0]]=0
        if not np.any(boundary==0):return None
        distance=cv2.distanceTransform(boundary,cv2.DIST_L2,3)
        ij=np.rint(edge*[w/self.cam.width,h/self.cam.height]).astype(int)
        inside=(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
        if inside.mean()<.9:return None
        d=distance[ij[inside,1],ij[inside,0]]
        if np.median(d)>3. or np.percentile(d,90)>5.:return None
        supported,_=pixel_support(reference,evidence,self.cam)
        if not supported.all():return None
        center_ok,_=pixel_support(center,evidence,self.cam);cp[~center_ok]=np.nan
        parts={**old.conf_parts,'verge_hold':1.,'verge_hold_age_s':t-self.observed_t,
               'transport_fit_px':float(np.median(error))}
        parts['width_age_s']=old.conf_parts.get('width_age_s',0.)+t-self.tracked_t
        result=replace(old,reason='当前光流与路缘共同支持的短时跟踪（最长0.15秒）',confidence=min(.28,old.confidence),
            ref_ground=reference,center_ground=center,ref_px=rp,center_px=cp,left_ground=left,right_ground=right,
            visible_edge_px=edge,conf_parts=parts,support_mask=(evidence>=.5).astype(np.uint8),
            x_near=float(reference[:,0].min()),x_far=float(reference[:,0].max()))
        self.tracked=result;self.tracked_t=t
        return result

    def update(self,road,motion,paved,evidence,t,excluded_boxes=()):
        if not self.enabled:return road
        if self.last_t is not None and not 0<t-self.last_t<=.5:self.reset()
        self.last_t=t
        measured=bilateral_width(road,self.cam,1.-paved)
        self.widths.update(measured,t)
        turning=(motion.valid and motion.confidence>=.5 and abs(motion.yaw_rate_deg_s)>=6.)
        missing=road.conf_parts.get('inferred_fraction',0.)>=.25
        h,w=evidence.shape
        band=evidence[int(.66*h):int(.86*h)]>=.5
        full_view=(len(band)>0 and np.mean((band.mean(1)>.95)&(band[:,2:8].mean(1)>.75)
                                         &(band[:,-8:-2].mean(1)>.75))>.45)
        continuation=(self.handled and (not motion.valid or abs(motion.yaw_rate_deg_s)>=3.)
                      and road.conf_parts.get('bilateral',0.)<.75)
        self.handled=bool((turning and (missing or full_view)) or continuation
                          or (not motion.valid and full_view and missing))
        if not self.handled:
            self.previous=None;self.tracked=None;return road
        # Keep fully observed ordinary/S-bend geometry. Missing near verges
        # must not inherit a convenient vehicle-origin quadratic instead.
        strongly_observed=(not full_view and road.status=='ok' and road.confidence>=.55
            and road.conf_parts.get('bilateral',0.)>=.75
            and road.conf_parts.get('inferred_fraction',0.)<.20)
        if strongly_observed:self.previous=None;self.handled=False;return road
        paired=bilateral_rows(road,self.cam,1.-paved)
        if paired.sum()>=8:
            observed=[]
            for column in [road.left_u[paired],road.right_u[paired]]:
                uv=np.c_[column,road.rows_v[paired]]
                smoothed=gaussian_filter1d(uv,1.4,axis=0)
                change=smoothed-uv
                # Suppress scan-row stair steps while bounding displacement
                # from current edge observations; preserve S-bend direction.
                limit=5.*self.cam.width/1280.
                smoothed=uv+change*np.minimum(1.,limit/np.maximum(np.linalg.norm(change,axis=1),1e-8))[:,None]
                observed.append(np.column_stack(self.cam.image_to_ground(*smoothed.T)))
            left,right=observed
            center=gaussian_filter1d((left+right)/2,.7,axis=0)
            fraction=reference_fraction_from_left(self.cfg)
            ref=gaussian_filter1d((1-fraction)*left+fraction*right,.7,axis=0)
            ok,rp=pixel_support(ref,evidence,self.cam)
            chunks=runs(ok)
            if chunks:
                ids=max(chunks,key=len)
                if len(ids)>=5:
                    center,ref,left,right=center[ids],ref[ids],left[ids],right[ids]
                    co,cp=pixel_support(center,evidence,self.cam);cp[~co]=np.nan
                    _,lp=pixel_support(left,np.ones_like(evidence),self.cam)
                    _,rrp=pixel_support(right,np.ones_like(evidence),self.cam)
                    self.previous=None
                    width=measured['width_h']*self.cam.height_m if measured else float(road.width)
                    result=RoadGeometry(status='low',unit=road.unit,path_model='polyline',width=width,
                        path_camera=self.cam,
                        confidence=min(.65,max(.35,road.confidence)),reason='仅输出当前双侧路缘共同支持的可见段',
                        conf_parts={'paired_visible':1.,'inferred_fraction':0.},
                        center_ground=center,ref_ground=ref,center_px=cp,ref_px=rp[ids],
                        x_near=float(ref[:,0].min()),x_far=float(ref[:,0].max()),
                        left_ground=left,right_ground=right,
                        visible_edge_px=np.vstack([lp,[[np.nan,np.nan]],rrp]),support_mask=(evidence>=.5).astype(np.uint8))
                    return self._remember(result,t)
        sign=float(np.sign(motion.yaw_rate_deg_s)) if motion.valid else 0.
        prior=self.widths.at(t)
        reason='当前双侧路缘不足，未输出不确定中线、路径和走廊'
        if prior is None:reason='当前路缘不足，且没有近期双侧路宽观测'
        if prior is not None and motion.valid and motion.confidence>=.5 and abs(motion.yaw_rate_deg_s)>=3.:
            width,age,mad=prior
            candidates=verge_candidates(paved,evidence,self.cam,sign,width,excluded_boxes=excluded_boxes,
                reference_fraction=reference_fraction_from_edge(self.cfg,edge_is_left=sign<0),
                allow_local=abs(motion.yaw_rate_deg_s)>=8.)
            if candidates:
                forward_candidates=[candidate for candidate in candidates
                    if np.max(candidate['reference'][:,1]*sign)>.1*width*self.cam.height_m]
                if forward_candidates:candidates=forward_candidates
                if self.previous is not None and t-self.previous[0]<.25:
                    for candidate in candidates:
                        distance=np.linalg.norm(candidate['reference'][:,None,:]-self.previous[1][None,:,:],axis=2).min(1)
                        candidate['continuity_distance']=float(np.median(distance))
                    matched=[candidate for candidate in candidates
                        if candidate['continuity_distance']<=.65*width*self.cam.height_m]
                    if matched:candidates=matched
                chosen=max(candidates,key=lambda x:min(x['length'],3*width*self.cam.height_m)
                    -.75*np.linalg.norm(x['reference'][0])-.5*x.get('continuity_distance',0.))
                ref=chosen['reference'];center=chosen['center'];edge=chosen['edge'];normal=chosen['normal']
                if self.previous is not None and t-self.previous[0]<.25:
                    distance=np.linalg.norm(ref[:,None,:]-self.previous[1][None,:,:],axis=2).min(1)
                    if np.median(distance)>.65*width*self.cam.height_m:
                        self.previous=None
                        return RoadGeometry(status='fail',unit=road.unit,reason='路缘对应关系突变，等待当前画面重新确认',support_mask=(evidence>=.5).astype(np.uint8))
                # Uniform progress sampling preserves corresponding normal
                # cross sections for center, reference and corridor.
                ids=np.linspace(0,len(ref)-1,min(64,len(ref))).round().astype(int)
                ref,center,edge,normal=ref[ids],center[ids],edge[ids],normal[ids]
                center_ok,cp=pixel_support(center,evidence,self.cam,.5)
                _,rp=pixel_support(ref,evidence,self.cam,.5)
                cp[~center_ok]=np.nan
                _,ep=pixel_support(edge,np.ones_like(evidence),self.cam)
                left=edge if sign<0 else edge+normal*width*self.cam.height_m
                right=edge+normal*width*self.cam.height_m if sign<0 else edge
                confidence=float(min(.5,.48*math.exp(-age/60.)*max(.6,1.-mad)))
                self.previous=(t,ref.copy())
                result=RoadGeometry(status='low',reason=f'单侧可见路缘法向推算；路宽来自{age:.1f}秒前双侧观测',
                    confidence=confidence,unit=road.unit,width=width*self.cam.height_m,
                    conf_parts={'visible_verge':1.,'inferred_fraction':1.,'width_age_s':age,
                                'width_relative_mad':mad,'width_h':width,'verge_fit_px':chosen['fit_px']},
                    path_model='polyline',path_camera=self.cam,center_ground=center,ref_ground=ref,center_px=cp,ref_px=rp,
                    x_near=float(np.min(ref[:,0])),x_far=float(np.max(ref[:,0])),
                    left_ground=left,right_ground=right,visible_edge_px=ep,
                    support_mask=(evidence>=.5).astype(np.uint8))
                return self._remember(result,t)
        if prior is not None:
            transported=self._transport(motion,paved,evidence,t)
            if transported is not None:return transported
        self.previous=None
        return RoadGeometry(status='fail',unit=road.unit,reason=reason,support_mask=(evidence>=.5).astype(np.uint8))


def normal_corridor(road,cam,cfg,vehicle=None,return_indices=False):
    unavailable=(None,None) if return_indices else None
    if road.path_camera is not None:cam=road.path_camera
    points=np.asarray(road.ref_ground,float)
    if len(points)<3:return unavailable
    tangent=np.gradient(points,axis=0)
    norm=np.linalg.norm(tangent,axis=1)
    if np.any(norm<1e-7):return unavailable
    tangent/=norm[:,None];normal=np.c_[-tangent[:,1],tangent[:,0]]
    half=np.full(len(points),.5*float(cfg['obstacles']['corridor_width_ratio'])*road.width)
    if cam.calibrated and vehicle and vehicle.get('width_m'):
        half[:]=.5*float(vehicle['width_m'])+float(cfg['obstacles']['corridor_margin_m'])
    left_room=np.sum((road.left_ground-points)*normal,axis=1)-.02*road.width
    right_room=np.sum((points-road.right_ground)*normal,axis=1)-.02*road.width
    widths=[np.minimum(half,left_room),np.minimum(half,right_room)]
    progress=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    sides=[];valid=np.ones(len(points),bool)
    for direction,available in zip([1.,-1.],widths):
        valid&=available>0
        # Project all cross-section samples together. Accumulation preserves
        # the original rule: a gap cannot be crossed to reach support farther
        # from the reference path. Keep the scalar multiplication order so
        # projected coordinates round to the same pavement pixels.
        fractions=np.linspace(0.,1.,17)
        offsets=np.maximum(available,0)[None,:]*fractions[:,None]
        candidates=points[None,:,:]+(direction*normal)[None,:,:]*offsets[:,:,None]
        supported,_=pixel_support(candidates.reshape(-1,2),road.support_mask,cam,.5)
        alive=np.logical_and.accumulate(supported.reshape(len(fractions),len(points)),axis=0)
        chosen=np.max(np.where(alive,fractions[:,None],0.),axis=0)
        actual=np.maximum(available,0)*chosen
        actual=np.min(actual[None,:]+.5*np.abs(progress[:,None]-progress[None,:]),axis=1)
        side=points+direction*normal*actual[:,None]
        ok,px=pixel_support(side,road.support_mask,cam,.5);valid&=ok
        sides.append(px)
    valid&=np.linalg.norm(sides[0]-sides[1],axis=1)>2.
    chunks=runs(valid)
    if not chunks:return unavailable
    ids=max(chunks,key=len)
    if len(ids)<3:return unavailable
    polygon=np.vstack([sides[0][ids],sides[1][ids][::-1]])
    if abs(cv2.contourArea(polygon.astype(np.float32)))<4:return unavailable
    h,w=road.support_mask.shape
    raster=np.zeros((h,w),np.uint8)
    cv2.fillPoly(raster,[np.rint(polygon*[w/cam.width,h/cam.height]).astype(np.int32)],1)
    if np.any(raster) and np.mean(road.support_mask[raster>0]>=.5)<.99:return unavailable
    def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    for i in range(len(polygon)):
        a,b=polygon[i],polygon[(i+1)%len(polygon)];direction=b-a
        indices=np.arange(i+2,len(polygon)-(1 if i==0 else 0))
        c=polygon[indices];d=polygon[(indices+1)%len(polygon)]
        if np.any((cross(direction,c-a)*cross(direction,d-a)<-1e-7)
                &(cross(d-c,a-c)*cross(d-c,b-c)<-1e-7)):return unavailable
    return (polygon,ids) if return_indices else polygon


def reject_tiny_distant_reference(road,cam,cfg):
    if road.conf_parts.get('near_approach_unavailable') and road.ref_px is not None:
        length=float(np.linalg.norm(np.diff(road.ref_px,axis=0),axis=1).sum())
        ratio=float(cfg.get('road',{}).get('visible_verge',{}).get('minimum_distant_length_ratio',.04))
        if length<ratio*cam.width:
            return RoadGeometry(status='fail',unit=road.unit,
                reason='远处参考片段过短，已撤销不可靠的中线、路径与走廊',
                support_mask=road.support_mask,visible_edge_px=road.visible_edge_px)
    return road


def prepare_parametric_corridor(road,cam,cfg,vehicle=None):
    """Apply one visible range to the path, centre observations and corridor.

    Do this before calculating the preview point, so rendering, obstacle
    membership, the preview and the exported vertices share the same extent.
    """
    polygon,ids=normal_corridor(road,cam,cfg,vehicle,return_indices=True)
    if ids is None:return reject_tiny_distant_reference(road,cam,cfg),None
    count=len(road.ref_ground)
    if len(ids)==count:
        road=reject_tiny_distant_reference(road,cam,cfg)
        return road,polygon if road.usable else None
    prefix=int(road.conf_parts.get('approach_points',0))
    center_ids=ids-prefix
    center_ids=center_ids[(center_ids>=0)&(center_ids<len(road.center_ground))]
    parts={**road.conf_parts,'corridor_clipped_points':count-len(ids)}
    if prefix:
        parts['approach_points']=int(np.sum(ids<prefix))
        parts['inferred_fraction']=max(float(road.conf_parts.get('inferred_fraction',0.)),parts['approach_points']/len(ids))
    reference=road.ref_ground[ids]
    result=replace(road,ref_ground=reference,ref_px=road.ref_px[ids],
        left_ground=road.left_ground[ids],right_ground=road.right_ground[ids],
        center_ground=road.center_ground[center_ids],center_px=road.center_px[center_ids],
        x_near=float(reference[:,0].min()),x_far=float(reference[:,0].max()),conf_parts=parts)
    result=reject_tiny_distant_reference(result,cam,cfg)
    return result,polygon if result.usable else None
