"""Transport a road prior with measured ground-plane feature matches."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from ..types import RoadGeometry, VisualMotion


def ground_motion(motion, previous_prob, current_prob, cam, threshold=.7):
    if (not motion.valid or motion.points_px is None or motion.flow_px is None
            or previous_prob is None):
        return None
    b = np.asarray(motion.points_px, float)
    a = b-np.asarray(motion.flow_px, float)
    h,w = current_prob.shape

    def supported(points, prob):
        uv = np.rint(points*[w/cam.width,h/cam.height]).astype(int)
        ok = (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        ids = np.flatnonzero(ok)
        ok[ids] &= prob[uv[ids,1],uv[ids,0]] >= threshold
        return ok

    keep = supported(a,previous_prob)&supported(b,current_prob)
    keep &= np.minimum(a[:,1],b[:,1]) > cam.horizon_v()+.10*cam.height
    a,b = a[keep],b[keep]
    if len(a)<12 or np.ptp(b[:,0])<.20*cam.width or np.ptp(b[:,1])<.08*cam.height:
        return None
    transform, mask = cv2.findHomography(a,b,cv2.RANSAC,2.5,maxIters=500,confidence=.995)
    if transform is None or mask is None or mask.mean()<.75:
        return None
    predicted = cv2.perspectiveTransform(a[:,None,:].astype(np.float64),transform)[:,0]
    error = np.linalg.norm(predicted-b,axis=1)
    if np.median(error[mask.ravel()>0])>1.5:
        return None
    # Validate the part actually occupied by the previous road. Reject a
    # narrow feature cluster's unstable projective extrapolation.
    grid = np.array([[cam.width*x,cam.height*y] for y in [.6,.75,.9] for x in [.25,.5,.75]],float)
    moved = cv2.perspectiveTransform(grid[:,None,:],transform)[:,0]
    if not np.isfinite(moved).all() or np.max(np.linalg.norm(moved-grid,axis=1))>.25*cam.width:
        return None
    return transform


def _ground_step(transform, cam):
    """Fit the same planar rigid motion for turn guidance and forward travel."""
    if transform is None or np.shape(transform) != (3, 3) or not np.isfinite(transform).all():
        return None
    points = np.array([[cam.width*x,cam.height*y] for y in [.65,.75,.85] for x in [.3,.5,.7]],float)
    moved = cv2.perspectiveTransform(points[:,None,:],transform)[:,0]
    a = np.column_stack(cam.image_to_ground(points[:,0],points[:,1]))/cam.height_m
    b = np.column_stack(cam.image_to_ground(moved[:,0],moved[:,1]))/cam.height_m
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    ca,cb = a.mean(0),b.mean(0)
    u,_,vt = np.linalg.svd((a-ca).T@(b-cb))
    rotation = vt.T@u.T
    if np.linalg.det(rotation)<0:
        return None
    translation = cb-rotation@ca
    distance = np.linalg.norm(translation)
    residual = np.sqrt(np.mean(np.sum((a@rotation.T+translation-b)**2,axis=1)))
    if distance<.015 or distance>3. or residual>max(.025,.25*distance):
        return None
    curvature = -np.arctan2(rotation[1,0],rotation[0,0])/distance
    if abs(curvature) < .3:
        return float(curvature), float(-translation[0]), float(residual)
    return None


def measured_curvature(transform, cam):
    """Curvature in camera-height units from a measured planar rigid motion."""
    step = _ground_step(transform, cam)
    return step[0] if step else None


def measured_advance(transform, cam):
    """Conservative forward metres. Reject reverse and ill-conditioned road fits."""
    step = _ground_step(transform, cam)
    return max(0., step[1]-step[2])*cam.height_m if step else 0.


def passage_view(image, pavement, obstacles, cam, bottom):
    """Keep only observed pavement for the next passage measurement."""
    if (image is None or pavement is None or cam is None or not cam.calibrated
            or image.shape[:2] != (cam.height, cam.width) or not 0. < bottom <= 1.):
        return None
    h, w = image.shape[:2]
    mask = cv2.resize((pavement >= .9).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    top = cam.horizon_v()+.12*h
    if not 0. < top < bottom*h:
        return None
    mask[:int(top)] = mask[int(bottom*h):] = 0
    mask[:, :w//6] = mask[:, w-w//6:] = 0
    for ob in obstacles:
        if not np.isfinite(ob.box).all():
            return None
        x, y, r, b = map(round, ob.box)
        mask[max(0, y-5):max(0, b+5), max(0, x-5):max(0, r+5)] = 0
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.erode(mask, np.ones((15, 15), np.uint8))


def passage_advance(previous, current, cam):
    """Measure forward motion on both flanks, using the shared ground fit.

    The yaw tracker often spends its corner budget on buildings. Select
    road features independently while the rear axle is still approaching
    the last measured footprint. Neither fit may extend a driving path.
    """
    if previous is None or current is None or previous[0].shape != current[0].shape:
        return 0.
    old, prior = previous
    gray, mask = current
    h, w = old.shape
    groups = []
    for cols in (slice(0, w//2), slice(w//2, w)):
        region = np.zeros_like(prior)
        region[:, cols] = prior[:, cols]
        points = cv2.goodFeaturesToTrack(old, 70, .01, 6, mask=region, blockSize=5)
        if points is None or len(points) < 8:
            return 0.
        groups.append(points)
    start = np.vstack(groups)
    opts = dict(winSize=(15, 15), maxLevel=2)
    end, ok, error = cv2.calcOpticalFlowPyrLK(old, gray, start, None, **opts)
    if end is None:
        return 0.
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, old, end, None, **opts)
    if back is None:
        return 0.
    keep = ((ok & valid).ravel().astype(bool) & (error.ravel() < 10.)
            & (np.linalg.norm((back-start)[:, 0], axis=1) < .5))
    a, b = start[keep, 0], end[keep, 0]
    if len(a) < 12 or not np.isfinite(b).all():
        return 0.
    u, v = np.rint(b).astype(int).T
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ids = np.flatnonzero(inside)
    inside[ids] &= mask[v[ids], u[ids]] != 0
    x, y = cam.image_to_ground(*a.T)
    forward, lateral = cam.image_to_ground(*b.T)
    use = (inside & (np.abs(y) < 2.) & (np.abs(lateral) < 2.)
           & np.isfinite(x) & np.isfinite(forward) & (x > 0.) & (forward > 0.))
    advances = []
    for sign in (-1, 1):
        side = use & (sign*y > .15) & (sign*lateral > .15)
        if side.sum() < 6:
            return 0.
        advances.append(float(np.percentile((x-forward)[side], 25)))
    if min(advances) <= 0. or abs(advances[0]-advances[1]) > .03+.25*min(advances):
        return 0.
    flow = VisualMotion(valid=True, points_px=b[use], flow_px=(b-a)[use])
    transform = ground_motion(flow, prior, mask, cam)
    return min(measured_advance(transform, cam), *advances)


class TurnPathTracker:
    """Constrain ambiguous bends with measured ego motion and current pavement.

    This inferred path is explicitly low confidence. It does not turn a missing
    pair of road boundaries into a measured centerline.
    """
    def __init__(self,cfg,cam):
        self.cam,self.cfg = cam,cfg
        self.reset()

    def reset(self):
        self.curvature = None
        self.last_t = None
        self.guided_t = None

    def update(self,road,motion,transform,prob,t):
        value = measured_curvature(transform,self.cam)
        dt = 1/16 if self.last_t is None else t-self.last_t
        if not 0<dt<=.25:
            self.reset()
        if value is not None:
            alpha = 1.-np.exp(-max(dt,0.)/.20)
            self.curvature = value if self.curvature is None else self.curvature+alpha*(value-self.curvature)
            self.last_t = t
        weak=(road.conf_parts.get("inferred_fraction",0.)>=.15
              or (self.guided_t is not None and t-self.guided_t<=.25
                  and road.conf_parts.get("bilateral",0.)<.8))
        if (self.curvature is None or self.last_t is None or t-self.last_t>.35 or not motion.valid
                or abs(motion.yaw_rate_deg_s)<3. or not road.usable or not weak):
            return road
        k = self.curvature
        if k*motion.yaw_rate_deg_s<=0 or abs(k)<.002:
            return road
        hs = self.cam.height_m
        xn,_ = self.cam.image_to_ground([.5*self.cam.width],[.94*self.cam.height])
        near = max(.5,float(xn[0]/hs))
        far = min(float(self.cfg["road"]["fit"]["x_max_h"]),.90/abs(k))
        if far-near<1.5:
            return road
        xs = 1./np.linspace(1./near,1./far,96)
        ref = (1.-np.sqrt(np.maximum(1.-(k*xs)**2,0.)))/k
        # Previous near road width is an estimate of the normal width. Keep
        # the inferred offset conservative when both verges have left view.
        width = float(np.clip(road.width/hs if np.isfinite(road.width) else 4.,2.,8.))
        offset = width*float(self.cfg["reference_path"]["offset_ratio"]) if self.cfg["reference_path"]["mode"]=="keep_right" else 0.
        slope = k*xs/np.sqrt(np.maximum(1.-(k*xs)**2,.01))
        center = ref+offset*np.sqrt(1.+slope*slope)

        def supported(y):
            u,v = self.cam.ground_to_image(xs*hs,y*hs)
            h,w = prob.shape
            coords=np.c_[u*w/self.cam.width,v*h/self.cam.height]
            finite=np.isfinite(coords).all(1)
            uv=np.rint(np.where(finite[:,None],coords,-1)).astype(int)
            ok=finite&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
            ids=np.flatnonzero(ok)
            ok[ids] &= prob[uv[ids,1],uv[ids,0]]>=.5
            return ok

        ok=supported(ref)
        ids=np.flatnonzero(ok)
        if len(ids)<8:
            return road
        chunks=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        ids=max(chunks,key=len)
        if len(ids)<8 or xs[ids[-1]]-xs[ids[0]]<.8:
            return road
        xs,ref,center=xs[ids],ref[ids],center[ids]
        # A polynomial approximation keeps steering, drawing and CSV points
        # in the same coordinate model. Revalidate after approximation.
        rc=np.polynomial.polynomial.polyfit(xs*hs,ref*hs,3)
        cc=np.polynomial.polynomial.polyfit(xs*hs,center*hs,3)
        ref=np.polynomial.polynomial.polyval(xs*hs,rc)
        center=np.polynomial.polynomial.polyval(xs*hs,cc)
        cu,cv=self.cam.ground_to_image(xs*hs,center)
        ru,rv=self.cam.ground_to_image(xs*hs,ref)
        # Approximation can move samples across a narrow pavement boundary.
        # Check the actual exported polynomial, not only its circular seed.
        valid=np.flatnonzero(supported(ref/hs))
        if len(valid)<8:
            return road
        chunks=np.split(valid,np.flatnonzero(np.diff(valid)>1)+1)
        valid=max(chunks,key=len)
        if len(valid)<8 or xs[valid[-1]]-xs[valid[0]]<.8:
            return road
        xs,ref,center=xs[valid],ref[valid],center[valid]
        cu,cv,ru,rv=cu[valid],cv[valid],ru[valid],rv[valid]
        self.guided_t=t
        # A road midpoint can lie outside the view while the right-hand path
        # remains visible. Do not shorten that valid reference path to make
        # both overlays have identical visibility.
        cp=np.c_[cu,cv]
        h,w=prob.shape
        coords=cp*[w/self.cam.width,h/self.cam.height]
        finite=np.isfinite(coords).all(1)
        uv=np.rint(np.where(finite[:,None],coords,-1)).astype(int)
        visible=finite&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        valid=np.flatnonzero(visible)
        visible[valid] &= prob[uv[valid,1],uv[valid,0]]>=.5
        cp[~visible]=np.nan
        parts={**road.conf_parts,"motion_guided":1.}
        return RoadGeometry(status="low",reason="近处边界出画，路径由当前运动与可见路面约束",confidence=min(.4,road.confidence),
            conf_parts=parts,unit=road.unit,coef=cc,coef_raw=road.coef_raw,ref_coef=rc,
            x_near=float(xs[0]*hs),x_far=float(xs[-1]*hs),width=width*hs,
            center_px=cp,ref_px=np.c_[ru,rv],center_ground=np.c_[xs*hs,center],ref_ground=np.c_[xs*hs,ref],
            left_ground=np.c_[xs*hs,center+.5*width*hs],right_ground=np.c_[xs*hs,center-.5*width*hs],
            rows_v=road.rows_v,left_u=road.left_u,right_u=road.right_u,left_ok=road.left_ok,right_ok=road.right_ok,
            mid_u=road.mid_u,row_w=road.row_w,support_mask=road.support_mask)


class PathContinuityFilter:
    """Filter the final center/reference pair in the current camera frame."""
    def __init__(self,cfg,cam):
        self.cam=cam
        self.preview=float(cfg["steering"]["preview_distance_h"])*cam.height_m
        self.tau=float(cfg["road"]["smoothing"].get("path_tau_s",.10))
        self.max_heading_rate=float(cfg["road"]["smoothing"].get("path_max_heading_rate_deg_s",80.))
        self.reset()

    def reset(self):
        self.previous=None
        self.last_t=None

    def update(self,road,transform,t):
        prev=self.previous
        dt=0. if self.last_t is None else t-self.last_t
        self.last_t=t
        if not road.usable or road.center_ground is None:
            self.previous=None
            return road
        if road.conf_parts.get("motion_guided"):
            # TurnPathTracker already filters measured curvature. Blending
            # its path with an ambiguous boundary polynomial can create an
            # S-shaped hook even when both endpoint tangents agree.
            self.previous=road
            return road
        if prev is not None and 0<dt<=.25 and self.tau>0:
            xs=road.center_ground[:,0]

            def transport(points):
                if transform is not None:
                    u,v=self.cam.ground_to_image(*points.T)
                    moved=cv2.perspectiveTransform(np.c_[u,v][:,None,:],transform)[:,0]
                    points=np.column_stack(self.cam.image_to_ground(*moved.T))
                valid=np.isfinite(points).all(1)
                if valid.sum()<8:
                    return None
                x,y=points[valid].T
                overlap=(xs>=x.min())&(xs<=x.max())
                if overlap.mean()<.80:
                    return None
                degree = 1 if road.conf_parts.get('fit_degree') == 1 else len(road.coef)-1
                fitted = np.polynomial.polynomial.polyfit(x,y,degree)
                return np.pad(fitted,(0,len(road.coef)-len(fitted)))

            c,r=transport(prev.center_ground),transport(prev.ref_ground)
            if c is not None and r is not None:
                alpha=1.-np.exp(-dt/self.tau)
                current=np.polynomial.polynomial.polyval(xs,road.coef)
                predicted=np.polynomial.polynomial.polyval(xs,c)
                error=np.median(abs(current-predicted))/max(road.width,.5*self.cam.height_m)
                # Respond promptly to a large coherent change or acquisition.
                alpha=max(alpha,min(.65,2.*error))
                xp=float(np.clip(self.preview,road.x_near,road.x_far))
                old_der=np.polynomial.polynomial.polyval(xp,np.polynomial.polynomial.polyder(c))
                new_der=np.polynomial.polynomial.polyval(xp,np.polynomial.polynomial.polyder(road.coef))
                change=abs(np.arctan(new_der)-np.arctan(old_der))
                if change>1e-6:
                    alpha=min(alpha,np.deg2rad(self.max_heading_rate)*dt/change)
                if road.conf_parts.get("motion_guided") and old_der*new_der<0:
                    # A now-disambiguated turn must not inherit the opposite
                    # bend from an earlier boundary-only guess.
                    alpha=1.
                c=(1.-alpha)*c+alpha*road.coef
                r=(1.-alpha)*r+alpha*road.ref_coef
                cy=np.polynomial.polynomial.polyval(xs,c)
                ry=np.polynomial.polynomial.polyval(xs,r)
                cp=np.column_stack(self.cam.ground_to_image(xs,cy))
                rp=np.column_stack(self.cam.ground_to_image(xs,ry))

                def supported(points,observed):
                    mask=road.support_mask
                    if mask is None:
                        return True
                    h,w=mask.shape
                    coords=points*[w/self.cam.width,h/self.cam.height]
                    finite=np.isfinite(coords).all(1)
                    uv=np.rint(np.where(finite[:,None],coords,-1)).astype(int)
                    ok=finite&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
                    ids=np.flatnonzero(ok)
                    ok[ids]&=mask[uv[ids,1],uv[ids,0]]>0
                    required=np.isfinite(observed).all(1)
                    return bool(required.any() and ok[required].mean()>=.95)

                consistent = True
                if road.rows_v is not None and road.row_w is not None:
                    measured = ((road.row_w > 0) & road.left_ok & road.right_ok
                                & np.isfinite(road.mid_u))
                    if measured.sum() >= 4:
                        gx, _ = self.cam.image_to_ground(road.mid_u[measured],road.rows_v[measured])
                        widths = np.maximum(road.right_u[measured]-road.left_u[measured],1.)
                        predicted, _ = self.cam.ground_to_image(gx,np.polynomial.polynomial.polyval(gx,c))
                        current, _ = self.cam.ground_to_image(gx,np.polynomial.polynomial.polyval(gx,road.coef))
                        error = np.abs(predicted-road.mid_u[measured])/widths
                        raw_error = np.abs(current-road.mid_u[measured])/widths
                        consistent = bool(np.median(error) <= max(.04,float(np.median(raw_error))+.02))
                if consistent and supported(cp,road.center_px) and supported(rp,road.ref_px):
                    cp[~np.isfinite(road.center_px).all(1)]=np.nan
                    road=replace(road,coef=c,ref_coef=r,center_px=cp,ref_px=rp,
                                 center_ground=np.c_[xs,cy],ref_ground=np.c_[xs,ry])
        self.previous=road
        return road
