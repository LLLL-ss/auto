"""Recover continuous paved ground only when current semantics and image agree.

Cityscapes models sometimes classify grooved concrete as sidewalk. A sidewalk
beside the road is not a reason to widen it: recovery requires a broad patch
across the vehicle's forward view, connected to observed road, with matching
appearance. Pixels belonging to vegetation, walls or detected objects never
participate. All evidence comes from the current frame.
"""
from __future__ import annotations

import cv2
import numpy as np


class PavedSurfaceRecovery:
    def __init__(self, cfg):
        opts = cfg.get("road", {}).get("paved_surface", {})
        self.enabled = bool(opts.get("enabled", True))
        self.threshold = float(cfg["segmentation"]["prob_threshold"])
        self.last_fraction = 0.0
        self.near_enabled=bool(opts.get('near_consensus',False))
        self.last_near_fraction=0.

    def needs_near_review(self,prob,sidewalk):
        if not self.enabled or not self.near_enabled or sidewalk is None:return False
        h,w=prob.shape
        s=cv2.resize(sidewalk,(w,h),interpolation=cv2.INTER_LINEAR)
        suspect=(s>.45)&(prob+s>.93)&(prob<.5)
        lower=suspect[int(.78*h):int(.97*h),int(.28*w):int(.85*w)]
        axis=suspect[int(.78*h):int(.97*h),int(.44*w):int(.62*w)]
        return bool(lower.size and axis.size and lower.mean()>.15 and axis.mean()>.15)

    def recover_near(self,prob,sidewalk,hint,img,horizon_v,boxes=()):
        """Repair a broad bottom-connected false sidewalk using another model.

        Geometry confidence must not veto semantic evidence: a missing pair of
        verges can make a correct pavement mask produce an uncertain midpoint.
        Only matching paved semantics + an independent current road prediction
        + road-like appearance + road connectivity can add pixels.
        """
        self.last_near_fraction=0.
        if hint is None or not self.needs_near_review(prob,sidewalk):return prob
        h,w=prob.shape
        sidewalk=cv2.resize(sidewalk,(w,h),interpolation=cv2.INTER_LINEAR)
        hint=cv2.resize(hint,(w,h),interpolation=cv2.INTER_LINEAR)
        small=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
        lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB).astype(np.float32)
        near=np.zeros((h,w),bool)
        near[int(.70*h):int(.97*h),int(.15*w):int(.88*w)]=True
        seed=(prob>.8)&(hint>.8)&near
        if seed.sum()<max(80,.002*h*w):return prob
        colors=lab[seed];median=np.median(colors,axis=0)
        spread=np.maximum(1.4826*np.median(np.abs(colors-median),axis=0),[24.,5.,5.])
        error=np.sum(((lab-median)/spread)**2,axis=2)
        candidate=(prob<.5)&(sidewalk>.45)&(prob+sidewalk>.93)&(hint>.85)&(error<6.)
        top=max(int(.58*h),int(round(horizon_v*h/img.shape[0]))+6)
        candidate[:top]=False
        sx,sy=w/img.shape[1],h/img.shape[0]
        for x1,y1,x2,y2 in boxes:
            a,c=np.clip([int(x1*sx)-3,int(x2*sx)+4],0,w)
            b,d=np.clip([int(y1*sy)-3,int(y2*sy)+4],0,h)
            candidate[b:d,a:c]=False
        candidate=cv2.morphologyEx(candidate.astype(np.uint8),cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))).astype(bool)
        joined=((prob>=self.threshold)|candidate).astype(np.uint8)
        n,labels=cv2.connectedComponents(joined,connectivity=4)
        counts=np.bincount(labels[seed],minlength=n);counts[0]=0
        if not counts.any():return prob
        recover=candidate&(labels==int(counts.argmax()))
        if recover.sum()<.006*h*w:return prob
        out=prob.copy();out[recover]=np.maximum(out[recover],.70*np.minimum(prob+sidewalk,1.)[recover])
        self.last_near_fraction=float(recover.mean())
        return out

    def refine(self, prob, sidewalk, img, horizon_v, boxes=()):
        self.last_fraction = 0.0
        if not self.enabled or sidewalk is None:
            return prob
        h, w = prob.shape
        sidewalk = cv2.resize(sidewalk, (w, h), interpolation=cv2.INTER_LINEAR)
        top = max(0, min(h - 1, round(horizon_v * h / img.shape[0]) + 6))
        # A lateral pavement does not cover the middle of the forward view.
        # Most frames need no recovery. Inspect the same central rectangle
        # before allocating full-frame probability and boolean work arrays.
        region = (slice(max(top, int(.53*h)), int(.86*h)),
                  slice(int(.38*w), int(.62*w)))
        central_sidewalk = sidewalk[region]
        central_suspect = (central_sidewalk > .65) & (prob[region] + central_sidewalk > .92)
        if not central_suspect.size or np.mean(central_suspect) < .28:
            return prob
        paved = prob + sidewalk
        core = np.zeros((h, w), bool)
        core[region] = True
        suspect = (sidewalk > .65) & (paved > .92)
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        near = np.zeros((h,w), bool)
        near[max(top, int(.68*h)):int(.96*h), int(.28*w):int(.72*w)] = True
        seed = (prob > .8) & near
        if seed.sum() < max(60, .015*core.sum()):
            return prob
        colors = lab[seed]
        median = np.median(colors, axis=0)
        spread = np.maximum(1.4826*np.median(np.abs(colors-median), axis=0), [22., 5., 5.])
        color_error = np.sum(((lab-median)/spread)**2, axis=2)
        candidate = (paved > .92) & (color_error < 8.)
        candidate[:top] = False
        sx, sy = w/img.shape[1], h/img.shape[0]
        for x1,y1,x2,y2 in boxes:
            a,c = np.clip([int(x1*sx)-2, int(x2*sx)+3],0,w)
            b,d = np.clip([int(y1*sy)-2, int(y2*sy)+3],0,h)
            candidate[b:d,a:c] = False
        # Narrow curbs and small disconnected footpaths cannot bridge the
        # confirmed near road into a large recovery region.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        connected = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        n, labels = cv2.connectedComponents(connected, connectivity=4)
        counts = np.bincount(labels[seed], minlength=n)
        counts[0] = 0
        if not counts.any():
            return prob
        patch = labels == int(counts.argmax())
        rows = np.flatnonzero(np.sum(patch & suspect, axis=1) > .45*w)
        if len(rows) < .10*h or not np.any(patch & seed):
            return prob
        # Preserve lateral sidewalks outside the broad central patch. This
        # correction is deliberately weaker than a direct road observation.
        recover = patch & (sidewalk > .25) & (color_error < 8.)
        if np.sum(recover & core) < .25*core.sum():
            return prob
        out = prob.copy()
        out[recover] = np.maximum(out[recover], .72*paved[recover])
        self.last_fraction = float(recover.mean())
        return out
