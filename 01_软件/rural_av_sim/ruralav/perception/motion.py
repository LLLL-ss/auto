"""Streaming visual yaw tracking, independent of road-boundary visibility.

Uses forward/backward LK correspondences outside OSD and detected objects.
Optional current-frame occlusion masks also exclude previous/current blade
support and tracks crossing its swept image region, including recovery fits.
The robust rotation/translation flow model is shared with self-calibration.
No OSD turn labels, video-name rules, or previously computed video tracks are used.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from ..selfcalib.egomotion import egomotion
from ..selfcalib.tracks import exclusion_mask
from ..types import VisualMotion


class VisualMotionTracker:
    def __init__(self, cfg, cam):
        c = cfg.get("motion_tracking", {})
        self.cam = cam
        self.width = int(c.get("work_width", 640))
        self.height = round(self.width * cam.height / cam.width)
        self.sx, self.sy = cam.width/self.width, cam.height/self.height
        self.max_points = int(c.get("max_features", 400))
        self.min_inliers = int(c.get("min_inliers", 25))
        self.enter = float(c.get("turn_enter_deg_s", 2.0))
        self.exit = float(c.get("turn_exit_deg_s", 0.8))
        self.tau = float(c.get("smoothing_tau_s", .18))
        self.confirm_s = float(c.get("turn_confirm_s", .10))
        self.straight_s = float(c.get("straight_confirm_s", .35))
        self.release_rate = float(c.get("turn_release_deg_s", 1.6))
        self.release_fraction = float(c.get("turn_release_peak_fraction", .05))
        self.fast_release_s = float(c.get("turn_release_fast_s", .18))
        self.fast_release_peak = float(c.get("turn_release_fast_min_peak_deg_s", 8.))
        self.fast_release_fraction = float(c.get("turn_release_fast_peak_fraction", .08))
        self.strong_rate = float(c.get("strong_turn_deg_s", 4.0))
        self.recovery_s = float(c.get("recovery_gap_s", .35))
        self.recovery_points = int(c.get("recovery_features", 600))
        self.local_horizon_s = float(c.get("local_turn_horizon_s", 1.0))
        self.excluded = exclusion_mask(self.width,self.height,cfg["selfcalib"].get("exclude_regions"))
        self.lk = dict(winSize=(21,21),maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
        self.reset()

    def reset(self):
        self.prev = None
        self.prev_t = None
        self.prev_occlusion = None
        self.boxes = []
        self.anchor = self.anchor_t = None
        self.anchor_occlusion = None
        self.anchor_boxes = []
        self.occlusion_history = deque()
        self._clear_motion()

    def _clear_motion(self):
        self.rate = None
        self.direction = "straight"
        self.pending = None
        self.pending_s = self.pending_angle = 0.
        self.event_angle = 0.
        self.event_elapsed_s = 0.
        self.peak_rate = 0.
        self.release_window = deque()
        self.angle_window = deque()

    def _settled(self, rate, dt, sd, confidence, n_inliers):
        """Confirm a turn's low-rate tail from measured time, allowing small corrections.

        A mild ongoing turn keeps the original exit threshold. A larger turn can
        end once its rate has fallen to a small fraction of its peak. Absolute
        rates prevent alternating turns from cancelling into false straight.
        """
        if self.direction == "straight":
            self.release_window.clear()
            return False
        self.peak_rate = max(self.peak_rate, abs(rate))
        limit = max(self.exit, min(self.release_rate, self.release_fraction*self.peak_rate))
        if confidence < .5 or sd > .6 or n_inliers < 60:
            self.release_window.clear()
            return False
        self.release_window.append((dt, abs(rate), sd))
        duration = sum(sample[0] for sample in self.release_window)
        while self.release_window and duration - self.release_window[0][0] >= self.straight_s:
            duration -= self.release_window.popleft()[0]
        # Reliably near-zero current motion can end any turn without waiting
        # for its earlier peak or the display low-pass. Large turns additionally
        # allow small nonzero corrections relative to their measured peak.
        # Both rules need at least three intervals; two duplicate frames must
        # not end a turn. Mild ongoing bends keep the original exit threshold.
        fast_limit = min(self.enter, self.fast_release_fraction * self.peak_rate)
        if self.fast_release_s > 0 and duration + 1e-9 >= self.fast_release_s:
            remaining = self.fast_release_s
            upper = 0.
            weighted_upper = 0.
            samples = 0
            for sample_dt, sample_rate, sample_sd in reversed(self.release_window):
                sample_upper = sample_rate + 2. * sample_sd
                upper = max(upper, sample_upper)
                # Weight only time inside the requested window. At low frame
                # rates an extra interval may be needed solely for the three-
                # observation guard; it still has to satisfy the per-frame cap.
                take = min(sample_dt, max(0., remaining))
                weighted_upper += take * sample_upper
                samples += 1
                remaining -= sample_dt
                if remaining <= 1e-9 and samples >= 3:
                    break
            if remaining <= 1e-9 and samples >= 3:
                if upper < self.exit:
                    return True
                mean_upper = weighted_upper / self.fast_release_s
                if (self.peak_rate >= self.fast_release_peak and upper < self.enter
                        and mean_upper < fast_limit):
                    return True
        if duration + 1e-9 < self.straight_s or abs(rate) >= self.enter:
            return False
        # Average only the latest requested time window. The oldest sample may
        # straddle the window boundary, so calculate its partial contribution.
        remaining, weighted = self.straight_s, 0.
        for sample_dt, sample_rate, _ in reversed(self.release_window):
            take = min(sample_dt, remaining)
            weighted += take * sample_rate
            remaining -= take
            if remaining <= 1e-9:
                break
        mean = weighted / self.straight_s
        return mean <= limit

    def _label(self, rate, step, dt, sd, confidence, n_inliers):
        settled = self._settled(rate,dt,sd,confidence,n_inliers)
        same_sign = ((self.direction == "left" and rate > 0)
                     or (self.direction == "right" and rate < 0))
        limit = self.exit if same_sign else self.enter
        want = ("left" if rate > 0 else "right") if abs(rate) > limit else "straight"
        if (self.direction != "straight" and abs(self.rate) < self.exit
                and abs(rate) < self.enter):
            want = "straight"
        if settled:
            want = "straight"
        if want == self.direction:
            self.pending = None
            self.pending_s = self.pending_angle = 0.
        elif want == self.pending:
            self.pending_s += dt
            self.pending_angle += step
        else:
            self.pending = want
            self.pending_s, self.pending_angle = dt, step
        strong = (want != "straight" and abs(rate) >= self.strong_rate
                  and sd <= .6 and confidence >= .5 and n_inliers >= 60)
        required = (0. if settled else self.straight_s) if want == "straight" else self.confirm_s
        if self.pending is not None and (strong or self.pending_s + 1e-9 >= required):
            # Include the measured onset, rather than losing the confirmation frames.
            self.event_angle = 0. if want == "straight" else self.pending_angle
            self.event_elapsed_s = 0. if want == "straight" else self.pending_s
            self.direction = want
            self.peak_rate = 0. if want == "straight" else abs(rate)
            self.release_window.clear()
            self.pending = None
            self.pending_s = self.pending_angle = 0.
        elif self.direction != "straight":
            self.event_angle += step
            self.event_elapsed_s += dt
        return self.direction

    def _local_turn(self, step, dt):
        """Integrate measured yaw over a fixed recent window of this turn.

        This is a short-time heading change, not a wheel angle or a prediction.
        Partial oldest intervals are weighted by their time coverage. Pending
        onset measurements stay available, while a confirmed reversal starts
        its own event so the previous bend cannot cancel the new direction.
        """
        self.angle_window.append((dt, step))
        duration = sum(sample[0] for sample in self.angle_window)
        while self.angle_window and duration - self.angle_window[0][0] >= self.local_horizon_s:
            duration -= self.angle_window.popleft()[0]
        if self.direction == "straight":
            return 0., min(duration, self.local_horizon_s)
        covered = min(self.local_horizon_s, self.event_elapsed_s, duration)
        remaining, angle = covered, 0.
        for sample_dt, sample_step in reversed(self.angle_window):
            take = min(sample_dt, remaining)
            angle += sample_step * take / sample_dt
            remaining -= take
            if remaining <= 1e-9:
                break
        return angle, covered

    def _feature_mask(self, boxes=None, occlusion=None, padding=0):
        mask = np.zeros((self.height,self.width),np.uint8)
        mask[round(.14*self.height):round(.86*self.height)] = 255
        mask[self.excluded] = 0
        for x1,y1,x2,y2 in (self.boxes if boxes is None else boxes):
            a,b = math.floor(x1/self.sx)-5,math.floor(y1/self.sy)-5
            c,d = math.ceil(x2/self.sx)+5,math.ceil(y2/self.sy)+5
            cv2.rectangle(mask,(a,b),(c,d),0,-1)
        if occlusion is not None:
            blocked = occlusion
            if padding > 0:
                blocked = cv2.dilate(blocked, np.ones((2*padding+1, 2*padding+1), np.uint8))
            mask[blocked > 0] = 0
        return mask

    def _work_occlusion(self, mask, image_shape):
        """Convert only this frame's explicit original-resolution obstruction."""
        if mask is None:
            return None
        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.shape != tuple(image_shape[:2]):
            raise ValueError("motion occlusion_mask must match the original image height and width")
        if not np.isfinite(mask).all():
            raise ValueError("motion occlusion_mask must contain finite values")
        if not np.any(mask):
            return None
        # Area resizing followed by >0 retains thin masks that would disappear
        # under nearest-neighbour downsampling before LK-window padding.
        scaled = cv2.resize((mask > 0).astype(np.float32), (self.width, self.height),
                            interpolation=cv2.INTER_AREA)
        return (scaled > 0).astype(np.uint8)*255

    def _swept_occlusion(self, previous_t, current):
        masks = [mask for timestamp, mask in self.occlusion_history
                 if timestamp >= previous_t-1e-9 and mask is not None]
        if current is not None:
            masks.append(current)
        if not masks:
            return None
        combined = masks[0].copy()
        for mask in masks[1:]:
            cv2.bitwise_or(combined, mask, dst=combined)
        return combined

    def _clear_occluded_tracks(self, a, b, mask, dt):
        """Require every sample along a track to avoid the swept blade support.

        Coordinates are work-image pixels. Sampling at <=1 pixel spacing plus
        LK-window padding rejects paths crossing a thin band even when their
        two endpoints are both outside it. This is an image-support test, not
        inferred motion through pixels hidden by a wiper.
        """
        if mask is None or not len(a):
            return np.ones(len(a), bool)
        max_jump = max(24., min(.35*self.width,
                               1.5*self.cam.fx/self.sx*math.radians(65.)*dt))
        clear = np.linalg.norm(b-a, axis=1) <= max_jump
        selected = np.flatnonzero(clear)
        if not len(selected):
            return clear
        delta = b[selected]-a[selected]
        steps = max(1, int(np.ceil(np.max(np.abs(delta)))))
        fractions = np.linspace(0., 1., steps+1)
        points = a[selected, None, :]+fractions[None, :, None]*delta[:, None, :]
        x = np.clip(np.rint(points[:, :, 0]).astype(int), 0, self.width-1)
        y = np.clip(np.rint(points[:, :, 1]).astype(int), 0, self.height-1)
        clear[selected] = ~np.any(mask[y, x] > 0, axis=1)
        return clear

    def _fit(self, a, b, dt):
        result = self._estimate(a, b, dt)
        return self._accept(result, dt) if result.valid else result

    def _estimate(self, a, b, dt):
        """Return only estimates supported by this frame's correspondences."""
        n = len(a)
        bad = VisualMotion(n_tracks=n,note="有效静态光流不足",
                           local_turn_horizon_s=self.local_horizon_s)
        if n < max(self.min_inliers,30):
            return bad
        mid,flow = .5*(a+b),b-a
        # A cluster on a single small object cannot establish camera motion.
        if np.ptp(mid[:,0]) < .35*self.cam.width or np.ptp(mid[:,1]) < .18*self.cam.height:
            bad.note = "光流分布过于集中"
            return bad
        cells = (np.clip(mid[:,0]/self.cam.width*4,0,3).astype(int)
                 + 4*np.clip(mid[:,1]/self.cam.height*3,0,2).astype(int))
        if len(np.unique(cells)) < 5:
            return bad
        pu,pv = self.cam.ground_to_image([1e6*self.cam.height_m],[0.])
        # The shared motion basis assumes an undistorted pinhole camera with
        # square pixels. Rectify both endpoints before differencing; correcting
        # only a midpoint leaves a biased flow under lens distortion. Keep the
        # original correspondences below for image-space road transport.
        fit_a, fit_b = a, b
        if self.cam.dist is not None or self.cam.fx != self.cam.fy:
            fit_a = self._square_pinhole(a)
            fit_b = self._square_pinhole(b)
            foe = self._square_pinhole(np.c_[pu,pv])[0]
            pu,pv = foe[:1],foe[1:]
        fit_mid,fit_flow = .5*(fit_a+fit_b),fit_b-fit_a
        tr = {"n_frames":1,"frame":np.zeros(n,int),"u":fit_mid[:,0],"v":fit_mid[:,1],
              "du":fit_flow[:,0],"dv":fit_flow[:,1]}
        em = egomotion(tr,self.cam.fx,self.cam.cx,self.cam.cy,float(pu[0]),float(pv[0]),
                       min_inliers=self.min_inliers,max_sd_omega=.0015,include_roll=True)
        rate = math.degrees(float(em["omega"][0]))/dt
        sd = math.degrees(float(em["sd_omega"][0]))/dt
        ni = int(em["n_inlier"][0])
        bad.n_inliers,bad.sd_rate_deg_s = ni,sd
        if (not em["valid"][0] or ni/n < .5 or sd > 2.
                or abs(rate) > 65. or em["sigma_px"][0] > 2.):
            bad.note = "光流自运动拟合不可靠"
            return bad
        step = math.degrees(float(em["omega"][0]))
        confidence = min(.95,(ni/n)*min(1.,ni/100)*math.exp(-sd/2))
        return VisualMotion(valid=True,yaw_rate_deg_s=rate,turn_angle_deg=step,
                            confidence=confidence,n_tracks=n,n_inliers=ni,sd_rate_deg_s=sd,
                            note="当前连续画面跟踪",points_px=b,flow_px=flow)

    def _square_pinhole(self, points):
        """Use fx as the common pixel scale without changing physical rays."""
        u,v = self.cam._undistort(points[:,0],points[:,1])
        return np.c_[u,self.cam.cy+(v-self.cam.cy)*self.cam.fx/self.cam.fy]

    def _accept(self, result, dt):
        result.observation_dt_s=dt
        raw_rate, step = result.yaw_rate_deg_s, result.turn_angle_deg
        result.raw_yaw_rate_deg_s = raw_rate
        previous_direction = self.direction
        weight = 1.-math.exp(-dt/max(self.tau,1e-6))
        self.rate = raw_rate if self.rate is None else self.rate+weight*(raw_rate-self.rate)
        # Classify from current evidence; filtering the display rate must not delay onset.
        result.direction = self._label(raw_rate,step,dt,result.sd_rate_deg_s,
                                       result.confidence,result.n_inliers)
        result.local_turn_angle_deg, result.local_turn_window_s = self._local_turn(step, dt)
        result.local_turn_horizon_s = self.local_horizon_s
        result.yaw_rate_deg_s, result.turn_angle_deg = self.rate, self.event_angle
        result.state_reason = ("低转速窗口确认回正" if previous_direction != "straight" and self.direction == "straight"
                               else "当前偏航速度与时间确认")
        return result

    def _points(self, gray, mask, spatial):
        if not spatial:
            return cv2.goodFeaturesToTrack(gray,self.max_points,.01,9,mask=mask,blockSize=5)
        # A global corner threshold misses dark foliage when bright road edges dominate.
        points = []
        for row in range(3):
            for col in range(4):
                y0,y1 = round(row*self.height/3),round((row+1)*self.height/3)
                x0,x1 = round(col*self.width/4),round((col+1)*self.width/4)
                p = cv2.goodFeaturesToTrack(gray[y0:y1,x0:x1],max(1,self.recovery_points//12),
                                            .01,7,mask=mask[y0:y1,x0:x1],blockSize=5)
                if p is not None:
                    points.append(p+[x0,y0])
        return np.concatenate(points).astype(np.float32) if points else None

    def _rotation_seed(self, points, dt):
        """Seed shallow masked LK with a bounded previous yaw prediction.

        The seed only starts the optical-flow search. Both image directions,
        blade-path exclusion and the ordinary current-fit gates still have to
        succeed before this frame becomes an observation.
        """
        if self.rate is None or not math.isfinite(self.rate):
            return None
        original = points[:, 0]*[self.sx, self.sy]
        u, v = self.cam._undistort(original[:, 0], original[:, 1])
        rays = np.c_[(u-self.cam.cx)/self.cam.fx, (v-self.cam.cy)/self.cam.fy, np.ones(len(u))]
        axis = np.array([0., math.cos(self.cam.pitch), math.sin(self.cam.pitch)])
        rotation = cv2.Rodrigues(axis*math.radians(self.rate)*dt)[0]
        moved = rays @ rotation.T
        if np.any(moved[:, 2] <= .05):
            return None
        projected = cv2.projectPoints(moved, np.zeros(3), np.zeros(3),
                                      self.cam.K, self.cam.dist)[0][:, 0]
        return np.ascontiguousarray((projected/[self.sx, self.sy]).reshape(-1, 1, 2), dtype=np.float32)

    def prepare_points(self):
        """Select previous-frame corners while this exposure is being detected."""
        if self.prev is None or self.prev_occlusion is not None:
            return None
        return self.prev, self._points(self.prev, self._feature_mask(self.boxes), False)

    def _measure(self, previous, gray, dt, previous_boxes, boxes, recovery=False, window=41,
                 previous_occlusion=None, current_occlusion=None, swept_occlusion=None, prepared=None):
        result = VisualMotion(note="有效静态光流不足")
        padding = (window if recovery else self.lk["winSize"][0])//2+2
        masks = [mask for mask in (previous_occlusion, current_occlusion, swept_occlusion) if mask is not None]
        blocked = None
        if masks:
            blocked = masks[0].copy()
            for mask in masks[1:]:
                cv2.bitwise_or(blocked, mask, dst=blocked)
            blocked = cv2.dilate(blocked, np.ones((2*padding+1, 2*padding+1), np.uint8))
        # Current support is known before feature selection. Avoid spending the
        # entire corner budget on points that this frame's blade will obscure.
        if prepared is not None and prepared[0] is previous and not recovery and blocked is None:
            p0 = prepared[1]
        else:
            p0 = self._points(previous,self._feature_mask(previous_boxes, blocked),recovery)
        if p0 is None or len(p0) < self.min_inliers:
            return result
        opts = {**self.lk,"winSize":(window,window),"maxLevel":4} if recovery else self.lk
        if blocked is not None:
            # A broad moving blade can contaminate every coarse pyramid level,
            # including corners whose full-resolution windows are clear. Work
            # at the two finest levels; ordinary no-mask recovery is unchanged.
            opts = {**opts, "maxLevel": 1}
        seed = self._rotation_seed(p0, dt) if blocked is not None and recovery else None
        forward_opts = {**opts, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW} if seed is not None else opts
        p1,s1,_ = cv2.calcOpticalFlowPyrLK(previous,gray,p0,seed,**forward_opts)
        if p1 is None:
            return result
        backward_seed = p0.copy() if seed is not None else None
        back,s2,_ = cv2.calcOpticalFlowPyrLK(gray,previous,p1,backward_seed,**forward_opts)
        if back is None:
            return result
        good = ((s1[:,0]>0)&(s2[:,0]>0)
                &(np.linalg.norm((back-p0)[:,0],axis=1)<.5))
        a,b = p0[good,0]*[self.sx,self.sy],p1[good,0]*[self.sx,self.sy]
        keep = ((b[:,0]>=0)&(b[:,0]<self.cam.width)&(b[:,1]>=0)&(b[:,1]<self.cam.height)
                &np.isfinite(a).all(1)&np.isfinite(b).all(1))
        for x1,y1,x2,y2 in boxes:
            keep &= ~((b[:,0]>=x1-10)&(b[:,0]<=x2+10)&(b[:,1]>=y1-10)&(b[:,1]<=y2+10))
        if blocked is not None:
            good_indices = np.flatnonzero(keep)
            if len(good_indices):
                keep[good_indices] &= self._clear_occluded_tracks(
                    a[good_indices]/[self.sx,self.sy], b[good_indices]/[self.sx,self.sy], blocked, dt)
        a,b = a[keep],b[keep]
        result = self._estimate(a,b,dt)
        if recovery and not result.valid and len(a) >= 30:
            # Use geometry to remove bad LK matches, then retain the full yaw-model gates.
            _,mask = cv2.findHomography(a,b,cv2.RANSAC,max(self.sx,self.sy),
                                       maxIters=500,confidence=.995)
            if mask is not None:
                inlier = mask[:,0]>0
                if inlier.sum() >= 30:
                    candidate = self._estimate(a[inlier],b[inlier],dt)
                    fraction = float(inlier.mean())
                    # When most LK matches fail, a small, spatially broad consensus must
                    # also agree with the last measured camera motion. Never relax the
                    # spatial/inlier/uncertainty gates just to keep a turn visible.
                    agrees = (candidate.valid and self.rate is not None
                              and abs(candidate.yaw_rate_deg_s-self.rate) <= max(3.,.6*abs(self.rate)))
                    if fraction >= .4 or agrees:
                        if fraction < .4:
                            candidate.confidence *= math.sqrt(fraction)
                        result = candidate
        if recovery and result.valid:
            result.note = "低纹理恢复跟踪"
        return result

    def update(self, img, t, obstacles=(), occlusion_mask=None, *, prepared=None):
        if not math.isfinite(t):
            self.reset()
            return VisualMotion(note="帧时间无效", local_turn_horizon_s=self.local_horizon_s)
        current_occlusion = self._work_occlusion(occlusion_mask, img.shape)
        gray = cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(self.width,self.height),
                          interpolation=cv2.INTER_AREA)
        boxes = [o.box for o in obstacles]
        result = VisualMotion(note="等待连续画面")
        dt = None if self.prev_t is None else t-self.prev_t
        # Adjacent exposures can be just over 250 ms apart on a slow
        # analyser. Fit their actual flow within the existing recovery
        # horizon. The same inlier, coverage and uncertainty gates apply.
        pair_limit = max(.25, min(.35, self.recovery_s))
        if self.prev is not None and dt is not None and .005 <= dt <= pair_limit:
            adjacent_masks = dict(previous_occlusion=self.prev_occlusion,
                                  current_occlusion=current_occlusion)
            anchor_dt = None if self.anchor_t is None else t-self.anchor_t
            if self.anchor_t is not None and self.anchor_t < self.prev_t and anchor_dt <= self.recovery_s:
                result = self._measure(self.anchor,gray,anchor_dt,self.anchor_boxes,boxes,True,
                    previous_occlusion=self.anchor_occlusion, current_occlusion=current_occlusion,
                    swept_occlusion=self._swept_occlusion(self.anchor_t, current_occlusion))
                if result.valid:
                    dt = anchor_dt
                    result.note = "跨帧恢复跟踪"
            if not result.valid:
                if prepared is not None:
                    adjacent_masks["prepared"] = prepared
                result = self._measure(self.prev,gray,dt,self.boxes,boxes,**adjacent_masks)
            if not result.valid:
                result = self._measure(self.prev,gray,dt,self.boxes,boxes,True,**adjacent_masks)
            if not result.valid:
                result = self._measure(self.prev,gray,dt,self.boxes,boxes,True,window=31,**adjacent_masks)
            if result.valid:
                if self.anchor_t is not None and t-self.anchor_t > self.recovery_s:
                    self._clear_motion()
                elif self.anchor_t is not None and t-self.anchor_t > dt + 1e-6:
                    # A new adjacent-frame fit did not measure the earlier
                    # missing interval. Never join stale samples across it.
                    self.angle_window.clear()
                result = self._accept(result,dt)
                self.anchor,self.anchor_t,self.anchor_boxes = gray,t,boxes
                self.anchor_occlusion = current_occlusion
        else:
            self._clear_motion()
            self.anchor = self.anchor_t = None
            self.anchor_occlusion = None
            self.anchor_boxes = []
            self.occlusion_history.clear()
        if not result.valid:
            # Missing measurements stay unavailable; retain only a bounded recovery anchor.
            self.pending = None
            self.pending_s = self.pending_angle = 0.
            self.release_window.clear()
            if self.anchor_t is None or t-self.anchor_t > self.recovery_s:
                self._clear_motion()
                self.anchor = self.anchor_t = None
                self.anchor_occlusion = None
                self.anchor_boxes = []
        self.prev,self.prev_t,self.boxes = gray,t,boxes
        self.prev_occlusion = current_occlusion
        self.occlusion_history.append((t, current_occlusion))
        while self.occlusion_history and t-self.occlusion_history[0][0] > self.recovery_s:
            self.occlusion_history.popleft()
        # Invalid observations still describe the configured display metric;
        # otherwise the label/CSV silently reverts to one second during gaps.
        result.local_turn_horizon_s = self.local_horizon_s
        return result


def use_motion_direction(steer, road, motion):
    """Expose a separately labeled motion direction when the road is unavailable."""
    steer.road_direction = steer.direction
    weak_road = (road.status in ("fail","hold","low") or road.confidence < .65
                 or (road.conf_parts.get("bilateral",1.) < .4
                     and motion.valid and abs(motion.yaw_rate_deg_s) >= 3.))
    if motion.valid and weak_road:
        steer.direction = motion.direction
        steer.direction_source = "visual_motion"
        steer.sharp = False
    return steer
