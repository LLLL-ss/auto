"""Select a current, pavement-checked lane on marked roads in live video."""
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from ..perception.local_lane import LaneCamera, LaneEstimate
from ..perception.traffic_light import find_stop_marking
from ..perception.zebra import ZebraPreview
from ..types import RoadGuidanceOutput
from .observation import interrupted
from .visual_stop import VisualApproach, aligned_entry_edge, transverse_bar


@dataclass
class PaintedLaneGuidance(RoadGuidanceOutput):
    # Two separated runs measured opposite a solid edge in this exposure.
    paired_dashes: bool = False
    # A stop bar can lie entirely between two continuous lane edges.
    clear_solid_bend: bool = False
    green_crossing: bool = False
    entry_markings: bool = False


class MarkedLane:
    def __init__(self, cfg, cam, vehicle, *, offset_m=None):
        opts = cfg["road_guidance"]
        self.gap = float(opts["max_gap_s"])
        self.confirm = float(opts["confirm_s"])
        self.window = float(opts["window_s"])
        self.road_bottom = float(cfg.get("road", {}).get("roi_bottom_ratio", 1.))
        width = float((vehicle or {}).get("width_m") or opts["width_m"])
        self.body_width = width
        self.offset_m = (vehicle or {}).get("camera_to_front_m", .84) if offset_m is None else offset_m
        self.width = width + 2 * float(opts["margin_m"])
        self.camera = cam
        self.zebra = ZebraPreview(cam)
        self.detector = None
        # A manual height estimate is enough for a rough road preview, not a
        # metric paint fit. Repeatedly sampling one pixel row can turn roadside
        # clutter into a plausible line on low-mounted cameras.
        self.stations = np.arange(2.25, 7.01, .25)
        if cam.calibrated:
            _, v = cam.ground_to_image(self.stations, np.zeros_like(self.stations))
            if (np.isfinite(v).all() and np.all(np.diff(v) < 0)
                    and len(np.unique(np.rint(v))) == len(v)):
                self.detector = LaneCamera(cam)
                # Require measurements all the way to the target, never extrapolate.
                self.detector.required_extent = self.stations[-1]
        self.reset()

    def reset(self):
        self.zebra.reset()
        self.crosswalk = False
        self.unmarked_fork = False
        self.approach = VisualApproach(self.offset_m)
        self.locked = False
        self.boundary_hold = False
        self.straight_entry = self.crossing = False
        self.overhead_at = self.zebra_at = self.yellow_at = None
        self.unconfirmed_at = self.green_pair = None
        self.times = []
        self.previous = None
        self.lane = self.band = self.center_px = None
        self.separated = set()
        self.near_contacts = {}
        self._side_edges = {}

    def _wait(self, reason):
        return RoadGuidanceOutput(source="painted_lane", reason=reason)

    def _clear(self, reason):
        self.times.clear()
        self._side_edges.clear()
        self.previous = None
        return self._wait(reason) if self.locked else None

    def _clear_of_crossings(self, image):
        # A single transverse stop line and a bar paired with a zebra need
        # separate checks. Both paint detectors require brightness >= 150.
        if (self.crosswalk or self.crossing or self.boundary_hold
                or self.approach.aligned or self.approach.stopped):
            return False
        if image.max() < 150:
            return True
        return (transverse_bar(image, self.camera, self.offset_m) is None
                and find_stop_marking(image, self.camera, (), {"max_distance_m": 12.}) is None)

    def _bend_preview(self, image, lane, speed, signal):
        """Look further into a measured bend before the near lane starts to drift."""
        previous = self.previous
        if (not self.locked or previous is None or not 1.5 <= speed <= 3.
                or (signal is not None and (signal.state != 'none' or signal.raw_state != 'none'))):
            return False
        # Both fits must actually reach the longer target. A single edge,
        # a displaced straight lane or a lane change is not bend evidence.
        for fit in (previous, lane):
            if not (fit.reason == 'tracking' and fit.extent_m >= 10. and fit.residual_m <= .035
                    and min(fit.left_rows, fit.right_rows) >= 8
                    and max(fit.left_continuous_m, fit.right_continuous_m) >= 6.
                    and .007 <= abs(fit.quadratic) <= .02 and abs(fit.center(3.)) < .35
                    and fit.center(10.)*fit.quadratic > 0.):
                return False
        near, far = lane.center(7.), lane.center(10.)
        return (previous.quadratic*lane.quadratic > 0. and near*far > 0.
                and abs(near) < abs(far) <= 2.05 and abs(far)-abs(near) >= .35
                and 0. < abs(far)-abs(previous.center(10.)) <= .35
                and self._clear_of_crossings(image))

    def _paired_dashes(self, image, lane, *, samples=None):
        """Check the measured paint on a bend, independently of its fitted centre."""
        short, long = sorted((lane.left_continuous_m, lane.right_continuous_m))
        if not (lane.reason == "tracking" and lane.extent_m >= 10. and lane.residual_m <= .025
                and 1.5 <= short < 5. and long >= 6. and abs(lane.center(7.)) >= .5):
            return False
        rows, offsets, strength = self.detector.candidates(image) if samples is None else samples
        x = self.detector.forward[rows]
        lateral = (offsets-lane.center(x)) / np.hypot(1., lane.slope + 2.*lane.quadratic*x)
        strong = (x <= lane.extent_m) & (strength >= 25.)
        if np.any(strong & (np.abs(lateral) < 1.5)):
            return False
        # Both sides must be present in the same rows. Never bridge a missing
        # divider using a fitted curve or count several peaks on one row.
        paired = np.intersect1d(rows[strong & (np.abs(lateral+1.75) < .12)],
                                rows[strong & (np.abs(lateral-1.75) < .12)])
        if len(paired) < 12:
            return False
        depth = self.detector.forward[paired]
        runs = np.split(depth, np.flatnonzero(np.diff(paired) > 1)+1)
        if len(runs) != 2 or depth[-1]-depth[0] < 5. or runs[1][0]-runs[0][-1] < 1.:
            return False
        # The regular ground grid can sample one camera row several times
        # beyond the steering target. Require real resolution on both edges.
        half = 1.75*np.hypot(1., lane.slope + 2.*lane.quadratic*depth)
        for edge in (-half, half):
            _, v = self.camera.ground_to_image(depth, -lane.center(depth)+edge)
            if not np.isfinite(v).all():
                return False
            rows = np.rint(v)
            if (len(np.unique(rows)) < 12 or len(np.unique(rows[:len(runs[0])])) < 4
                    or len(np.unique(rows[len(runs[0]):])) < 4):
                return False
        return self._clear_of_crossings(image)

    def _clear_flank(self, image, lane, side, *, outer_only=False, start_m=2.25):
        # On a curve the empty near corner of a perspective box can
        # extend across a dashed divider. Compare a continuous shoulder
        # strip to the pavement beside it, row by row in ground space.
        x = np.arange(start_m, 7.01, .05)[:, None]
        scale = np.hypot(1., lane.slope+2.*lane.quadratic*x)
        radii = np.arange(.72 if outer_only else .0, 1.56, .04)[None, :]
        y = -lane.center(x)-side*radii*scale
        u, v = self.camera.ground_to_image(np.broadcast_to(x,y.shape), y)
        if not (np.isfinite(u).all() and np.isfinite(v).all() and (u >= 1).all()
                and (v >= 1).all() and (u < image.shape[1]-1).all() and (v < image.shape[0]-1).all()):
            return False
        sampled = cv2.remap(image, u.reshape(y.shape).astype(np.float32),
                            v.reshape(y.shape).astype(np.float32), cv2.INTER_LINEAR)
        split = 8 if outer_only else 14
        ref = np.median(sampled[:, :split], axis=1)
        strip = sampled[:, split:]
        if ref.min() < 72 or np.ptp(ref, axis=1).max() > 28:
            return False
        diff = np.abs(strip.astype(np.float32)-ref[:,None,:]).max(axis=2)
        # Isolated dark speckles are not a contiguous tyre or body edge.
        return bool(np.max(np.median(diff, axis=1)) < 28 and
                    cv2.boxFilter((diff > 38).astype(np.uint8), -1, (5,5), normalize=False).max() <= 6)

    def _outside_stripe(self, ob, lane, samples, image=None, road=None, *, near_dash_only=False):
        """A box corner may cover empty asphalt between a side car and the camera."""
        if (ob.cls not in ("car", "truck", "bus") or ob.detection_source != "detector"
                or ob.observation_age_s != 0. or ob.wiper_overlap or ob.wiper_contact_occluded):
            return False
        left, top, right, bottom = ob.box
        cam = self.camera
        # A clipped flank loses width as it leaves the field of view.
        clipped = left <= 3 or right >= cam.width - 3
        if (left <= cam.cx <= right or bottom >= cam.height - 3
                or (not clipped and right-left < 1.1*(bottom-top))):
            return False
        side = 1 if left > cam.cx else -1
        inner = left if side > 0 else right
        depth, lateral = cam.image_to_ground([inner], [bottom])
        near = float(depth[0])
        if not 1.55 <= near <= 7. or not np.isfinite(lateral[0]):
            return False
        near = max(float(self.stations[0]), near)
        if side*(-lateral[0]-lane.center(near)) < .65:
            return False
        # A dashed stripe can vanish alongside the camera. Check the
        # entire rectangle against the projected body plus clearance,
        # including both endpoints of each visible cross-section.
        x = self.stations
        half = (.5*self.body_width + .16) * np.hypot(1., lane.slope+2.*lane.quadratic*x)
        u, v = cam.ground_to_image(x, -lane.center(x)-side*half)
        contact = (v >= top) & (v <= bottom + 3)
        adjacent, opposite = ((lane.right_rows, lane.left_rows) if side > 0
                              else (lane.left_rows, lane.right_rows))
        if (not near_dash_only and 5 <= adjacent <= 12 and opposite >= 20 and lane.residual_m < .05 and contact.any() and
                np.all(side*(inner-u[contact]) >= 1.)):
            return True
        # Follow the observed divider from the contact row to where it
        # emerges from the side of the rectangle. A crossing car hides it.
        indices, offsets, _ = samples
        stations = self.detector.forward
        x = stations[indices]
        normal = np.hypot(1., lane.slope + 2.*lane.quadratic*x)
        measured = side*(offsets-lane.center(x))/normal
        hits = np.unique(indices[np.abs(measured-1.75) < .24])
        x = stations[hits]
        u, _ = cam.ground_to_image(x, -lane.center(x)-side*1.75*np.hypot(1., lane.slope+2.*lane.quadratic*x))
        # The nearest dash can be behind the camera when a car queues
        # alongside us. Check the entire visible dash ahead of it and
        # reproject the pavement-verified corner with the full margin.
        # A last sliver of the preceding dash may still be visible below
        # the box. It cannot belong to the forward run. Only skip the
        # nearest station, behind the contact, on the stricter near check.
        first = int(near < 2.65 and len(x) > 0 and x[0] == self.stations[0] and x[0] < near)
        forward_dash = x[first:first+8]
        if (clipped and ob.cls == "car" and ob.track_id is not None and image is not None
                and road is not None and lane.valid and lane.extent_m >= 9.5
                and lane.residual_m < .04 and opposite >= 28 and adjacent >= 8
                and self.stations[0] <= near <= 3.5 and self.width <= 2.6
                and np.max(np.abs(lane.center(self.stations))) < .28
                and len(forward_dash) == 8 and 6. <= forward_dash[0] <= 8.
                and forward_dash[-1]-forward_dash[0] <= 1.76
                and np.all(side*(inner-u[first:first+8]) >= 4.)
                and self._clear_flank(image, lane, side, outer_only=True)):
            a, b = self._empty_contact(ob, image, road)
            edge = a if side > 0 else b
            half = .5*self.width*np.hypot(1., lane.slope+2.*lane.quadratic*near)
            if edge != inner and side*(edge-cam.cx) > cam.fx*(half+side*lane.center(near))/near+6.:
                if near >= 2.65:
                    return not near_dash_only
                # A tall clipped box may just reach the nearest lane sample.
                # Require current road under the entire cut and independent
                # clearance of the full body down to the nearest station.
                if (self.locked and self.straight_entry and not self.crossing and not self.boundary_hold
                        and len(self.times) >= 2 and lane.reason == "tracking"
                        and ob.classification_source == "detector" and ob.score >= .8
                        and abs(lane.slope) < .035 and abs(lane.quadratic) < .002
                        and min(lane.left_continuous_m, lane.right_continuous_m) >= 1.75
                        and max(lane.left_continuous_m, lane.right_continuous_m) >= 7.
                        and side*(-lateral[0]-lane.center(near)) >= .5*self.body_width):
                    stations = self.stations
                    radius = .5*self.width*np.hypot(1., lane.slope+2.*lane.quadratic*stations)
                    limit, _ = cam.ground_to_image(stations, -lane.center(stations)-side*radius)
                    if np.all(side*(edge-limit) > 6.):
                        return True
        if near_dash_only:
            return False
        seen = x[(x >= near-.3) & (x <= min(lane.extent_m, near+5.))]
        # The gap between dashes may coincide with the empty lower
        # corner of a clipped side car. Require a full visible dash
        # where it emerges, plus a fresh pavement check under the band.
        if (clipped and 5 <= adjacent <= 12 and opposite >= 20 and lane.residual_m < .05
                and np.abs(lane.center(self.stations)).max() < .25 and near >= 2.25
                and side * -lateral[0] >= .5*self.body_width+.14):
            gap = side*(inner-u)
            start = np.flatnonzero((x >= near) & (x <= near+2.6) & (gap >= 0.) & (gap <= 18.))
            if any(i+5 < len(x) and x[i+5]-x[i] <= 1.26 for i in start):
                return True
        dash = x[(x >= near) & (x <= min(lane.extent_m, near+6.))]
        # Once the rear wheel moves forward, the dash is visible *inside*
        # the empty corner. Check two separate painted segments and the
        # pavement strip instead of treating the whole rectangle as a tyre.
        if (image is not None and road is not None and clipped and ob.cls == "car"
                and 2.75 <= near <= 4. and lane.valid and side*lane.center(7.) < -.60
                and self.width <= 2.6 and lane.residual_m < .02 and lane.extent_m >= 9.
                and opposite >= 28 and adjacent >= 8 and len(x) >= 13
                and abs(x[0]-near) <= .8 and x[7]-x[0] <= 1.76 and x[-5]-x[7] >= 3.
                and x[-1]-x[-5] <= 1.01 and self._clear_flank(image, lane, side)):
            return True
        if (image is not None and clipped and 7 <= adjacent <= 12 and opposite >= 20
                and lane.residual_m < .095 and side*lane.center(7.) < -.60
                and .5*self.body_width < 1.0 and self.width <= 3.0
                and len(dash) >= 7 and np.any(dash[6:]-dash[:-6] <= 1.51)
                and np.all(side*(inner-u[np.isin(x,dash)]) >= -5.)
                and self._clear_flank(image, lane, side)):
            return True
        # For a clipped overtake on the outside of a bend the nearest
        # visible dash may lie entirely inside the empty box corner.
        # Require both dashes and prove the corrected contact clears the
        # full projected lane, in addition to the separate motion check.
        close_pair = (opposite >= 28 and adjacent >= 10 and lane.extent_m >= 9.
                      and len(x) >= 11 and x[0] <= 2.5 and x[5]-x[0] <= 1.26
                      and x[-5] >= 8. and x[-1]-x[-5] <= 1.01)
        # A complete dash starting farther up the curve may have no
        # samples at the bonnet. Require more support on BOTH dashes.
        shifted_pair = (ob.track_id is not None and opposite >= 24 and adjacent >= 9
                        and lane.extent_m >= 8. and lane.residual_m < .015
                        and len(x) >= 16 and 3. <= x[0] <= 4. and x[8]-x[0] <= 2.01
                        and x[-7] >= 10. and x[-7]-x[8] >= 4. and x[-1]-x[-7] <= 1.51
                        and self.width <= 2.6 and 1.8 <= depth[0] <= 2.25)
        if (image is not None and road is not None and clipped and ob.cls == "car"
                and lane.valid and side*lane.center(7.) < -.60 and lane.residual_m < .025
                and (close_pair or shifted_pair) and self._clear_flank(image, lane, side)):
            a, b = self._empty_contact(ob, image, road)
            corrected = a if side > 0 else b
            stations = self.stations
            width = .5*self.width*np.hypot(1., lane.slope+2.*lane.quadratic*stations)
            projected, _ = cam.ground_to_image(stations, -lane.center(stations)-side*width)
            if corrected != inner and np.all(side*(corrected-projected) >= 4.):
                return True
        # A passing car can cover the gap between two dashes. Check
        # both segments and the strip outside the tyres independently
        # of any manhole in the middle of the lane.
        if (image is not None and clipped and opposite >= 28 and adjacent >= 8
                and lane.residual_m < .025 and self.width <= 2.6
                and np.abs(lane.center(self.stations)).max() < .25
                and side*(-lateral[0]-lane.center(near)) >= .5*self.body_width-.05
                and len(x) >= 10 and x[0] <= 2.5 and x[5]-x[0] <= 1.26
                and x[-1] >= 9. and x[-1]-x[-4] <= .76
                and self._clear_flank(image, lane, side, outer_only=True)):
            return True
        if len(seen) < 5 or seen[0] > near+.45:
            return False
        stop = np.flatnonzero((x >= near+1.) & (side*(u-inner) < 0.))
        return bool(len(stop) and x[stop[0]] <= seen[-1]
                    and np.all(np.diff(seen[seen <= x[stop[0]]]) <= .26))

    def _clear_corner_patch(self, image, road, rows, edge, side, cut, *, crossing):
        """Compare every row of the overlapping patch with the asphalt just inside it."""
        cam = self.camera
        reference = max(14, round(14*cam.width/640))
        cols = edge + side*np.arange(-reference, cut+1)
        if (image.shape[:2] != (cam.height, cam.width) or not len(rows)
                or rows[0] < 0 or rows[-1] >= cam.height or cols.min() < 0 or cols.max() >= cam.width
                or not np.all(road[np.ix_(rows*road.shape[0]//cam.height, cols*road.shape[1]//cam.width)] >= .5)):
            return False
        patch = image[np.ix_(rows, cols)].astype(np.float32)
        ref = np.median(patch[:, :reference], axis=1)
        # At a crossing the divider may have ended. Keep the stricter colour
        # and contrast limits there, with no resampling of possible tyre edges.
        if crossing:
            if ref.min() < 80 or ref.max() > 170 or np.ptp(patch, axis=2).max() > 30:
                return False
        elif ref.min() < 72 or np.ptp(ref, axis=1).max() > 28:
            return False
        diff = np.abs(patch-ref[:, None]).max(axis=2)
        contrast, speckles = (15, 5) if crossing else (28, 6)
        return bool(np.median(diff, axis=1).max() < contrast and cv2.boxFilter(
            (diff > 42).astype(np.uint8), -1, (5, 5), normalize=False,
            borderType=cv2.BORDER_CONSTANT).max() <= speckles)

    def _crossing_corner(self, ob, image, road):
        """Verify the entire overlapping corner of a clipped car on a straight crossing."""
        a, top, b, bottom = map(round, ob.box)
        cam = self.camera
        # Window dimensions are relative to the reference 640 x 480 exposure.
        sx, sy = cam.width/640., cam.height/480.
        if (ob.cls != "car" or ob.detection_source != "detector" or ob.track_id is None
                or ob.observation_age_s != 0. or ob.wiper_overlap or ob.wiper_contact_occluded
                or image.shape[:2] != (cam.height, cam.width) or not 1.7 <= self.width <= 2.6
                or not 340*sy <= bottom <= 414*sy or bottom-top < 100*sy or b-a < 120*sx):
            return False
        side = 1 if a > cam.cx and b >= cam.width-3*sx else -1 if b < cam.cx and a <= 3*sx else 0
        if not side:
            return False
        # Inspect a rectangle containing the full projected intersection
        # with the car box, including the row below the near end of the band.
        inner = a if side > 0 else b
        # A different lens or pitch can put the same rows outside the
        # measured near range of the reference camera (rows 340 to 414).
        depth, _ = cam.image_to_ground([inner], [bottom])
        if not 2.08 <= depth[0] <= 3.63:
            return False
        x = np.arange(1.8, 7.01, .025)
        u, v = cam.ground_to_image(x, np.full_like(x, -side*self.width*.5))
        overlap = (v <= bottom+2*sy) & (side*(u-inner) >= -6*sx)
        if not overlap.any():
            return False
        cut = math.ceil(np.max(side*(u[overlap]-inner)) + 8*sx)
        start = math.floor(v[overlap].min() - 2*sy)
        if (not max(4, 4*sx) <= cut <= min(44*sx, .23*(b-a))
                or not max(6, 6*sy) <= bottom-start <= 50*sy):
            return False
        return self._clear_corner_patch(image, road, np.arange(start, bottom+1), inner, side, cut, crossing=True)

    def _near_contact(self, ob, image, road, samples):
        """Verify a clipped car's contact against a continuous lane divider."""
        lane, cam = self.lane, self.camera
        if (not self.locked or self.crossing or not lane or not lane.valid
                or road is None or image.shape[:2] != (cam.height, cam.width)
                or lane.residual_m >= .05 or min(lane.left_rows, lane.right_rows) < 8
                or ob.cls != "car"
                or ob.track_id is None or ob.detection_source != "detector" or ob.observation_age_s
                or ob.wiper_overlap or ob.wiper_contact_occluded):
            return None
        a, top, b, bottom = ob.box
        side = 1 if a > cam.cx and b >= cam.width-3 else -1 if b < cam.cx and a <= 3 else 0
        if not side or bottom >= cam.height-3 or b-a < 100 or bottom-top < 60:
            return None
        inner = a if side > 0 else b
        depth, inner_lateral = cam.image_to_ground([inner], [bottom])
        start = self.stations[0]
        # As an outside car pulls ahead, its far corner moves towards
        # the image centre while the tyre is still beyond the divider.
        # Require measured paint through that entire overlap and a clear
        # contact outside both the fitted lane band and the vehicle nose.
        if start <= depth[0] <= self.stations[-1]:
            if (lane.reason != "tracking" or len(self.times) < 2
                    or ob.classification_source != "detector" or not ob.score >= .60
                    or side*lane.center(7.) >= -.60 or abs(lane.center(3.)) > .28
                    or min(lane.left_continuous_m, lane.right_continuous_m) < 5.
                    or not self._continuous_divider(lane, samples, side, inner, depth[0])
                    or not self._clear_flank(image, lane, side)):
                return None
            span = self._empty_contact(ob, image, road, divider=lane)
            edge = span[0 if side > 0 else 1]
            x, y = cam.image_to_ground([edge], [bottom])
            half = .5*self.width
            normal = math.hypot(1., lane.slope+2.*lane.quadratic*x[0])
            if (edge != inner and start <= x[0] <= self.stations[-1] and -side*y[0] > half
                    and side*(-y[0]-lane.center(x[0])) > half*normal):
                return span
            return None
        # One additional station is allowed on any camera. Require
        # both stripes, a centred fit and actual pavement through the full
        # extra strip, including the area above the bottom-edge patch.
        step = self.stations[1]-start
        extended = depth[0] < start-step
        if lane.residual_m >= .04 or not start-2*step <= depth[0] < start:
            return None
        # A straight lane can be offset from the camera. At the bonnet the
        # box of a parked car then spans more empty pavement than a fixed
        # fraction of its width. Measure the required cut in the lane frame.
        if (self.straight_entry and len(self.times) >= 2 and -side*inner_lateral[0] >= .4*self.body_width
                and lane.reason == "tracking" and ob.classification_source == "detector"
                and ob.score >= .60 and min(lane.left_rows, lane.right_rows) >= 12
                and (lane.right_continuous_m if side > 0 else lane.left_continuous_m) >= 7.
                and np.max(np.abs(lane.center(self.stations))) <= .45
                and np.ptp(lane.center(self.stations)) < .15
                and self._continuous_divider(lane, samples, side, inner, start)):
            half = .5*self.width*math.hypot(1., lane.slope+2.*lane.quadratic*start)
            boundary = max(half, half+side*lane.center(start))
            edge, _ = cam.ground_to_image(depth, [-side*boundary])
            cut = math.ceil(side*(edge[0]-inner))+3
            _, row = cam.ground_to_image([start], [-lane.center(start)-side*1.75])
            rows = np.arange(int(row[0]), math.ceil(bottom)+1)
            if (0 < cut <= min(.45*(b-a), .16*cam.width) and len(rows)
                    and self._clear_flank(image, lane, side, outer_only=True, start_m=depth[0])
                    and self._visible_divider(image, rows, side, lane, False, road)):
                span = self._empty_contact(ob, image, road, required_cut=cut, first_row=rows[0])
                if span != (a, b):
                    return span
        bend = not self.straight_entry or max(abs(lane.center(self.stations))) > .28
        # The far end of a neighbouring car projects towards the optical
        # axis on an outside bend. Require two long, current stripes and
        # unobstructed asphalt from the box foot through the entire turn.
        if bend and (extended or len(self.times) < 2 or lane.reason != "tracking"
                     or ob.classification_source != "detector" or self.width > 2.6
                     or side*lane.center(7.) >= -.60 or abs(lane.center(3.)) > .28
                     or min(lane.left_continuous_m, lane.right_continuous_m) < 5.
                     or not self._clear_flank(image, lane, side, start_m=depth[0])):
            return None
        if extended and (min(lane.left_rows, lane.right_rows) < 24
                         or lane.residual_m >= .02 or max(abs(lane.center(self.stations))) > .10):
            return None
        if not self._continuous_divider(lane, samples, side, inner, start):
            return None
        span = self._empty_contact(ob, image, road)
        edge = span[0 if side > 0 else 1]
        # The untrimmed part must clear the full body and both margins.
        _, contact = cam.image_to_ground([edge], [bottom])
        if (edge == inner or not side*(-contact[0]-lane.center(start)) > .5*self.width
                or (bend and not -side*contact[0] > .5*self.width)):
            return None
        # No extrapolated paint. Check every intervening pixel row down
        # to the bottom of the box against the adjacent asphalt.
        _, row = cam.ground_to_image([start], [-lane.center(start)-side*1.75])
        if not np.isfinite(row[0]) or not 0 <= row[0] <= bottom:
            return None
        rows = np.arange(int(row[0]), int(bottom)+1)
        if extended or bend:
            strip = np.arange(math.floor(min(inner, edge)), math.ceil(max(inner, edge))+1)
            if not np.all(road[np.ix_(rows*road.shape[0]//cam.height, strip*road.shape[1]//cam.width)] >= .5):
                return None
        return span if self._visible_divider(image, rows, side, lane, bend) else None

    def _visible_divider(self, image, rows, side, lane, bend, road=None):
        cam, start = self.camera, self.stations[0]
        x, _ = cam.image_to_ground(np.full_like(rows, cam.cx), rows)
        centre = lane.center(x) if bend else np.full_like(x, lane.center(start))
        u, _ = cam.ground_to_image(x, -centre-side*1.75)
        if not np.isfinite(u).all():
            return False
        scale = 1. if road is None else cam.width/640.
        cols = np.rint(u[:, None] + side*scale*np.array([-18, -15, -12, -2, 0, 2])).astype(int)
        if np.any(cols < 0) or np.any(cols >= cam.width):
            return False
        if road is not None:
            edge, _ = cam.ground_to_image(x, -centre-side*.5*self.width)
            if not np.all((edge >= 0.) & (edge < cam.width)):
                return False
            strip = np.arange(math.floor(min(edge.min(), u.min())), math.ceil(max(edge.max(), u.max()))+1)
            if (strip[0] < 0 or strip[-1] >= cam.width or not np.all(
                    road[np.ix_(rows*road.shape[0]//cam.height, strip*road.shape[1]//cam.width)] >= .95)):
                return False
        pixels = image[rows[:, None], cols].astype(np.float32)
        paint = np.median(pixels[:, 3:], axis=1)
        asphalt = np.median(pixels[:, :3], axis=1)
        return bool(np.all((paint >= 150) & (paint-asphalt >= 28)) and np.ptp(paint, axis=1).max() < 36)

    def _clear_dashed_flank(self, image, road, side, inner, depth):
        """Require a paired dash ahead and an unobstructed strip up to the full box."""
        lane, cam = self.lane, self.camera
        adjacent, opposite = lane.left_continuous_m, lane.right_continuous_m
        if side > 0:
            adjacent, opposite = opposite, adjacent
        if not (1.5 <= adjacent < 5. and opposite >= 6. and self.stations[0] <= depth < self.stations[-1]):
            return False
        rows, offsets, strength = self.detector.candidates(image)
        x = self.detector.forward[rows]
        lateral = side*(offsets-lane.center(x))/np.hypot(1., lane.slope+2.*lane.quadratic*x)
        strong = (depth < x) & (x <= lane.extent_m) & (strength >= 20.)
        paired = np.intersect1d(rows[strong & (np.abs(lateral-1.75) < .12)],
                                rows[strong & (np.abs(lateral+1.75) < .12)])
        if len(paired) < 7 or not np.any(paired[6:]-paired[:-6] == 6):
            return False
        # Check the entire box against the projected vehicle plus an extra
        # margin. Do not trim any corner or extrapolate below the lane fit.
        x = np.r_[depth, self.stations[self.stations > depth]]
        half = (.5*self.width+.25)*np.hypot(1., lane.slope+2.*lane.quadratic*x)
        edge = -lane.center(x)-side*half
        u, v = cam.ground_to_image(np.r_[x, x[::-1]], np.r_[edge, -lane.center(x[::-1])])
        if not np.all(side*(inner-u[:len(x)]) > 0.):
            return False
        h, w = road.shape
        pixels = np.rint(np.column_stack((u*w/cam.width, v*h/cam.height)))
        if not np.all((pixels >= 0.) & (pixels < [w, h])):
            return False
        strip = cv2.fillPoly(np.zeros_like(road, dtype=np.uint8), [pixels.astype(np.int32)], 1)
        return (np.all(road[strip != 0] >= .95) and self._clear_flank(image, lane, side, outer_only=True))

    def departing_flanks(self, image, road, obstacles, t, speed, prediction):
        """Recognize a passing flank while paint is still being rechecked."""
        prior, self._side_edges = self._side_edges, {}
        lane, cam = self.lane, self.camera
        if (not self.locked or not self.straight_entry or self.boundary_hold or self.crossing
                or self.crosswalk or not lane or not lane.valid or lane.reason != 'tracking'
                or not self.times or self.times[-1] != t or len(self.times) > 2
                or not 0. < speed <= 3. or not cam.calibrated or road is None
                or image.shape[:2] != (cam.height, cam.width) or not road.size or road.ndim != 2
                or not lane.residual_m < .04 or min(lane.left_rows, lane.right_rows) < 8):
            return set()
        offset = np.max(np.abs(lane.center(self.stations)))
        straight = (prediction is not None and prediction.valid and not prediction.wiper_guard_active
                    and prediction.motion_observation_status == 'observed'
                    and prediction.motion_observation_age_s == 0. and abs(prediction.yaw_rate_deg_s) < 2.)
        confirmed = set()
        for ob in obstacles:
            if (ob.in_corridor or ob.ttc_s != math.inf or ob.cls != 'car' or ob.track_id is None
                    or not ob.score >= .60 or ob.detection_source != 'detector'
                    or ob.classification_source != 'detector' or ob.observation_age_s
                    or ob.wiper_contact_occluded or ob.wiper_overlap
                    or ob.distance_source != 'metric3d' or ob.distance_status not in ('partial', 'low')
                    or ob.distance_target != 'visible_surface' or not 0. < ob.distance_confidence < .25
                    or ob.distance_conflict or ob.distance_borrowed or not ob.distance_valid
                    or not 0. < ob.distance_forward_m <= self.stations[0] or ob.distance_m <= 0.
                    or not abs(ob.distance_lateral_m) <= ob.distance_m):
                continue
            a, top, b, bottom = ob.box
            side = 1 if a > cam.cx and b >= cam.width-3 else -1 if b < cam.cx and a <= 3 else 0
            if (not side or not 0. <= a < b <= cam.width or not 0. < top < bottom < cam.height-3
                    or not 0. < ob.distance_depth_m < math.inf):
                continue
            inner = a if side > 0 else b
            start = self.stations[0]
            depth, lateral = cam.image_to_ground([inner], [bottom])
            # During a refit the full current band may already be clear
            # although steering still needs a third observation. Only use
            # this to avoid creating a new queue, never to validate a path.
            if (len(self.times) == 2 and id(ob) in self.separated
                    and self.separated_band is not None and self.separated_band.shape == road.shape
                    and offset <= .25
                    and ob.distance_status == 'partial' and start <= depth[0] <= 4.
                    and -side*ob.distance_lateral_m > .5*self.body_width
                    and -side*lateral[0] > .5*self.width
                    and side*(-lateral[0]-lane.center(depth[0])) > .5*self.width+.15
                    and np.all(road[self.separated_band] >= .95)
                    and self._clear_flank(image, lane, side)):
                confirmed.add(id(ob))
                continue
            if lane.residual_m >= .025:
                continue
            # Use the current bearing and unfiltered depth. The displayed
            # range may include scaling and temporal limits near the camera.
            surface = -side*ob.distance_lateral_m/ob.distance_m*ob.distance_depth_m
            clearance = .5*self.width + .25 + max(0., side*lane.center(start))
            if not surface > clearance or not -side*lateral[0] > clearance:
                continue
            if depth[0] >= start:
                # An overtaking car grows wider on screen. Require two fresh
                # observations of the same receding surface outside the body.
                # The first clipped exposure may be too short for 'partial'.
                if (not offset <= .25 or not -side*ob.distance_lateral_m > .5*self.body_width
                        or not self._clear_dashed_flank(image, road, side, inner, depth[0])):
                    continue
                key = (ob.track_id, side, 'surface')
                before = prior.get(key)
                if len(self.times) == 1:
                    self._side_edges[key] = (t, surface)
                elif (straight and ob.distance_status == 'partial' and before and before[0] == self.times[-2]
                      and 0. < t-before[0] <= .35 and surface > before[1]):
                    confirmed.add(id(ob))
                continue
            if (not 1.75 <= depth[0] < start or ob.distance_status != 'partial'
                    or min(lane.left_rows, lane.right_rows) < 12 or not offset <= .10
                    or b-a > .20*cam.width
                    or (lane.right_continuous_m if side > 0 else lane.left_continuous_m) < 5.
                    or not self._continuous_divider(lane, self.detector.candidates(image), side, inner, start)):
                continue
            _, row = cam.ground_to_image([start], [-lane.center(start)-side*1.75])
            if not 0. <= row[0] < bottom:
                continue
            rows = np.arange(int(row[0]), math.ceil(bottom)+1)
            if not self._visible_divider(image, rows, side, lane, False, road):
                continue
            key = (ob.track_id, side)
            if len(self.times) == 1:
                self._side_edges[key] = (t, inner)
                continue
            before = prior.get(key)
            if (straight and before and before[0] == self.times[-2] and 0. < t-before[0] <= .35
                    and side*(inner-before[1]) >= .025*cam.width):
                confirmed.add(id(ob))
        return confirmed

    def _visible_pavement(self, image, mask, pavement, road_pixels, obstacles, *, crossing=False, samples=None):
        selected = mask != 0
        if np.all(pavement[selected] >= .5):
            return True
        # Never infer any missing road under a car. Only relax rectangular
        # padding when the full band is independently segmented as road.
        if road_pixels is None or not np.all(road_pixels[selected] >= .5):
            return False
        h, w = mask.shape
        confirmed = set()
        for ob in obstacles:
            left, top, right, bottom = ob.box
            a, c = np.clip([int(left*w/self.camera.width)-3, int(right*w/self.camera.width)+4], 0, w)
            b, d = np.clip([int(top*h/self.camera.height)-3, int(bottom*h/self.camera.height)+4], 0, h)
            if not selected[b:d, a:c].any():
                continue
            if crossing:
                if not self._crossing_corner(ob, image, road_pixels):
                    return False
                confirmed.add(id(ob))
                continue
            if samples is None:
                samples = self.detector.candidates(image)
            contact = self._near_contact(ob, image, road_pixels, samples)
            if contact is not None:
                self.near_contacts[id(ob)] = contact
            elif not self._outside_stripe(ob, self.lane, samples, image, road_pixels):
                return False
            confirmed.add(id(ob))
        self.separated = confirmed
        self.separated_band = selected if confirmed else None
        return bool(confirmed)

    def _paved_lane_corner(self, ob, image, road, x1, y1, x2, y2):
        """Check only the masked part of the measured lane behind a visible divider."""
        lane, cam = self.lane, self.camera
        if (not self.locked or not self.straight_entry or self.crossing
                or lane.reason != 'tracking' or lane.residual_m >= .05
                or min(lane.left_rows, lane.right_rows) < 8
                or ob.cls != 'car' or ob.track_id is None or not ob.score >= .60
                or ob.classification_source != 'detector' or ob.detection_source != 'detector'
                or ob.observation_age_s != 0. or ob.wiper_overlap or ob.wiper_contact_occluded):
            return False
        a, top, b, bottom = ob.box
        side = 1 if a > cam.cx else -1 if b < cam.cx else 0
        inner = a if side > 0 else b
        depth, _ = cam.image_to_ground([inner], [bottom])
        length = lane.right_continuous_m if side > 0 else lane.left_continuous_m
        if not side or not self.stations[0] <= depth[0] <= self.stations[-1]:
            return False
        samples = self.detector.candidates(image)
        if length >= 5.:
            if (not self._continuous_divider(lane, samples, side, inner, depth[0])
                    or not self._clear_flank(image, lane, side, outer_only=True)):
                return False
        # A centre marking or cover can spoil the wide asphalt reference.
        # Require the near dash's measured clearance and recheck the exact
        # overlap below. Keep the original contact for independent paths.
        elif (ob.in_corridor or ob.ttc_s != math.inf or self.crosswalk
              or not self._outside_stripe(ob, lane, samples, image, road, near_dash_only=True)):
            return False
        # The fixed contact patch can extend past the stripe onto the other
        # car's tyre. Bound this check to the actual overlap including padding.
        h, w = road.shape
        x, y, dx, dy = cv2.boundingRect(self.separated_band[y1:y2, x1:x2].view(np.uint8))
        if (not dx or dx*cam.width/w > .23*(b-a) or dy*cam.height/h > .4*(bottom-top)
                or y1+y+dy != y2 or (x != 0 if side > 0 else x1+x+dx != x2)):
            return False
        left = (x1+x)*cam.width//w
        right = math.ceil((x1+x+dx)*cam.width/w)-1
        edge = left if side > 0 else right
        rows = np.arange((y1+y)*cam.height//h, math.ceil(y2*cam.height/h))
        return self._clear_corner_patch(image, road, rows, edge, side, right-left, crossing=False)

    def verified_corners(self, image, road, obstacles):
        """Only expose observed pavement between the detector edge and the contact edge.

        The same padded rectangles as the road preview are kept for every
        other object, including another box overlapping a verified corner.
        No pixels outside the measured, fully checked lane can be restored.
        """
        if not self.separated or self.separated_band is None or road is None:
            return {}, None
        contacts = {id(ob): self.contact_span(ob, image, road)
                    for ob in obstacles if id(ob) in self.separated}
        h, w = road.shape
        allowed = np.zeros((h, w), dtype=bool)
        blocked = np.zeros_like(allowed)
        for ob in obstacles:
            a, b, c, d = ob.box
            left, right = contacts.get(id(ob), (a, c))
            y1, y2 = np.clip([int(b*h/self.camera.height)-3, int(d*h/self.camera.height)+4], 0, h)
            x1, x2 = np.clip([int(left*w/self.camera.width)-3, int(right*w/self.camera.width)+4], 0, w)
            # Keep the full contact for independent motion and obstacle checks.
            # This exception applies solely to segmented pixels of the lane.
            if (id(ob) in contacts and left == a and right == c
                    and self._paved_lane_corner(ob, image, road, x1, y1, x2, y2)):
                allowed[y1:y2, x1:x2] = True
                continue
            blocked[y1:y2, x1:x2] = True
            if left > a or right < c:
                x1, x2 = np.clip([int(a*w/self.camera.width)-3, int(c*w/self.camera.width)+4], 0, w)
                allowed[y1:y2, x1:x2] = True
        allowed &= self.separated_band & ~blocked & (road >= .5)
        return contacts, allowed if allowed.any() else None

    def anchor_corners(self, image, road, obstacles, anchor_mask):
        """Recheck a clipped box just outside paint where the path blends to the vehicle."""
        lane, cam = self.lane, self.camera
        if (self.center_px is None or not self.straight_entry or self.crossing or self.crosswalk
                or self.boundary_hold or not lane or not lane.valid or lane.reason != 'tracking'
                or not cam.calibrated or image.shape[:2] != (cam.height, cam.width)
                or road is None or road.shape != anchor_mask.shape or not road.size
                or not lane.residual_m < .05 or lane.extent_m < 9.5 or min(lane.left_rows, lane.right_rows) < 8
                or not np.max(np.abs(lane.center(self.stations))) < .25 or self.width > 2.6):
            return
        h, w = road.shape
        boxes = []
        for ob in obstacles:
            a, b, c, d = ob.box
            if not (0. <= a < c <= cam.width and 0. <= b < d <= cam.height):
                return
            boxes.append((int(a*w/cam.width)-3, int(b*h/cam.height)-3,
                          int(c*w/cam.width)+4, int(d*h/cam.height)+4))
        for ob, (left, _, right, end) in zip(obstacles, boxes):
            # At smaller mask sizes the padded box can touch both bands.
            # Leave the paint itself to verified_corners below.
            if (ob.in_corridor or ob.cls != 'car' or ob.track_id is None
                    or ob.classification_source != 'detector' or not ob.score >= .60 or ob.ttc_s != math.inf
                    or ob.detection_source != 'detector' or ob.observation_age_s != 0.
                    or ob.wiper_contact_occluded or ob.wiper_overlap or end > h):
                continue
            a, top, b, bottom = ob.box
            side = 1 if a > cam.cx and b >= cam.width-3 else -1 if b < cam.cx and a <= 3 else 0
            # The verified paint band ends at the first ground station.
            # A clipped neighbour's rectangle can extend below it. Reuse
            # only this exposure's measured contact, retaining its padding.
            if side and id(ob) in self.separated and bottom >= self.center_px[0, 1]:
                length = lane.right_continuous_m if side > 0 else lane.left_continuous_m
                if length < 5.:
                    continue
                span = self.near_contacts.get(id(ob))
                # A short opposite dash cannot prove a near contact for
                # obstacle ranging. The straight anchor alone may use the
                # measured empty corner if the adjacent divider continues
                # through every row down to the foot of the box.
                check_road = None
                if span is None:
                    inner = a if side > 0 else b
                    depth, _ = cam.image_to_ground([inner], [bottom])
                    if (not 1.75 <= depth[0] < self.stations[0] or length < 6.
                            or not lane.residual_m < .025 or np.max(np.abs(lane.center(self.stations))) > .12
                            or not self._continuous_divider(lane, self.detector.candidates(image), side,
                                                            inner, self.stations[0])):
                        continue
                    span = self.contact_span(ob, image, road)
                    check_road = road
                contact = span[0 if side > 0 else 1]
                x1, x2 = ((left, int(contact*w/cam.width)-3) if side > 0 else
                          (int(contact*w/cam.width)+4, right))
                _, v = cam.ground_to_image([self.stations[0]], [-lane.center(self.stations[0])-side*1.75])
                if not np.isfinite(v[0]) or not 0. <= v[0] <= bottom:
                    continue
                start = int(v[0]*h/cam.height)
                if (not 0 <= x1 < x2 <= w or start >= end
                        or any(other is not ob and l < x2 and r > x1 and y < end and z > start
                               for other, (l, y, r, z) in zip(obstacles, boxes))):
                    continue
                rows = np.arange(start*cam.height//h, math.ceil(end*cam.height/h))
                lo, hi = x1*cam.width//w, math.ceil(x2*cam.width/w)-1
                if not self._visible_divider(image, rows, side, lane, False, check_road):
                    continue
                if check_road is not None:
                    # Keep the contact padding outside the whole vehicle
                    # band. Never restore a pixel beyond the observed ROI.
                    _, y = cam.image_to_ground([hi if side > 0 else lo], [bottom])
                    if not -side*y[0] > .5*self.width + max(0., side*lane.center(self.stations[0])):
                        continue
                    end = min(end, int(h*self.road_bottom))
                    rows = rows[rows < math.ceil(end*cam.height/h)]
                    if not np.all(road[start:end, x1:x2] >= .95):
                        continue
                if (self._clear_corner_patch(image, road, rows, lo if side > 0 else hi,
                                                     side, hi-lo, crossing=False)):
                    anchor_mask[start:end, x1:x2] = 1
                continue
            if (not side or b-a < .15*cam.width or bottom-top < .15*cam.height
                    or (lane.left_continuous_m if side > 0 else lane.right_continuous_m) < 5.):
                continue
            inner = a if side > 0 else b
            depth, lateral = cam.image_to_ground([inner], [bottom])
            if (not self.stations[0] <= depth[0] <= 3.5 or not -side*lateral[0] > .5*self.body_width+.1
                    or not self._outside_stripe(ob, lane, self.detector.candidates(image), image, road)
                    or not self._clear_flank(image, lane, side)):
                continue
            # Only the near margin of a centred vehicle can differ from
            # the measured stripe. Bound the patch by that projection.
            edge = left*cam.width//w if side > 0 else math.ceil(right*cam.width/w)-1
            last = math.ceil(end*cam.height/h)
            rows = np.arange(last-int(.25*(bottom-top)), last)
            x, _ = cam.image_to_ground(np.full_like(rows, edge), rows)
            u, _ = cam.ground_to_image(x, np.full_like(x, -side*.5*self.width))
            overlap = side*(u-edge)
            if not np.isfinite(overlap).all() or overlap.max() <= 0. or overlap[0] >= 0.:
                continue
            start = int(rows[np.argmax(overlap >= 0.)]*h/cam.height)
            extent = edge+side*math.ceil(overlap.max())
            x1, x2 = (left, int(extent*w/cam.width)+1) if side > 0 else (int(extent*w/cam.width), right)
            outer = math.ceil(x2*cam.width/w)-1 if side > 0 else x1*cam.width//w
            cut = side*(outer-edge)
            if (not 0 < cut <= .15*(b-a) or not 0 <= x1 < x2 <= w
                    or not np.any(anchor_mask[start:end, x1:x2] == 0)
                    or any(other is not ob and l < x2 and r > x1 and y < end and z > start
                           for other, (l, y, r, z) in zip(obstacles, boxes))):
                continue
            rows = np.arange(start*cam.height//h, last)
            if self._clear_corner_patch(image, road, rows, edge, side, cut, crossing=False):
                patch = np.s_[start:end, x1:x2]
                clear = road[patch] >= .5
                if self.separated_band is not None:
                    clear &= ~self.separated_band[patch]
                anchor_mask[patch] |= clear

    def distant_queue_flanks(self, image, road, obstacles, t):
        """Separate queue labels across a visible solid divider, never occupancy.

        At long range the depth model can compress a car in the opposite
        lane into the queue. Follow actual paint from the measured straight
        lane all the way up to the vehicle. No extrapolated lane fit can
        establish separation and no part of the car can supply the paint.
        """
        lane, cam = self.lane, self.camera
        if (not self.locked or not self.straight_entry or self.boundary_hold or self.crossing
                or not self.times or self.times[-1] != t or self.band is None
                or image is None or road is None or not cam.calibrated
                or image.shape[:2] != (cam.height, cam.width)
                or lane is None or not lane.valid or lane.reason != "tracking"
                or not (lane.residual_m < .04 and lane.extent_m >= 9.5)
                or min(lane.left_rows, lane.right_rows) < 8
                or not np.max(np.abs(lane.center(self.stations))) < .25):
            return set()
        outside = set()
        for ob in obstacles:
            if (ob.cls != 'car' or ob.in_corridor or ob.zone != 'far' or not ob.distance_valid
                    or ob.track_id is None or sum(o.track_id == ob.track_id for o in obstacles) != 1
                    or ob.detection_source != 'detector' or ob.classification_source != 'detector'
                    or ob.observation_age_s != 0. or ob.wiper_overlap or ob.wiper_contact_occluded
                    or ob.distance_conflict or ob.distance_borrowed or not .6 <= ob.score <= 1.
                    or ob.distance_source == 'track_predicted' or not 4. < ob.distance_forward_m < math.inf
                    or not math.isfinite(ob.distance_lateral_m)):
                continue
            boxes = [ob.box] if ob.detector_box is None else [ob.box, ob.detector_box]
            if not all(1. < a < u < cam.width-2 and 1. < y < v < cam.height-2
                       and u-a >= v-y >= 8. for a, y, u, v in boxes):
                continue
            left, right = min(box[0] for box in boxes), max(box[2] for box in boxes)
            side = -1 if right < cam.cx else 1 if left > cam.cx else 0
            continuous = lane.left_continuous_m if side < 0 else lane.right_continuous_m
            if not side or continuous < 7. or not -side*ob.distance_lateral_m > 0.:
                continue
            foot = math.ceil(max(box[3] for box in boxes))
            if self._observed_queue_divider(image, road, side, right if side < 0 else left, foot):
                outside.add(id(ob))
        return outside

    def _observed_queue_divider(self, image, road, side, inner, foot):
        cam = self.camera
        _, end = cam.ground_to_image([self.stations[-1]], [0.])
        if not foot+6 < end[0] < cam.height-1:
            return False
        rows = np.arange(foot, int(end[0])+1)
        depth, _ = cam.image_to_ground(np.full_like(rows, cam.cx, dtype=float), rows)
        if not np.all(np.isfinite(depth) & (depth > 0.)) or not 10. <= depth[0] <= 25.:
            return False
        # Sample a narrow strip around the last observed straight heading.
        # The projection is only a search region. Every row must contain
        # paint, brighter than the visible lane surface on the same row.
        # Oversample the nearest row so projection cannot skip a column
        # and jump between the two edges of a double line.
        offsets = np.linspace(1.48, 2.02, 1+math.ceil(2.*.54*cam.fx/depth[-1]))
        centre = self.lane.center(self.stations[-1])
        forward = np.broadcast_to(depth[:, None], (len(rows), len(offsets)))
        lateral = np.broadcast_to(-centre-side*offsets, forward.shape)
        u, _ = cam.ground_to_image(forward.ravel(), lateral.ravel())
        if not np.isfinite(u).all():
            return False
        cols = np.rint(u.reshape(forward.shape)).astype(int)
        asphalt = cols[:, :1]-side*np.arange(2, 6)
        sample = np.hstack((asphalt, cols))
        if (sample.min() < 0 or sample.max() >= cam.width or not np.all(
                road[rows[:, None]*road.shape[0]//cam.height, sample*road.shape[1]//cam.width] >= .90)):
            return False
        pixels = image[rows[:, None], sample]
        hue, sat, value = cv2.split(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV))
        contrast = value[:, 4:] >= np.median(value[:, :4], axis=1, keepdims=True)+20.
        paint = (contrast & (hue[:, 4:] >= 14) & (hue[:, 4:] <= 40)
                 & (sat[:, 4:] >= 35) & (value[:, 4:] >= 140))
        # Repeated samples of one bright pixel do not establish a stripe.
        adjacent = paint[:, 1:] & paint[:, :-1] & (np.abs(np.diff(cols)) == 1)
        if not adjacent.any(axis=1).all():
            return False
        # A smoothed box can lag a cut-in. Both full boxes and a spare
        # pixel must remain outside the measured stripe at the contact.
        edge = np.min(np.where(adjacent, side*cols[:, 1:], np.inf), axis=1)
        return bool(np.max(np.abs(np.diff(edge))) <= 3.
                    and np.all(side*inner > edge[:2]+1.))

    def queue_flanks(self, image, road, obstacles):
        """Local paint evidence for stop placement when the full road band is blocked."""
        lane = self.lane
        if (self.band is None or self.times or not self.locked or self.crossing
                or self.boundary_hold or not self.straight_entry or road is None
                or lane is None or not lane.valid or lane.reason != "tracking"
                or not (lane.residual_m < .04 and lane.extent_m >= 9.5)
                or min(lane.left_rows, lane.right_rows) < 8
                or not np.max(np.abs(lane.center(self.stations))) < .3):
            return set()
        # The current projection exists before _visible_pavement can reject
        # the band. Do not infer the missing road or change lane occupancy.
        outside = set()
        for ob in obstacles:
            if (ob.cls != "car" or ob.in_corridor or not ob.distance_valid
                    or ob.track_id is None or ob.detection_source != "detector"
                    or ob.classification_source != "detector" or ob.observation_age_s != 0.
                    or not ob.score >= .6 or ob.wiper_overlap or ob.wiper_contact_occluded
                    or ob.distance_conflict or ob.distance_borrowed or ob.ttc_s != math.inf):
                continue
            a, top, b, bottom = ob.box
            side = 1 if a > self.camera.cx else -1 if b < self.camera.cx else 0
            if (not side or not (b-a >= bottom-top > 0.) or not math.isfinite(ob.y_m)
                    or side*ob.y_m > -2.):
                continue
            inner = a if side > 0 else b
            depth, lateral = self.camera.image_to_ground([inner], [bottom+1.])
            if (not self.stations[0] <= depth[0] < self.stations[-1]
                    or not side*(-lateral[0]-lane.center(depth[0])) >= self.width/2+.25):
                continue
            if ob.detector_box is not None and tuple(ob.detector_box) != tuple(ob.box):
                continue
            if self._clear_dashed_flank(image, road, side, inner, float(depth[0])):
                outside.add(id(ob))
        return outside

    def beside_approach(self, image, road, obstacles):
        """IDs of flanking cars that cannot be a lead in the current straight band."""
        lane = self.lane
        outside = set()
        if (not self.locked or self.crossing or not self.straight_entry or road is None
                or not lane or not lane.valid):
            return outside
        if lane.reason == "stop_approach":
            # Depth estimates compress the opposite queue into our lane.
            # Use the visible stop bar and the entire near edge of each
            # box, never just its centre. This affects stop placement only.
            bar = self.approach.current
            if (not self.crosswalk or bar is None or bar.kind != "stop_line"
                    or not 0 < bar.distance_m <= 8. or not math.isfinite(bar.row_v)):
                return outside
            for ob in obstacles:
                if (ob.cls != "car" or ob.in_corridor or not ob.distance_valid
                        or ob.observation_age_s or ob.detection_source != "detector"
                        or ob.wiper_overlap or ob.wiper_contact_occluded):
                    continue
                left, top, right, bottom = ob.box
                if (left <= self.camera.cx <= right or bottom >= bar.row_v-5
                        or right-left < 8 or bottom-top < 6):
                    continue
                inner = right if right < self.camera.cx else left
                depth, lateral = self.camera.image_to_ground([inner], [bottom+1.])
                if (np.isfinite([depth[0], lateral[0]]).all()
                        and depth[0] > bar.distance_m+.84+3.
                        and abs(lateral[0]) > self.width*.5+.25):
                    outside.add(id(ob))
            return outside
        if not lane.residual_m < .095 or min(lane.left_rows, lane.right_rows) < 5:
            return outside
        noisy_fit = lane.residual_m >= .05
        samples = None
        for ob in obstacles:
            if ob.cls != "car" or ob.in_corridor or not ob.distance_valid:
                continue
            if id(ob) in self.near_contacts and id(ob) in self.separated:
                outside.add(id(ob))
                continue
            a, _, b, bottom = ob.box
            x, y = self.camera.image_to_ground([.5*(a+b)], [bottom])
            if not (self.stations[0] <= x[0] <= self.stations[-1] and np.isfinite(y[0])):
                continue
            # Clipping removes the outer half of a neighbouring vehicle.
            # Its visible centre can project inside the divider. Only accept
            # the current pavement-checked corner with uninterrupted paint.
            if noisy_fit or abs(y[0]+lane.center(x[0])) < 2.:
                if (id(ob) not in self.separated or ob.track_id is None
                        or ob.detection_source != "detector" or ob.observation_age_s != 0.
                        or ob.wiper_overlap or ob.wiper_contact_occluded):
                    continue
                side = (1 if a > self.camera.cx and b >= self.camera.width-3 else
                        -1 if b < self.camera.cx and a <= 3 else 0)
                if not side or side*(-y[0]-lane.center(x[0])) <= .5*self.width:
                    continue
                # A short opposite dash can bias the fit even when the
                # separating stripe is solid. Require a strong current box
                # beyond that stripe and follow it from the foot of the box
                # to the first unobstructed station. Never use depth alone.
                if noisy_fit and (lane.reason != "tracking" or ob.classification_source != "detector"
                                  or not ob.score >= .60 or min(lane.left_rows, lane.right_rows) < 8
                                  or side*(-y[0]-lane.center(x[0])) < 2.
                                  or (lane.right_continuous_m if side > 0 else lane.left_continuous_m) < 5.):
                    continue
                if samples is None:
                    samples = self.detector.candidates(image)
                if self._continuous_divider(lane, samples, side, a if side > 0 else b, x[0]):
                    outside.add(id(ob))
                continue
            if samples is None:
                samples = self.detector.candidates(image)
            if self._outside_stripe(ob, lane, samples, image, road):
                outside.add(id(ob))
        return outside

    def _continuous_divider(self, lane, samples, side, inner, near):
        """Require observed paint from below the contact until it clears the box."""
        rows, offsets, strength = samples
        stations = self.detector.forward
        depth = stations[rows]
        normal = np.hypot(1., lane.slope + 2.*lane.quadratic*depth)
        radius = side*(offsets-lane.center(depth))/normal
        hits = np.unique(rows[(np.abs(radius-1.75) < .13) & (strength >= 20.)])
        start = np.searchsorted(stations, near, side="right") - 1
        hits = hits[(hits >= start) & (stations[hits] <= lane.extent_m)]
        if len(hits) < 5 or hits[0] != start:
            return False
        # A gap at any intermediate station can be a tyre crossing the line.
        x = stations[hits]
        boundary = lane.center(x) + side*1.75*np.hypot(1., lane.slope + 2.*lane.quadratic*x)
        u, _ = self.camera.ground_to_image(x, -boundary)
        clear = np.flatnonzero((x >= near+1.) & (side*(inner-u) >= 3.))
        return bool(len(clear) and hits[clear[0]]-start == clear[0])

    def contact_span(self, ob, image, road):
        """Trim only a verified empty corner before testing the motion polygon."""
        a, top, b, bottom = ob.box
        if (self.crossing or id(ob) not in self.separated or road is None or ob.cls != "car"
                or ob.detection_source != "detector" or ob.observation_age_s != 0.
                or not self.lane.valid or self.lane.residual_m > .095
                or bottom-top < 60 or b-a < 100):
            return a, b
        if id(ob) in self.near_contacts:
            return self.near_contacts[id(ob)]
        h, w = image.shape[:2]
        side = 1 if a > self.camera.cx and b >= w-3 else -1 if b < self.camera.cx and a <= 3 else 0
        if not side or not self._clear_flank(image, self.lane, side):
            return a, b
        return self._empty_contact(ob, image, road)

    def _empty_contact(self, ob, image, road, *, divider=None, required_cut=None, first_row=None):
        a, top, b, bottom = ob.box
        h, w = image.shape[:2]
        side = 1 if a > self.camera.cx else -1
        # Low-confidence ground contact on a clipped flank: compare a
        # rectangular patch of the bottom edge with the adjacent pavement.
        # Limit the correction and keep the whole box for display/ranging.
        cut = round(min(.32*(b-a), .13*w)) if required_cut is None else required_cut
        edge = round(a if side > 0 else b)
        start = round(bottom)-max(14, cut//3)
        rows = (np.arange(start, round(bottom)+1) if first_row is None
                else np.arange(min(start, first_row), math.ceil(bottom)+1))
        cols = edge + side*np.arange(-14, cut+1)
        if (rows.min() < 0 or rows.max() >= h or cols.min() < 0 or cols.max() >= w
                or not np.all(road[np.ix_(rows*road.shape[0]//h, cols*road.shape[1]//w)] >= .5)):
            return a, b
        patch = image[np.ix_(rows, cols)].astype(np.float32)
        ref = np.median(patch[:, :14], axis=1)
        diff = np.max(np.abs(patch-ref[:, None]), axis=2)
        if ref.min() < 72 or np.ptp(ref, axis=1).max() > 28:
            return a, b
        if cv2.boxFilter((diff > 42).astype(np.uint8), -1, (5,5), normalize=False,
                         borderType=cv2.BORDER_CONSTANT).max() > 7:
            if divider is None:
                return a, b
            # A fixed patch can touch the white line on its far row.
            # Accept only bright, neutral pixels on the observed stripe.
            # Stop trimming BEFORE the first such pixel on any row.
            r, c = np.nonzero(diff > 42)
            paint = patch[r, c]
            x, y = self.camera.image_to_ground(cols[c], rows[r])
            radius = side*(-y-divider.center(x))/np.hypot(1., divider.slope+2.*divider.quadratic*x)
            if (not np.all((x >= self.stations[0]) & (x <= self.stations[-1]))
                    or not np.all(np.abs(radius-1.75) < .13)
                    or np.ptp(paint, axis=1).max() > 28 or (paint-ref[r]).min() < 28):
                return a, b
            cut = int(c.min())-14-1
            if cut <= 0:
                return a, b
        return (a+cut, b) if side > 0 else (a, b-cut)

    def _resolved_dash(self, image, lane, stations):
        """Measure a narrow white stripe on independent sensor rows between grid samples."""
        if (lane.left_continuous_m < 7. or self.crosswalk or self.boundary_hold
                or not self.detector.accepts(image)):
            return False
        cam = self.camera
        extent = stations + np.array([-.25, .25])
        u, v = cam.ground_to_image(extent, -lane.center(extent)-1.75)
        if (not np.isfinite([u, v]).all() or not 0 < v[1] < v[0] < cam.height-1
                or v[0]-v[1] < 3.):
            return False
        rows = np.arange(math.ceil(v[1]), math.floor(v[0])+1)
        x, _ = cam.image_to_ground(np.interp(rows, v[::-1], u[::-1]), rows)
        # Project both flanks. Count each source pixel once, including on
        # cameras where multiple nearby ground cells map to the same column.
        offsets = np.array([-.30, 0., .30])
        cols, _ = cam.ground_to_image(np.repeat(x, 3), (-lane.center(x)[:, None]-1.75-offsets).ravel())
        if (not np.isfinite(cols).all() or cols.min() < 1 or cols.max() >= cam.width-1
                or not np.all(np.diff(x) < 0.)):
            return False
        edges = np.rint(cols.reshape(-1, 3)).astype(int)
        if np.diff(edges).min() < 5:
            return False
        left, centre, right = edges.T
        delta = np.arange(-np.max(centre-left), np.max(right-centre)+1)
        sample = centre[:, None]+delta
        if sample.min() < 0 or sample.max() >= cam.width:
            return False
        pixels = image[rows[:, None], sample].astype(np.int16)
        brightness = pixels.min(axis=2)
        flank = np.maximum(image[rows, left].min(axis=1), image[rows, right].min(axis=1))
        paint = ((brightness >= np.maximum(125, flank.astype(int)+20)[:, None])
                 & (np.ptp(pixels, axis=2) <= 25))
        count = paint.sum(axis=1)
        span = np.ptp(edges, axis=1)
        lo = paint.argmax(axis=1)
        hi = len(delta)-1-paint[:, ::-1].argmax(axis=1)
        good = ((count >= 2) & (count == hi-lo+1) & (count <= .4*span)
                & (np.abs(delta[lo]+delta[hi]) <= .3*span))
        starts, ends = np.flatnonzero(np.diff(good, prepend=False, append=False)).reshape(-1, 2).T
        return bool(np.any((ends-starts >= 4) & (x[starts]-x[ends-1] >= .40)
                           & (x[starts] >= stations[1]) & (x[ends-1] <= stations[0])))

    def _split_dash(self, image, lane, *, samples=None):
        # The near fit ends at 10 m. On a straight the next white dash
        # can fall just beyond it. Require a second, independently visible
        # pair of rows on the same line without extending the steering fit.
        prev = self.previous
        if (lane.reason != "one_side" or lane.right_rows != 2 or lane.left_rows < 28
                or lane.residual_m > .025 or lane.extent_m < 9.5 or not self.locked
                or prev is None or prev.reason != "tracking" or not prev.valid
                or not self.straight_entry or self.crossing
                or abs(lane.quadratic) > .002 or abs(lane.slope) > .035
                or max(abs(lane.center(x)-prev.center(x)) for x in (3., 5., 7.)) > .08):
            return False
        rows, lateral, strength = self.detector.candidates(image) if samples is None else samples
        x = self.detector.forward[rows]
        matches = (np.abs(lateral-lane.center(x)-1.75) <= .12) & (strength >= 20.)
        close = np.unique(rows[matches & (x >= 5.) & (x <= 10.)])
        far = np.unique(rows[matches & (x > 10.)])
        if len(close) != 2 or close[1]-close[0] != 1:
            return False
        if len(far) >= 2 and np.any(np.diff(far) == 1):
            return True
        return self._resolved_dash(image, lane, self.detector.forward[close])

    def _faint_stripes(self, image, lane, *, samples=None):
        # A lightly shaded divider can fall below the strong-contrast
        # threshold even while both boundaries fit on the current image.
        # Require continuity with the last confirmed lane AND current paint.
        if (lane.reason != "weak_anchor" or not self.locked or self.previous is None
                or self.previous.reason != "tracking" or lane.extent_m < 7.
                or min(lane.left_rows, lane.right_rows) < 7 or lane.residual_m > .10
                or max(abs(lane.center(x)-self.previous.center(x)) for x in (3., 5., 7.)) > .12):
            return False
        idx, offsets, _ = self.detector.candidates(image) if samples is None else samples
        x = self.detector.forward[idx]
        gap = np.abs(offsets-lane.center(x)) / np.hypot(1., lane.slope+2.*lane.quadratic*x)
        rows = np.unique(idx[(x <= 5.) & (np.abs(gap-1.75) <= .20)])
        return len(rows) >= 8 and rows[0] <= 1 and np.max(np.diff(rows)) <= 3

    @staticmethod
    def _near_zebra(image):
        # Simulator camera only. A transverse zebra pattern is periodic
        # over several metres. Half a period flips paint to road, a full
        # period matches again. Check several depths near the bonnet.
        if image.shape[:2] != (480, 640):
            return False
        matches = 0
        for y in (345, 365, 385, 405):
            strip = image[y-3:y+4, 40:600, 1]
            line = cv2.resize(strip, (round(560*130/(y-240)), 1),
                              interpolation=cv2.INTER_AREA)[0].astype(np.float32)
            half = np.abs(line[48:]-line[:-48]).mean()
            period = np.abs(line[96:]-line[:-96]).mean()
            matches += int(half > 32 and half > 2*period)
        return matches >= 2

    def _upper_heads(self, signal, color):
        heads = sorted((.5*(l.box[0]+l.box[2]), l.box[3], l.box[3]-l.box[1])
                       for l in signal.lamps if l.relevant and l.color == color
                       and l.box[3] <= .40*self.camera.height
                       and l.box[3]-l.box[1] >= .035*self.camera.height)
        if (len(heads) == 2 and heads[0][0] < self.camera.cx < heads[1][0]
                and abs(heads[0][1]-heads[1][1]) <= .02*self.camera.height
                and heads[1][0]-heads[0][0] >= .09*self.camera.width):
            return heads
        return None

    def _departing_on_yellow(self, signal, t):
        if not self.crossing or self.zebra_at is None or not 0 <= t-self.zebra_at <= 7.:
            return False
        if signal.state not in ("green", "yellow", "none") or signal.raw_state not in ("yellow", "none"):
            return False
        heads = self._upper_heads(signal, "yellow")
        if self.yellow_at is not None:
            # Keep the established departure over a dropped box as the
            # lamps leave the field of view. Never renew from a single head.
            low = any(l.relevant and l.color == "yellow" and l.box[3] > .40*self.camera.height
                      for l in signal.lamps)
            return 0 <= t-self.yellow_at <= 4. and (bool(heads) or not low)
        if (not heads or signal.raw_state != "yellow" or signal.state != "green"
                or self.green_pair is None or not 0 <= t-self.green_pair[0] <= .5):
            return False
        # Both amber heads must match the green pair actually approached.
        for (u, v, h), (prev_u, prev_v, prev_h) in zip(heads, self.green_pair[1]):
            if abs(u-prev_u) > .65*prev_h or not -.85*prev_h <= v-prev_v <= 4 or h < .75*prev_h:
                return False
        self.yellow_at = t
        return True

    def _entry_markings(self, image, t):
        # The speed cap survives a brief loss of stripes. Evidence for
        # entering a crossing must come from the current exposure instead.
        if not (self.straight_entry and self.zebra.seen == t and self.zebra.previous
                and self.zebra.previous[1] is not None):
            return False
        bar = transverse_bar(image, self.camera, self.offset_m)
        return (bar is not None and not bar.reached
                and 1.45 <= self.zebra.previous[1] - (bar.distance_m + self.offset_m) <= 3.5)

    def _through_lane(self, lane, signal, t):
        if signal is None or signal.turning:
            return False
        # An entry signal turning amber AFTER traversing the near zebra
        # on green is not a stop point in the middle of the intersection.
        if self._departing_on_yellow(signal, t):
            return True
        if self.crossing and self.overhead_at is not None:
            # The entry signal passed overhead after entering on green.
            # Clear only the current intersection on fresh, unobstructed
            # pavement. Never extend this interval or use it to start.
            if not 0. <= t-self.overhead_at <= 14.:
                return False
            if signal.state not in ("none", "green"):
                return False
            isolated_amber = (signal.raw_state == "unknown" and
                              [l.color for l in signal.lamps if l.relevant and l.color != "off"] == ["yellow"])
            # In the middle of a crossing, a single remote poster/edge
            # can flicker red or amber for one exposure. Hold the current
            # course only with recent continuous observations. Repeated
            # raw warnings and any confirmed warning stop the manoeuvre.
            if isolated_amber or signal.raw_state in ("yellow", "red"):
                previous, self.unconfirmed_at = self.unconfirmed_at, t
                return (self.previous is not None and bool(self.times)
                        and not interrupted(t, self.times, self.gap)
                        and (previous is None or t-previous > .5))
            return signal.raw_state in ("none", "green")

        # Only start at an aligned, measured divider and two front-facing
        # green heads. A timed-out red or an isolated sign never grants entry.
        if (not self.straight_entry or signal.state != "green" or signal.raw_state in ("yellow", "red")
                or not 0. <= signal.observation_age_s <= .45):
            return False
        if self.crossing:
            return signal.raw_state == "green" or (self.previous is not None
                                                    and signal.raw_state == "none")
        return (aligned_entry_edge(lane)
                and signal.raw_state == "green"
                and sum(l.relevant and l.color == "green" and
                        abs(.5*(l.box[0]+l.box[2])-self.camera.cx) < .12*self.camera.width
                        for l in signal.lamps) >= 2)

    def update(self, image, pavement, t, speed, wiper, *, road_pixels=None, obstacles=(),
               crossing_signal=None):
        """None keeps the ordinary unmarked-road pipeline. Never reuse old geometry."""
        self.lane = self.band = self.center_px = None
        self.unmarked_fork = False
        self.separated = set()
        self.separated_band = None
        self.near_contacts = {}
        if self.detector is None:
            return None
        self.crosswalk = self.zebra.update(image, t)
        self.approach.current = None
        # A known standstill is still a valid camera observation.  Keeping the
        # lane detector alive at 0 km/h lets the emergency fallback distinguish
        # a confirmed flank from a real lead vehicle while the ego car waits.
        # Unknown or negative speed remains an interrupted observation.
        if (wiper or not math.isfinite(t) or not math.isfinite(speed) or speed < 0.
                or (self.times and t <= self.times[-1])):
            return self._clear("车道观测中断，等待新画面")
        if self.times and interrupted(t, self.times, self.gap):
            self._clear("")
        # A capture backend can overwrite the same array for the next exposure.
        # Keep paint local to this call, including retries and pavement checks.
        samples = self.detector.candidates(image) if self.detector.accepts(image) else None
        previous = self.previous if self.locked else None
        lane = self.lane = self.detector.estimate(image, previous=previous, samples=samples)
        if (lane.reason == "weak_anchor" and not lane.extent_m and self.locked
                and self.previous is not None and self.previous.reason in ("tracking", "paired_retry", "short_bend")):
            # A dashed bend can fail the wide search by a few centimetres.
            # Refit to the current measurements, never copy the prior curve.
            prev = self.previous
            idx, offsets, strengths = samples
            retry = self.detector._fit(idx, self.detector.forward[idx], offsets, strengths,
                                       (prev.offset_m, prev.slope, prev.quadratic, 1.75), False)
            strong_pair = (retry.residual_m < .025 and retry.extent_m >= 8.
                           and min(retry.left_rows, retry.right_rows) >= 8
                           and max(retry.left_rows, retry.right_rows) >= 18)
            if (retry.valid and retry.residual_m <= .10 and min(retry.left_rows, retry.right_rows) >= 7
                    and (max(retry.left_rows, retry.right_rows) >= 25 or strong_pair)
                    and max(abs(retry.center(x)-prev.center(x)) for x in (3., 5., 7.)) < .14):
                lane = self.lane = replace(retry, reason="paired_retry")
        # A bend can take the divider outside the search grid just
        # short of seven metres. Shorten the target to the last measured
        # station, only while following an already confirmed low-speed bend.
        if (lane.reason == "short_support" and 6.5 <= lane.extent_m < 7.
                and self.locked and not self.crossing and self.previous is not None
                and self.previous.reason in ("tracking", "paired_retry", "short_bend")
                and speed <= 3. and lane.residual_m < .05
                and min(lane.left_rows, lane.right_rows) >= 7
                and max(lane.left_rows, lane.right_rows) >= 18
                and abs(lane.center(6.5)) > .75 and abs(lane.slope) <= .36 and abs(lane.quadratic) < .03
                and max(abs(lane.center(x)-self.previous.center(x)) for x in (3.,5.,6.5)) < .15):
            lane = self.lane = replace(lane, valid=True, reason="short_bend")
        if self._split_dash(image, lane, samples=samples):
            lane = self.lane = replace(lane, valid=True, reason="split_dash")
        if self._faint_stripes(image, lane, samples=samples):
            lane = self.lane = replace(lane, valid=True, reason="faint_stripes")
        # A measured departure from an established lane must veto motion
        # extrapolation, even if the paint subsequently leaves the image.
        bilateral = (lane.valid and min(lane.left_rows, lane.right_rows) >= 7
                     and lane.residual_m <= .10 and lane.extent_m >= 6.5)
        near = lane.center(self.stations[0])
        if (self.locked and not self.crossing and bilateral
                and abs(lane.center(3.)) > .9 and near * lane.center(3.) > 0.):
            self.boundary_hold = True
        # Count only fresh, aligned, bilateral, pavement-checked observations
        # toward release. Neither a signal nor a synthetic crossing is a lane.
        if self.boundary_hold and (not bilateral or abs(near) > .75 or abs(lane.center(3.)) > .9):
            return self._clear("接近车道边界，等待重新确认本车道")
        phase = self.approach.update(image, self.camera, lane, crossing_signal, t, speed,
                                     self.locked and self.straight_entry, self.crossing)
        if phase == "bar":
            # Only the previously aligned straight lane may reach this point.
            # The complete projected band must still pass the pavement test.
            lane = self.lane = LaneEstimate(True, "stop_approach", extent_m=self.stations[-1])
        # Zebra stripes briefly look like a curve across the intersection.
        # Reacquire only an extended, bilateral lane beyond the crossing.
        recovered = (lane.valid and lane.extent_m >= 8. and lane.residual_m < .055
                     and min(lane.left_rows, lane.right_rows) >= 8
                     and max(lane.left_rows, lane.right_rows) >= 24)
        if self.crossing and not recovered:
            if not self._through_lane(lane, crossing_signal, t):
                return self._clear("路口直行信号待确认")
            through = True
        else:
            through = phase == "release" or (not lane.valid and self._through_lane(lane, crossing_signal, t))
        if through:
            # A clipped box can also pass through the frame on exit. This
            # checks only its footprint after _through_lane allowed travel.
            lane = LaneEstimate(True, "green_crossing", extent_m=self.stations[-1])
            paired = (crossing_signal.state == crossing_signal.raw_state == "green"
                      and 0 <= crossing_signal.observation_age_s <= .35
                      and sum(l.relevant and l.color == "green" for l in crossing_signal.lamps) == 2)
            leaving = (self.overhead_at is not None and self.yellow_at is None
                       and self.green_pair is not None and self.overhead_at <= self.green_pair[0]
                       and 0. <= t-self.green_pair[0] <= 3.
                       and all(v < .30*self.camera.height and h > .06*self.camera.height
                               for _, v, h in self.green_pair[1])
                       and crossing_signal.state == crossing_signal.raw_state == "none"
                       and not any(l.relevant and l.color != "off" for l in crossing_signal.lamps))
            if not (self.crossing and self.previous is not None and self.previous.reason == "green_crossing"
                    and (paired or leaving)):
                road_pixels = None
        if self.boundary_hold and (through or phase == "bar"):
            return self._clear("接近车道边界，等待重新确认本车道")
        if not lane.valid or abs(lane.center(3.)) > .9 or abs(lane.center(7.)) > 2.05:
            # A prior lock still requires the normal three-frame paint refit.
            self.unmarked_fork = lane.reason == "no_markings" and self._clear_of_crossings(image)
            return self._clear("本车道标线不足，等待重新确认")
        if self.previous is not None and any(abs(lane.center(x)-self.previous.center(x)) > .65
                                             for x in (3., 7.)):
            self._clear("")
        x = self.stations[self.stations <= lane.extent_m] if lane.reason == "short_bend" else self.stations
        if self._bend_preview(image, lane, speed, crossing_signal):
            # The normal full-band pavement and obstruction checks below
            # include every extra station. Never extrapolate beyond paint.
            x = np.arange(self.stations[0], 10.01, .25)
        self.previous = lane
        y = -lane.center(x)
        half = self.width * .5 * np.hypot(1., lane.slope + 2.*lane.quadratic*x)
        band = np.column_stack((np.r_[x, x[::-1]], np.r_[y+half, (y-half)[::-1]]))
        cam = self.camera
        px = np.column_stack(cam.ground_to_image(*band.T))
        h, w = pavement.shape
        points = np.rint(px * [w/cam.width, h/cam.height])
        if not (np.isfinite(points).all() and (points >= 0).all() and (points < [w, h]).all()):
            return self._clear("本车道可见范围不足")
        self.band = px
        mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [points.astype(np.int32)], 1)
        if not self._visible_pavement(image, mask, pavement, road_pixels, obstacles,
                                      crossing=through or phase == "bar", samples=samples):
            self._clear("")
            return self._wait("本车道路面被遮挡或未确认")
        self.times = [stamp for stamp in self.times if t-stamp <= self.window+1e-9]
        self.times.append(t)
        if len(self.times) < 3 or t-self.times[0]+1e-9 < self.confirm:
            return self._wait("等待三帧连续本车道观测")
        paired_dashes = not obstacles and speed <= 3. and self._paired_dashes(image, lane, samples=samples)
        clear_solid_bend = (not obstacles and speed <= 3. and lane.reason == 'tracking'
                            and .006 < abs(lane.quadratic) <= .02 and lane.extent_m >= 10.
                            and min(lane.left_continuous_m, lane.right_continuous_m) >= 7.
                            and self._clear_of_crossings(image))
        self.locked = True
        self.boundary_hold = False
        green = through and crossing_signal.state == crossing_signal.raw_state == "green"
        if through:
            if green and self.zebra_at is None and self._near_zebra(image):
                self.zebra_at = t
            if green or (self.yellow_at is not None and crossing_signal.raw_state == "yellow"):
                pair = self._upper_heads(crossing_signal, crossing_signal.raw_state)
                if pair:
                    if self.crossing and self.overhead_at is None:
                        # After the near zebra, the same far-side pair rises
                        # and spreads even if it changes colour on the way.
                        span = pair[1][0]-pair[0][0]
                        high = (span > .14*cam.width and all(
                            v <= .32*cam.height and h >= .060*cam.height for _,v,h in pair))
                        moving_up = False
                        if (self.zebra_at is not None and 0. < t-self.zebra_at < 5.
                                and self.green_pair and 0. < t-self.green_pair[0] <= 1.2):
                            before = self.green_pair[1]
                            moving_up = (span >= .13*cam.width and span > before[1][0]-before[0][0]
                                         and all(v < old[1] and v < .36*cam.height and h >= .05*cam.height
                                                 for (_,v,h), old in zip(pair, before)))
                        if high or moving_up:
                            self.overhead_at = t
                    if green:
                        self.green_pair = (t, pair)
        self.crossing = through
        if not through:
            self.overhead_at = self.zebra_at = self.yellow_at = None
            self.unconfirmed_at = self.green_pair = None
            self.straight_entry = (abs(lane.center(3.)) < .35 and abs(lane.center(7.)) < .35
                                   and abs(lane.center(7.)-lane.center(3.)) < .18)
        self.center_px = np.column_stack(cam.ground_to_image(x, y))
        description = ("路口直行路面连续" if through else
                       "停止线前直行路面连续" if phase == "bar" else "本帧双侧标线与路面一致")
        return PaintedLaneGuidance(valid=True, source="painted_lane", reason=description,
                                  paired_dashes=paired_dashes, clear_solid_bend=clear_solid_bend,
                                  green_crossing=green,
                                  entry_markings=green and self._entry_markings(image, t),
                                  speed_mps=speed, confidence=1.-lane.residual_m/.28,
                                  center_ground=np.column_stack((x, y)), polygon_ground=band, polygon_px=px,
                                  target_x_m=x[-1], target_y_m=y[-1], lookahead_m=x[-1],
                                  distance_m=x[-1], width_m=self.width)
