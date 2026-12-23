"""Low-mounted camera: distinguish a transverse pavement edge from a straight road."""
import math

import cv2
import numpy as np


def opening_side(mask, horizon):
    """Return a possible opening, never a steering angle or a clearance estimate."""
    if mask is None or not math.isfinite(horizon):
        return ""
    height, width = mask.shape
    if width < 120 or height < 90:
        return ""
    # First pavement row per column. Require a broad connected surface below
    # the horizon, so a gap or a clipped object is not counted as open road.
    # A few disconnected pixels above a sloped kerb must not flatten a
    # whole strip. Use a vertical opening, preserving the measured top
    # of each run rather than shifting it toward the vehicle.
    kernel = np.ones((max(3, int(.01*height) | 1), 1), np.uint8)
    surface = cv2.morphologyEx((mask > 0).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    top = np.argmax(surface, axis=0)
    bins = np.median(top[:width // 12 * 12].reshape(12, -1), axis=1) / height
    if not np.all((bins > horizon - .04) & (bins < horizon + .25)):
        return ""
    for side, edge in (("左", bins), ("右", bins[::-1])):
        # On an ordinary straight both verges slope toward the vanishing point.
        # At a side opening one becomes nearly horizontal up to the image edge.
        flat = np.ptp(edge[1:5]) <= .025 and abs(edge[0] - edge[4]) <= .037
        opposite = edge[-1] - edge[-5] >= .065 and edge[-2] - edge[-5] >= .035
        if flat and opposite and horizon + .012 < np.median(edge[1:5]) < horizon + .09:
            return side
    return ""


def _parallel_divider(image, camera, lane, side, mask, *, adjacent=False):
    """Verify a double yellow divider at the lane edge or beyond the near dash.

    The lane fit uses 3.5 m lanes. Sample the adjacent divider on *this*
    calibrated image, from the near visible part to beyond the 7 m target.
    Do not extend the fitted path or fill a missing section of road.
    """
    if (camera is None or not camera.calibrated or image is None
            or image.shape != (camera.height, camera.width, 3)):
        return False
    sign = -1. if side == "左" else 1.
    depth = np.arange(5.25, 10.01, .25)[:, None]
    radius = np.linspace(4.75, 5.75, 41)[None, :]
    if adjacent:
        radius = radius - 3.5
    lateral = lane.center(depth) + sign*radius*np.hypot(1., lane.slope+2.*lane.quadratic*depth)
    u, v = camera.ground_to_image(np.broadcast_to(depth, lateral.shape), -lateral)
    if not (np.isfinite(u).all() and np.isfinite(v).all()
            and u.min() >= 1 and u.max() < camera.width-1
            and v.min() >= 1 and v.max() < camera.height-1):
        return False
    rows = np.rint(v.reshape(lateral.shape)[:, 20])
    if not np.all(np.diff(rows) < 0):
        return False
    h, w = mask.shape
    if not np.all(mask[(v*h/camera.height).astype(int), (u*w/camera.width).astype(int)] > 0):
        return False
    strip = cv2.remap(image, u.reshape(lateral.shape).astype(np.float32),
                      v.reshape(lateral.shape).astype(np.float32), cv2.INTER_LINEAR)
    blue, green, red = cv2.split(strip.astype(np.int16))
    bright = np.minimum(red, green)
    yellow = np.where(bright >= 95, bright-blue, 0)
    # Both stripes at every station. Allow a 10 cm lateral fit error,
    # but use a single offset along the entire measured divider. At the
    # far end image sampling can merge the stripes, never the flanks.
    for mid in range(16, 25):
        low = yellow[:, mid-9:mid-2].max(axis=1)
        high = yellow[:, mid+3:mid+10].max(axis=1)
        gap = yellow[:, mid-2:mid+3].min(axis=1)
        flank = np.maximum(yellow[:, :5].mean(axis=1), yellow[:, -5:].mean(axis=1))
        peak = np.minimum(low, high)
        if (np.all(peak >= 22) and np.all(peak-flank >= 12)
                and np.count_nonzero(peak-gap >= 14) >= 12):
            return True
    return False


def _distant_opening(image, camera, lane, side, mask, signal, speed):
    """Extra current evidence for a slow straight approach, never a release."""
    if (signal is None or not signal.enabled or signal.turning
            or signal.state != "green" or signal.raw_state != "green" or not 0. <= speed <= 2.5
            or camera is None or image is None):
        return False
    # The age is measured from the last full colour confirmation. While
    # rolling, two consecutive matching pairs can support the geometry
    # check below. They never confirm a green, start a car or clear a stop.
    if signal.observation_age_s != 0. and not (
            .8 < speed <= 2.5 and 0. < signal.observation_age_s <= .75
            and getattr(signal, "green_pair_frames", 0) >= 2):
        return False
    dash, solid = ((lane.left_continuous_m, lane.right_continuous_m) if side == "左"
                   else (lane.right_continuous_m, lane.left_continuous_m))
    if not (1.5 <= dash <= 3.5 and solid >= 7. and min(lane.left_rows, lane.right_rows) >= 7
            and lane.extent_m >= 10. and lane.residual_m <= .03
            and abs(lane.slope) <= .035 and abs(lane.quadratic) <= .002
            and max(abs(lane.center(x)) for x in (3., 7., 10.)) <= .24):
        return False
    lit = [lamp for lamp in signal.lamps if lamp.relevant and lamp.color != "off"]
    green_heads = [lamp for lamp in lit if lamp.color == "green" and lamp.shape == "round"]

    def nearby_amber_duplicate(lamp):
        if (lamp.color != "yellow" or lamp.shape != "unknown" or lamp.score >= .4
                or not 2. <= lamp.box[2]-lamp.box[0] <= 8.
                or not 6. <= lamp.box[3]-lamp.box[1] <= 14.):
            return False
        x1, y1, x2, y2 = lamp.box
        for head in green_heads:
            a, b, c, d = head.box
            horizontal_gap = max(a-x2, x1-c, 0.)
            height = max(y2-y1, d-b)
            if (horizontal_gap <= 8.
                    and abs((y1+y2-b-d)*.5) <= max(4., .6*height)):
                return True
        return False

    # A weak adjacent box can be detector jitter around one green aperture.
    # It cannot alter the signal state and must not erase the separate
    # double-divider evidence used only to interrupt a new opening vote.
    lit = [lamp for lamp in lit if not nearby_amber_duplicate(lamp)]
    if len(lit) != 2 or any(l.color != "green" or l.shape != "round" for l in lit):
        return False
    (x, y), (other_x, other_y) = sorted(((a+c)/2, (b+d)/2) for a,b,c,d in (l.box for l in lit))
    if not (abs((x+other_x)/2 - camera.cx) <= .07*camera.width
            and .03*camera.width <= other_x-x <= .14*camera.width
            and abs(y-other_y) <= .015*camera.height and 0 < min(y, other_y)
            and max(y, other_y) < .50*camera.height):
        return False
    return _parallel_divider(image, camera, lane, side, mask)


class SideOpening:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_t = -math.inf
        self.side = ""
        self.count = 0
        self.confirmed = ""
        self.verified_frames = 0

    @staticmethod
    def _vehicle_obscures_side(obstacles, side, width, horizon):
        """A passing vehicle must not accumulate a side-opening vote.

        The detector only needs a coarse image-space gate here. The road
        support classifier performs the metric lane test separately. A box
        touching the middle of the image remains eligible to block the path.
        """
        if not obstacles or not math.isfinite(width) or width <= 0.:
            return False
        for obstacle in obstacles:
            if getattr(obstacle, "cls", "") not in ("car", "truck", "bus", "motorcycle", "bicycle"):
                continue
            if (getattr(obstacle, "detection_source", "detector") != "detector"
                    or float(getattr(obstacle, "observation_age_s", 0.)) != 0.):
                continue
            try:
                x1, y1, x2, y2 = (float(value) for value in obstacle.box)
            except (TypeError, ValueError):
                continue
            if y2 <= horizon or x2 <= x1:
                continue
            if side == "左" and x1 < .48*width and x2 < .62*width:
                return True
            if side == "右" and x2 > .52*width and x1 > .38*width:
                return True
        return False

    def update(self, mask, horizon, t, guidance, obstacles=None, width=None, height=None, *, lane=None,
               visible=None, image=None, camera=None, signal=None, reacquiring=None):
        # Neither a replayed image nor a missing surface can clear a latched
        # junction. A real source change resets this detector via Pipeline.reset.
        if not math.isfinite(t) or t <= self.last_t:
            if t != self.last_t:
                self.count = self.verified_frames = 0
            return self.confirmed
        if t - self.last_t > .5:
            self.count = self.verified_frames = 0
        self.last_t = t
        if (mask is None or mask.ndim != 2 or mask.shape[0] < 90 or mask.shape[1] < 120
                or not math.isfinite(horizon) or not 0. < horizon < 1.
                or not np.any(mask) or np.all(mask)):
            self.count = self.verified_frames = 0
            self.side = ""
            return self.confirmed
        side = opening_side(mask, horizon)
        if any(self._vehicle_obscures_side(obstacles, edge, float(width or mask.shape[1]),
                                            horizon * float(height or mask.shape[0]))
               for edge in {side, self.confirmed} if edge):
            # An occlusion supplies neither confirmation nor clearance evidence.
            self.count = self.verified_frames = 0
            self.side = ""
            return self.confirmed
        # While stopped after a timing gap, steering still needs three
        # fresh observations. A separately verified divider can interrupt
        # a new vote only. Never count these frames as a stop clearance.
        if (side and not self.confirmed and not guidance.valid and not obstacles
                and reacquiring is not None):
            measured, speed = reacquiring
            if (0. <= speed < .1 and measured is not None and measured.valid
                    and measured.reason == "tracking"
                    and _distant_opening(image, camera, measured, side, mask, signal, speed)):
                self.count = self.verified_frames = 0
                self.side = ""
                return ""
        # A sustained bend flattens the inside verge. The far half of the
        # current lane can already curve while the near half is straight.
        marked = guidance.valid and guidance.source == "painted_lane"
        if marked and side:
            line = guidance.center_ground
            sign = 1. if side == "左" else -1.
            marked = False
            if line is not None and len(line) >= 5:
                lateral = sign*line[:, 1]
                middle = len(line)//2
                marked = (lateral[-1] > .1 and lateral[-1]-lateral[middle] > .08
                          and np.min(lateral[:middle])-lateral[0] >= -.05
                          and np.all(np.diff(lateral[middle:]) > 0.))
            # A distant transverse verge can look flat before the vehicle
            # reaches a junction. Require two substantial measured boundaries
            # and an uninterrupted stripe on the opening side well beyond the
            # target. Sparse opposite-edge samples cannot clear the opening.
            # A short fit, an inferred extension or a confirmed stop cannot
            # use this evidence to enter an intersection.
            if lane is not None and lane.valid and lane.reason == "tracking":
                edge = lane.left_continuous_m if side == "左" else lane.right_continuous_m
                if (min(lane.left_rows, lane.right_rows) >= 10 and lane.residual_m <= .05
                        and lane.extent_m >= 9.5 and edge >= 7. and not guidance.partially_visible):
                    marked = True
                elif (not marked and not self.confirmed and not obstacles
                      and not guidance.partially_visible and not guidance.pavement_unverified
                      and guidance.observation_age_s == 0. and 0. <= guidance.speed_mps <= 3.
                      and signal is not None and signal.enabled and not signal.turning
                      and signal.state == signal.raw_state == "none"
                      and not any(l.relevant and l.color != "off" for l in signal.lamps)
                      and edge >= 7. and min(lane.left_rows, lane.right_rows) >= 7
                      and min(lane.left_continuous_m, lane.right_continuous_m) >= 1.5
                      and lane.extent_m >= 10. and lane.residual_m <= .03
                      and max(abs(lane.center(x)) for x in (3., 7., 10.)) <= .65
                      and _parallel_divider(image, camera, lane, side, mask, adjacent=True)):
                    # A sparse opposite dash is sufficient only if the side
                    # opening is separated by two actual stripes past the target.
                    marked = True
                elif (not marked and not self.confirmed and not obstacles
                      and not guidance.partially_visible and not guidance.pavement_unverified
                      and guidance.observation_age_s == 0. and
                      _distant_opening(image, camera, lane, side, mask, signal, guidance.speed_mps)):
                    if signal.observation_age_s != 0.:
                        self.count = self.verified_frames = 0
                        self.side = ""
                        return ""
                    marked = True
        # Painted-lane guidance is allowed to help confirm a new opening, but
        # it is derived from the same markings that can remain visible across
        # a junction. Once an opening is latched, only an independent visible
        # road observation may clear it. This keeps camera-only and CARLA
        # camera modes on the same conservative junction boundary.
        def current(g):
            return (g is not None and g.valid and not g.pavement_unverified
                    and not g.partially_visible and g.observation_age_s == 0)

        # Paint can win the steering selection while the same frame also
        # has a separately measured road. Only use the latter to clear an
        # absent opening, never to overrule a still-visible junction.
        independent = (not side and current(visible) and visible.source == "visible_road_guidance")
        verified = current(guidance) and (guidance.source == "visible_road_guidance"
                                         or (marked and not self.confirmed) or independent)
        # A short straight fit across the same opening cannot clear a stop.
        if verified and not (self.confirmed and side):
            self.count = 0
            self.verified_frames += 1
            if self.verified_frames >= 3:
                self.confirmed = ""
            return self.confirmed
        self.verified_frames = 0
        self.count = self.count + 1 if side and side == self.side else 1
        self.side = side
        if side and self.count >= 3:
            self.confirmed = side
        return self.confirmed
