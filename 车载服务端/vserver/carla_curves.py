"""Local CARLA controller.

CARLA's local planner does not promise a fixed sampling distance.  Town10's
route currently contains roughly one metre samples, while the unit tests and
some junction joins contain shorter and repeated points.  The bend estimate
therefore uses heading change per metre instead of assuming a fixed spacing.
"""
import math
from itertools import islice


def creep_throttle(speed_kmh: float) -> float:
    """Return a small, smooth torque request for a vehicle already in a bend.

    At five kilometres per hour the planner must be coasting.  Below that
    speed, keep the existing .35 cap. Taper later to counter rolling
    resistance on long bends without a binary on/off transition.
    """
    if not math.isfinite(speed_kmh) or speed_kmh >= 5.0:
        return 0.0
    fraction = max(0., (speed_kmh - 3.) / 2.)
    return 0.35 * (1. - fraction**3)


class BendLimit:
    RESTART_LIMIT_KMH = 12.0
    ROUTE_THROTTLE_CAP = 0.43

    def __init__(self):
        self.exit_ticks = 0
        self.limit = math.inf
        self.entry_speed_cap = math.inf
        self.recovery_ticks = 0
        self.recovery_limit = math.inf
        self.approach_limit = math.inf
        self.straight_m = math.inf
        self.requested = math.inf

    @staticmethod
    def _distance(first, second):
        try:
            return float(first.transform.location.distance(second.transform.location))
        except (AttributeError, TypeError):
            try:
                a, b = first.transform.location, second.transform.location
                return math.hypot(float(b.x) - float(a.x), float(b.y) - float(a.y))
            except (AttributeError, TypeError, ValueError):
                return 1.0

    @staticmethod
    def _preview(plan, speed):
        """Collect a distance-based preview from the planner queue."""
        # Keep the full 30 km/h preview while slowing. Shortening it under
        # braking can hide the same bend and briefly restore cruise torque.
        lookahead = max(25.0, speed / 3.6 * 2.0 + 8.0)
        points = []
        distance = 0.0
        previous = None
        for item in islice(plan, 80):
            wp = item[0] if isinstance(item, (tuple, list)) else item
            if not hasattr(wp, "transform"):
                continue
            points.append(wp)
            if previous is not None:
                distance += BendLimit._distance(previous, wp)
            previous = wp
            if len(points) >= 8 and distance >= lookahead:
                break
        return points

    @classmethod
    def _profile(cls, plan, speed):
        """Return peak curvature and straight metres before the first confirmed arc."""
        points = cls._preview(plan, speed)
        travelled = 0.0
        onset = math.inf
        run = 0
        best = 0.0
        for first, second in zip(points, points[1:]):
            distance = cls._distance(first, second)
            if not math.isfinite(distance) or distance < 0.20:
                # Repeated waypoints are common at lane and section joins.
                run = 0
                continue
            if run == 0:
                run_start = travelled
            travelled += distance
            a = float(first.transform.rotation.yaw)
            b = float(second.transform.rotation.yaw)
            delta = abs((b - a + 180.0) % 360.0 - 180.0)
            curvature = math.radians(delta) / distance
            # One isolated lane-join or repeated-point heading discontinuity
            # must not trigger a full bend profile. The heading should persist
            # for at least three consecutive plan samples.
            if delta < 0.35:
                run = 0
                continue
            run += 1
            if run >= 3:
                onset = min(onset, run_start)
                best = max(best, curvature)
        return best, onset

    @classmethod
    def _curvature(cls, plan, speed):
        return cls._profile(plan, speed)[0]

    @classmethod
    def _turn_allowance(cls, speed, limit, straight_fraction=0.):
        """Only trim planner torque. Taper to zero in the final 2.5 km/h."""
        cap = cls.ROUTE_THROTTLE_CAP + (.45 - cls.ROUTE_THROTTLE_CAP) * straight_fraction
        return cap * max(0., min(1., (limit - speed) / 2.5))

    def target(self, cruise, plan, speed):
        if not math.isfinite(speed):
            self.limit, self.exit_ticks, self.recovery_ticks = 0., 1, 0
            self.entry_speed_cap = math.inf
            self.approach_limit = self.straight_m = math.inf
            return 0.
        curvature, self.straight_m = self._profile(plan, speed)
        self.approach_limit = (min(17.0, max(9.0, 3.6 * math.sqrt(1.2 / curvature)))
                               if curvature > 0.0 else math.inf)
        # CARLA removes the nearest 3+ metres before steering, so a bend at
        # the front of the queue still gives us room to coast before entry.
        if self.straight_m == 0.0:
            # Allow a bounded restart after a stop. A tighter radius still wins.
            if speed <= 1.0:
                self.entry_speed_cap = min(self.entry_speed_cap, self.RESTART_LIMIT_KMH)
            elif not math.isfinite(self.entry_speed_cap):
                self.entry_speed_cap = max(speed, self.RESTART_LIMIT_KMH)
            # A tighter radius can lower the cap later in the bend. A gentler
            # preview cannot raise it above the entry-speed ceiling.
            self.limit = (min(self.limit, self.approach_limit)
                          if self.limit > 0 else self.approach_limit)
            self.limit = min(self.limit, self.entry_speed_cap)
            self.exit_ticks = 8
            self.recovery_ticks = 0
        else:
            if self.exit_ticks:
                self.exit_ticks -= 1
            if self.exit_ticks == 0 and self.recovery_ticks == 0:
                # Keep the last target active until the approach interval has
                # elapsed. A zero target is still finite and safely recoverable.
                if math.isfinite(self.limit):
                    self.recovery_limit = self.limit if self.limit > 0. else self.RESTART_LIMIT_KMH
                    self.limit = math.inf
                    self.entry_speed_cap = math.inf
                    self.recovery_ticks = 6
        self.requested = min(cruise, self.limit, self.approach_limit)
        return self.requested

    def apply(self, control, speed):
        if not math.isfinite(speed):
            control.throttle, control.brake = 0., 1.
            return
        steering = abs(getattr(control, 'steer', 0.))
        # Steering is still nonzero after the last curved point leaves the queue.
        if steering >= .052:
            if not math.isfinite(self.entry_speed_cap):
                self.entry_speed_cap = max(speed, self.RESTART_LIMIT_KMH)
            self.exit_ticks = 8
            self.recovery_ticks = 0
            self.limit = min(self.limit, 14., self.entry_speed_cap)
        limit = min(self.limit, self.approach_limit)
        if self.recovery_ticks and steering >= .02:
            limit = min(limit, self.recovery_limit)
            self.recovery_ticks = 6
        if speed > limit:
            control.brake = max(control.brake, min(.42, .04 * (speed - limit)))
        if control.brake:
            control.throttle = 0.0
            return

        # A fixed .25 cap only sustains ~2.4 km/h on the simulated MKZ.
        # Leave the PID in charge below the envelope, including at rest.
        if math.isfinite(limit):
            straight = min(1., self.straight_m / 2.) if not self.exit_ticks and steering < .02 else 0.
            allowance = self._turn_allowance(speed, min(limit, self.requested), straight)
            control.throttle = min(control.throttle, allowance)
        if self.recovery_ticks and steering < .02:
            # Straightening must not cut the torque already allowed in the turn.
            held = self._turn_allowance(speed, self.recovery_limit)
            ramp = control.throttle * (7 - self.recovery_ticks) / 6.
            control.throttle = min(control.throttle, max(held, ramp))
            self.recovery_ticks -= 1
