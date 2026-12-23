"""CARLA route assistance. Carry one RGB exposure's cuboid projections inside its JPEG."""
import math
import struct
from dataclasses import dataclass
from time import monotonic
from zlib import crc32


_MARKER = b'CARLA-TRAFFIC-1'


def _body_bounds(box, pose, origin, c, s):
    vertices = box.get_world_vertices(pose)
    x = [c*(v.x-origin.x) + s*(v.y-origin.y) for v in vertices]
    y = [c*(v.y-origin.y) - s*(v.x-origin.x) for v in vertices]
    return min(x), max(x), min(y), max(y)


def approach_limit(history, ego, shapes, speed_kmh):
    """Additional speed ceiling and minimum brake for nearby closing vehicles in CARLA."""
    if not shapes or not history:
        return math.inf, 0.
    latest = history[-1]
    now = latest.timestamp.elapsed_seconds
    previous = next((item for item in reversed(history) if .15 <= now-item.timestamp.elapsed_seconds <= .35), None)
    state = latest.find(ego.id)
    if state is None or not math.isfinite(speed_kmh):
        return 0., .85
    pose = state.get_transform()
    origin = pose.location
    yaw = math.radians(pose.rotation.yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    _, front, left, right = _body_bounds(ego.bounding_box, pose, origin, c, s)
    limit, brake = math.inf, 0.
    for shape in shapes:
        if not shape.car:
            continue
        actor = latest.find(shape.id)
        if actor is None:
            continue
        other = actor.get_transform()
        point = other.location
        if (abs(point.z-origin.z) > 2.5 or math.hypot(point.x-origin.x, point.y-origin.y) > 45.
                or _angle(other.rotation.yaw, pose.rotation.yaw) > 30.):
            continue
        rear, nose, low, high = _body_bounds(shape.bounding_box, other, origin, c, s)
        gap, side = rear-front, max(low-right, left-high)
        if nose < front or side > 1.35 or gap > 36.:
            continue
        # A gap in the tick callback, or a newly spawned car, must not turn
        # off lead-vehicle braking. Use its live velocity until history exists.
        old = previous.find(shape.id) if previous is not None else None
        if old is None:
            velocity = actor.get_velocity()
            dx, dy = velocity.x, velocity.y
        else:
            start = old.get_transform().location
            dt = now - previous.timestamp.elapsed_seconds
            dx, dy = (point.x-start.x)/dt, (point.y-start.y)/dt
        if not math.isfinite(dx) or not math.isfinite(dy):
            return 0., .85
        along = c*dx + s*dy
        inward = (s*dx-c*dy) * (1 if low-right > left-high else -1)
        closing = speed_kmh/3.6 - along
        merging = side <= .15 or (inward > .30 and side <= inward * 1.2 + .25)
        if merging:
            # Bound relative speed early, leaving 2.5 m of bumper clearance,
            # 0.75 s of control latency and 1.7 m/s² of normal deceleration.
            relative = max(0., closing)
            if gap <= 2. + .65*relative + relative**2/7.:
                limit, brake = 0., max(brake, .85)
                continue
            reserve = .75 * 1.7
            allowed = max(0., along + math.sqrt(reserve**2 + 3.4*max(0., gap-2.5)) - reserve)
            limit = min(limit, 3.6*allowed)
            excess = speed_kmh/3.6 - allowed
            if excess > 0.:
                brake = max(brake, min(.55, .08 + .14*excess))
        elif 0. <= gap <= 18. and closing > .5:
            # Keep moving past parallel cars, but bound the speed difference
            # while still behind a slower neighbour near our lane boundary.
            allowed = max(2.5, along + max(1.0, (gap-1.5)/1.8))
            limit = min(limit, 3.6*allowed)
            excess = speed_kmh/3.6 - allowed
            if excess > 0.:
                brake = max(brake, min(.4, .12*excess))
    return limit, brake


def _project(vertices, matrix, focal, width, height):
    """Clip cuboid edges to both sides of the frustum before perspective division."""
    corners = [tuple(r[0]*p.x + r[1]*p.y + r[2]*p.z + r[3] for r in matrix[:3]) for p in vertices]
    slope = width / (2*focal)
    points = [p for p in corners if abs(p[1]) <= slope*p[0]]
    for i, a in enumerate(corners):
        for bit in (1, 2, 4):
            if i & bit:
                continue
            b = corners[i | bit]
            for k in (-slope, slope):
                u, v = a[1] - k*a[0], b[1] - k*b[0]
                if u*v < 0:
                    points.append(tuple(start + u/(u-v)*(end-start) for start, end in zip(a, b)))
    pixels = [(width/2 + focal*y/x, height/2 - focal*z/x) for x, y, z in points if x > .05]
    if not pixels:
        return None
    xs, ys = zip(*pixels)
    left, right = max(0, round(min(xs))), min(width-1, round(max(xs)))
    top, bottom = max(0, round(min(ys))), min(height-1, round(max(ys)))
    return (left, top, right, bottom) if right > left and bottom > top else None


def _angle(a, b):
    return abs((a-b+180.) % 360. - 180.)


def _outward_split(ego_lane, lane, distance, speed):
    """A proven overtake may lead to a straight lane plus a turn away from us."""
    # The neighbour still needs a full second plus two metres of unbranched
    # straight lane. Inspect both continuations beyond the original lookahead.
    if distance <= speed + 2.:
        return False
    straight = lane.next(speed + 2.)
    origin, ego = lane.transform, ego_lane.transform
    yaw = origin.rotation.yaw
    if not (len(straight) == 1 and not straight[0].is_junction and straight[0].road_id == lane.road_id
            and straight[0].lane_id == lane.lane_id and _angle(yaw, straight[0].transform.rotation.yaw) <= 1.
            and _angle(yaw, ego.rotation.yaw) <= 1. and 2.5 <= lane.lane_width <= 4.5
            and 2.5 <= ego_lane.lane_width <= 4.5):
        return False
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

    def lateral(pt):
        return c*(pt.y-origin.location.y) - s*(pt.x-origin.location.x)

    offset = -lateral(ego.location)
    if not .5*(lane.lane_width+ego_lane.lane_width)-.05 <= abs(offset) <= 5.:
        return False
    side = math.copysign(1., offset)
    previous = {}
    for d in range(distance, distance+5):
        ahead = lane.next(d)
        ids = {(wp.junction_id, wp.road_id, wp.lane_id) for wp in ahead}
        if len(ahead) != 2 or len(ids) != 2 or (previous and previous.keys() != ids):
            return False
        turns = {}
        for wp in ahead:
            tf = wp.transform
            angle = side*((tf.rotation.yaw-yaw+180.) % 360. - 180.)
            outward = side*lateral(tf.location)
            along = c*(tf.location.x-origin.location.x)+s*(tf.location.y-origin.location.y)
            branch = wp.junction_id, wp.road_id, wp.lane_id
            old_angle, old_offset = previous.get(branch, (0., 0.))
            if not (wp.is_junction and wp.junction_id == ahead[0].junction_id >= 0 and -.05 <= angle <= 35.
                    and abs(wp.lane_width-lane.lane_width) <= .05 and -.02 <= outward <= 2.
                    and d-1.5 <= along <= d+.1
                    and outward >= old_offset-.02 and angle >= old_angle-.05):
                return False
            turns[branch] = angle, outward
        through, turn = sorted(turns.values())
        if through[0] > .1 or through[1] > .05:
            return False
        previous = turns
    return turn[0] >= 5. and turn[1] >= .10


def _parallel_checked(road, ego, other, c, s, gap, observed=None, confirm_pass=None):
    """Require independent lane and kinematic evidence for the next two seconds."""
    # Two normally adjacent car bodies leave roughly a 0.5–1.3 m painted gap.
    # A 4 m shoulder-space gap is not evidence that a detector box on the
    # pavement edge is the same in-lane hazard, so keep it conservative.
    if road is None or not .6 <= gap <= 2.2:
        return False
    lanes, lateral = [], []
    for index, state in enumerate((ego, other)):
        tf = state.get_transform()
        yaw = tf.rotation.yaw
        v, a = state.get_velocity(), state.get_acceleration()
        vx, vy, ay = c*v.x + s*v.y, c*v.y - s*v.x, c*a.y - s*a.x
        turn = abs(state.get_angular_velocity().z)
        if observed is not None:
            # Two measured straight intervals corroborate sub-degree steering
            # corrections. Include the actual rate in the clearance budget.
            vx = max(vx, observed[index])
        # A stopped vehicle in an adjacent lane is still a parallel vehicle.
        # Require the map-lane check as well as zero lateral drift so that
        # stationary objects in our lane remain conservative.
        if not ((-.05 if state is ego else -.10) <= vx <= 35. and abs(vy) <= .10 and abs(ay) <= .10
                and turn <= (.5 if observed is not None else .02)):
            return False
        try:
            lane = road.get_waypoint(tf.location, project_to_road=False)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # Route disambiguation is optional.  Preserve the cuboid evidence
            # and exact same-frame range when an RPC/map lookup is unavailable.
            return False
        if not lane or lane.is_junction or not _angle(yaw, lane.transform.rotation.yaw) <= 3.:
            return False
        # Disallow an imminent branch/curve, including turns before the yaw rate changes.
        horizon = 1. if observed is not None else 2.
        for d in range(2, math.ceil(horizon*vx + 6.), 2):
            ahead = lane.next(d)
            if (index == 1 and observed and len(ahead) == 2 and observed[1] >= observed[0]+1.
                    and observed[2] <= .03 and math.hypot(v.x, v.y) <= .05
                    and confirm_pass and confirm_pass()
                    and _outward_split(lanes[0], lane, d, vx)):
                break
            if (len(ahead) != 1 or ahead[0].is_junction or ahead[0].road_id != lane.road_id
                    or ahead[0].lane_id != lane.lane_id or not _angle(yaw, ahead[0].transform.rotation.yaw) <= 3.):
                return False
        lanes.append(lane)
        lateral.append((vy, ay, math.radians(turn)*vx))
    first, second = lanes
    # Subtract the worst lateral displacement over the horizon. A closing or
    # accelerating cut-in must never qualify on its instantaneous gap alone.
    drift = 2*abs(lateral[1][0]-lateral[0][0]) + 2*abs(lateral[1][1]-lateral[0][1])
    if observed is not None:
        drift = (max(observed[2], abs(lateral[1][0]-lateral[0][0]))
                 + .5*(abs(lateral[1][1]-lateral[0][1]) + lateral[1][2] + lateral[0][2]))
    return (first.road_id == second.road_id and first.lane_id*second.lane_id > 0
            and abs(first.lane_id-second.lane_id) == 1 and gap-drift >= .90
            and _angle(ego.get_transform().rotation.yaw, other.get_transform().rotation.yaw) <= 3.)


def _parallel(road, ego, other, c, s, gap):
    try:
        return _parallel_checked(road, ego, other, c, s, gap)
    except (ArithmeticError, AttributeError, RuntimeError, TypeError, ValueError):
        # Route-lane evidence can refine the advisory, but never gates the
        # independently computed same-frame cuboid distance.
        return False


def _pose_consistent(exposure, current, dt, c, s):
    """Verify a later snapshot agrees with the exposure pose."""
    if exposure is None or current is None or not math.isfinite(dt) or not .05 <= dt <= .8:
        return False
    try:
        first, later = exposure.get_transform(), current.get_transform()
        dvx = later.location.x - first.location.x
        dvy = later.location.y - first.location.y
        v0, v1 = exposure.get_velocity(), current.get_velocity()
        expected_x = (c * (v0.x + v1.x) + s * (v0.y + v1.y)) * .5 * dt
        expected_y = (c * (v0.y + v1.y) - s * (v0.x + v1.x)) * .5 * dt
        actual_x, actual_y = c * dvx + s * dvy, c * dvy - s * dvx
        return abs(actual_x - expected_x) <= .25 and abs(actual_y - expected_y) <= .08
    except (ArithmeticError, AttributeError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class _Shape:
    id: int
    bounding_box: object
    car: bool


def actor_shapes(world, vehicle, *, actors=None):
    """Cache dimensions, never positions. Poses come from the exposure snapshot."""
    if actors is None:
        actors = world.get_actors()
    if hasattr(actors, 'filter'):
        selected = [a for kind in ('vehicle.*', 'walker.*', 'static.*') for a in actors.filter(kind)]
    else:
        selected = [a for a in actors if a.type_id.startswith(('vehicle.', 'walker.', 'static.'))]
    return tuple(_Shape(a.id, a.bounding_box, a.type_id.startswith('vehicle.') and
                        a.attributes.get('base_type') in ('car', 'truck', 'bus', 'van'))
                 for a in selected if a.id != vehicle.id)


class ShapeCatalog:
    """One CARLA world per catalogue. An actor's cuboid is immutable for its lifetime."""

    def __init__(self):
        self._known = set()
        self._shapes = ()

    def refresh(self, world, vehicle):
        # Reading bounding_box involves an RPC in this simulator build. Snapshot
        # identifiers are local, including the IDs of lights and scene objects.
        ids = {item.id for item in world.get_snapshot()}
        ids.discard(vehicle.id)
        if ids == self._known:
            return self._shapes
        added = ids - self._known
        keep = tuple(shape for shape in self._shapes if shape.id in ids)
        found = set()
        if added:
            actors = list(world.get_actors(sorted(added)))
            keep += actor_shapes(world, vehicle, actors=actors)
            found.update(a.id for a in actors)
        # Retry IDs missed during an RPC race. Publish only after a full refresh.
        self._known = (ids & self._known) | found
        self._shapes = keep
        return keep


def _passing_speeds(history, snap, ego_id, actor_id, c, s):
    """Estimate two longitudinal speeds when a position-driven car moves in steps."""
    now = snap.timestamp.elapsed_seconds
    samples = []
    for entry in (snap, *reversed(history)):
        t = entry.timestamp.elapsed_seconds - now
        if t < -.55:
            break
        if t > 0 or (samples and t == 0):
            continue
        pair = entry.find(ego_id), entry.find(actor_id)
        if not all(pair):
            return None
        a, b = (p.get_transform().location for p in pair)
        row = (t, c*a.x + s*a.y, c*b.x + s*b.y, c*a.y - s*a.x, c*b.y - s*b.x)
        if samples:
            last = samples[-1]
            dt = last[0]-t
            if not (0. < dt <= .10 and -.005 <= last[2]-row[2] <= 1.2
                    and all(abs(row[i]-samples[0][i]) <= .004 - .10*t for i in (3, 4))):
                return None
        samples.append(row)
    if len(samples) < 8 or samples[-1][0] > -.44:
        return None

    def fit(points):
        if len(points) < 3 or points[0][0]-points[-1][0] < .15:
            return None
        mean = sum(p[0] for p in points)/len(points)
        denom = sum((p[0]-mean)**2 for p in points)
        ego, other = (sum((p[0]-mean)*(p[i]-points[0][i]) for p in points)/denom for i in (1, 2))
        return (ego, other) if 0. <= ego <= 20. and ego+.25 <= other <= 25. else None

    # Require the neighbour to be pulling ahead in both halves. In particular,
    # an old passing manoeuvre must not mask a car that just stopped.
    if (not fit([p for p in samples if p[0] < -.25]) or not fit([p for p in samples if p[0] >= -.25])
            or not any(p[0] >= -.12 and samples[0][2]-p[2] > .05 for p in samples)):
        return None
    return fit(samples)


def _observed_pass(history, snap, latest, ego_id, actor_id, road, c, s, gap):
    """A position-driven CARLA actor may report zero speed even while overtaking."""
    if road is None or not .95 <= gap <= 2.2:
        return False
    try:
        now = snap.timestamp.elapsed_seconds
        age = latest.timestamp.elapsed_seconds - now
        if not 0. <= age <= .15:
            return False
        prior = []
        end = now
        for entry in reversed(history):
            stamp = entry.timestamp.elapsed_seconds
            if .14 <= end-stamp <= .25:
                prior.append(entry)
                end = stamp
                if len(prior) == 2:
                    break
        if len(prior) != 2:
            return False
        poses = []
        for item in (prior[1], prior[0], snap, latest):
            pair = (item.find(ego_id), item.find(actor_id))
            if not all(pair):
                return False
            poses.append(tuple(st.get_transform().location for st in pair))
        drifts, speeds = [], []
        for i, dt in enumerate((prior[0].timestamp.elapsed_seconds-end, now-prior[0].timestamp.elapsed_seconds, age)):
            steps = [(b.x-a.x, b.y-a.y) for a, b in zip(poses[i], poses[i+1])]
            lateral = [c*dy-s*dx for dx, dy in steps]
            if any(abs(distance) > .004 + .10*dt for distance in lateral):
                return False
            if i < 2:
                along = [(c*dx+s*dy)/dt for dx, dy in steps]
                if not (0. <= along[0] <= 20. and 0. <= along[1] <= 25.):
                    return False
                speeds.append(along)
                drifts.append(abs(lateral[0]-lateral[1])/dt)
            elif any(not -.03 <= c*dx+s*dy <= .55 + dt*25. for dx, dy in steps):
                return False
        fitted = None
        if any(v[1] < v[0]+.25 for v in speeds):
            velocity = snap.find(actor_id).get_velocity()
            if not math.hypot(velocity.x, velocity.y) <= .05:
                return False
            fitted = _passing_speeds(history, snap, ego_id, actor_id, c, s)
            if not fitted:
                return False
            speeds = [fitted]

        def confirm_pass():
            # Demand a second, longer trajectory check when a branch is visible.
            nonlocal fitted
            if fitted is None:
                fitted = _passing_speeds(history, snap, ego_id, actor_id, c, s)
            return fitted is not None and fitted[1] >= fitted[0]+1.

        measured = (max(v[0] for v in speeds), max(v[1] for v in speeds), max(drifts))
        return all(_parallel_checked(road, item.find(ego_id), item.find(actor_id), c, s, gap, measured, confirm_pass)
                   for item in (snap, latest))
    except (ArithmeticError, AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _marked_lane(lane, key):
    if not lane or lane.is_junction or (lane.road_id, lane.section_id, lane.lane_id) != key:
        return False
    mark = lane.left_lane_marking
    return (str(lane.lane_type) == 'Driving' and 3.25 <= lane.lane_width <= 4.
            and str(mark.type) == 'SolidSolid' and str(mark.color) == 'Yellow'
            and str(mark.lane_change) == 'NONE')


def _meeting_lane(rows, snap, vehicle, road, key, speeds):
    """Check measured motion in each vehicle's own lane frame on a bend."""
    previous = None
    for row in rows:
        state = row.find(vehicle.id)
        tf = state.get_transform()
        loc = tf.location
        lane = road.get_waypoint(loc, project_to_road=False)
        if not _marked_lane(lane, key):
            return False
        center = lane.transform
        yaw = center.rotation.yaw
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        v, a = state.get_velocity(), state.get_acceleration()
        speed, drift = c*v.x+s*v.y, c*v.y-s*v.x
        turn = state.get_angular_velocity().z
        offset = c*(loc.y-center.location.y)-s*(loc.x-center.location.x)
        if not (speeds[0] <= speed <= speeds[1] and abs(drift) <= .25 and abs(offset) <= .28
                and abs(loc.z-center.location.z) <= .5 and _angle(tf.rotation.yaw, yaw) <= 4.
                and abs(turn) <= 20. and abs(c*a.y-s*a.x-math.radians(turn)*speed) <= .85):
            return False
        t = row.timestamp.elapsed_seconds
        if previous:
            last, pos, velocity, old_offset = previous
            dt = t-last
            dx = loc.x-pos.x-.5*(v.x+velocity.x)*dt
            dy = loc.y-pos.y-.5*(v.y+velocity.y)*dt
            if not (0. < dt <= .08 and math.hypot(dx, dy) <= .025 + .3*dt
                    and abs(offset-old_offset) <= .006+.20*dt):
                return False
        previous = t, loc, v, offset
        if row is not snap and row is not rows[-1]:
            continue
        # Require a continuous, gently changing divider beyond the encounter.
        last_yaw = yaw
        for distance in (2., 4., 6., 8., 10., 12.):
            ahead = lane.next(distance)
            if len(ahead) != 1 or not _marked_lane(ahead[0], key):
                return False
            heading = ahead[0].transform.rotation.yaw
            if not _angle(heading, last_yaw) <= 4.:
                return False
            if distance == 2.:
                lane_turn = ((heading-yaw+180.) % 360.-180.) * speed / distance
            last_yaw = heading
        if not abs(turn-lane_turn) <= 4.:
            return False
        # Budget lateral drift, acceleration and corner swing over the camera
        # and analysis delay. Every corner must remain in its own lane.
        vertices = vehicle.bounding_box.get_world_vertices(tf)
        if len(vertices) != 8:
            return False
        lateral_acc = c*a.y-s*a.x-math.radians(lane_turn)*speed
        for p in vertices:
            edge = road.get_waypoint(p, project_to_road=False)
            if not _marked_lane(edge, key):
                return False
            ref = edge.transform.location
            margin = .5*edge.lane_width-math.hypot(p.x-ref.x, p.y-ref.y)
            swing = math.hypot(p.x-loc.x, p.y-loc.y)*abs(math.radians(turn-lane_turn))
            if not margin >= max(.40, .1 + .7*(abs(drift)+swing) + .5*.7**2*abs(lateral_acc)):
                return False
    return True


def _meeting(history, snap, latest, ego, actor, road):
    """Only a slow, confirmed meeting across a double yellow centreline qualifies."""
    try:
        now = snap.timestamp.elapsed_seconds
        age = latest.timestamp.elapsed_seconds-now
        if not (0. <= age <= .08 and latest.frame >= snap.frame):
            return False
        rows = [snap]
        for old in reversed(history):
            if old.frame >= snap.frame:
                continue
            rows.append(old)
            if now-old.timestamp.elapsed_seconds >= .32:
                break
        if not now-rows[-1].timestamp.elapsed_seconds >= .32:
            return False
        rows.reverse()
        if latest.frame != snap.frame:
            rows.append(latest)
        lane = road.get_waypoint(snap.find(ego.id).get_transform().location, project_to_road=False)
        key = lane.road_id, lane.section_id, lane.lane_id
        opposite = lane.road_id, lane.section_id, -lane.lane_id
        return (abs(lane.lane_id) == 1 and _meeting_lane(rows, snap, ego, road, key, (0., 1.25))
                and _meeting_lane(rows, snap, actor, road, opposite, (2., 12.)))
    except (ArithmeticError, AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        return False


def _alongside(body, target, c, s):
    # Require actual overlap in the ego longitudinal frame. A diagonal
    # nearest-point vector can be nearly lateral before the cars draw abreast.
    ego, other = [tuple(c*x+s*y for x, y in hull.exterior.coords) for hull in (body, target)]
    return min(max(ego), max(other)) - max(min(ego), min(other)) >= 1.


def _rows(shapes, vehicle, image, snapshot, latest, road, focal, history):
    # Shapely is already a dependency of the CARLA route planner only.
    from shapely.geometry import MultiPoint
    from shapely.ops import nearest_points

    state = snapshot.find(vehicle.id)
    pose = state.get_transform()
    angle = math.radians(pose.rotation.yaw)
    c, s = math.cos(angle), math.sin(angle)
    matrix = image.transform.get_inverse_matrix()

    def footprint(vertices):
        hull = MultiPoint([(p.x, p.y) for p in vertices]).convex_hull
        if not hull.is_valid or not hull.area > 0.:
            raise ValueError('invalid footprint')
        return hull

    body = footprint(vehicle.bounding_box.get_world_vertices(pose))
    for actor in shapes:
        other = snapshot.find(actor.id)
        if other is None:
            continue  # Spawned after exposure.
        tf = other.get_transform()
        if math.hypot(tf.location.x-pose.location.x, tf.location.y-pose.location.y) > 100.:
            continue
        corners = actor.bounding_box.get_world_vertices(tf)
        box = _project(corners, matrix, focal, image.width, image.height)
        if box is None:
            continue
        # Flags 0 and 1 retain overlap evidence even for a walker or a car
        # that cannot be safely separated from the driving path.
        kind, forward, left = 0, 0., 0.
        if actor.car:
            kind = 1
            target = footprint(corners)
            p, q = nearest_points(body, target)
            dx, dy = q.x-p.x, q.y-p.y
            forward, left = c*dx+s*dy, s*dx-c*dy
            if -.1 <= forward <= 12. and abs(left) >= .8:
                # Use the *entire* lateral intervals for filtering. The closest
                # points on diagonal boxes alone can overstate this clearance.
                bounds = [tuple(s*x-c*y for x, y in h.exterior.coords) for h in (body, target)]
                gap = max(min(bounds[1])-max(bounds[0]), min(bounds[0])-max(bounds[1]))
                heading = _angle(tf.rotation.yaw, pose.rotation.yaw)
                approaching = 1.45 <= left <= 2.2 and forward <= 3. and gap >= 1.35 and heading >= 155.
                flank = (gap >= 1.32 and 1.32 <= left < 1.45 and abs(forward) <= .02
                         and box[0] == 0 and box[2] <= .18*image.width and heading >= 170.
                         and _alongside(body, target, c, s))
                if (approaching or flank) and _meeting(history, snapshot, latest, vehicle, actor, road):
                    kind = 3  # Frontal range correction only. Never omit a meeting vehicle.
                elif _observed_pass(history, snapshot, latest, vehicle.id, actor.id, road, c, s, gap):
                    kind = 2
                elif _parallel(road, state, other, c, s, gap):
                    lookup = getattr(latest, 'find', lambda _: None)
                    exposure_time = snapshot.timestamp.elapsed_seconds
                    latest_time = latest.timestamp.elapsed_seconds
                    dt = latest_time - exposure_time
                    current_ego, current_other = lookup(vehicle.id), lookup(actor.id)
                    if (latest.frame == snapshot.frame or
                            (current_ego and current_other
                             and _parallel(road, current_ego, current_other, c, s, gap)
                             and all(_pose_consistent(snapshot.find(identity), current, dt, c, s)
                                     for identity, current in ((vehicle.id, current_ego),
                                                               (actor.id, current_other))))):
                        kind = 2
        yield struct.pack('>4HffB', *box, forward, left, kind)


def annotate_traffic(world, vehicle, image, jpeg, fov, *, snapshots=(), road_map=None, shapes=None):
    """No state is shared across cameras or callbacks. Drop uncertain frames wholesale."""
    try:
        sent = monotonic()
        latest = world.get_snapshot()
        age = latest.timestamp.elapsed_seconds - image.timestamp
        if not (-.001 <= age <= .60 and 0 < fov < 180 and jpeg[:2] == b'\xff\xd8'):
            return jpeg
        snap = next((s for s in (latest, *snapshots) if s.frame == image.frame
                     and abs(s.timestamp.elapsed_seconds-image.timestamp) <= .001), None)
        if snap is None:
            return jpeg
        focal = .5*image.width / math.tan(math.radians(fov/2))
        if shapes is None:
            shapes = actor_shapes(world, vehicle)
        rows = b''.join(_rows(shapes, vehicle, image, snap, latest, road_map, focal, snapshots))
        if not rows or len(rows) > 256*17:
            return jpeg
        payload = _MARKER + struct.pack('>HHQd', image.width, image.height, image.frame, sent) + rows
        payload += struct.pack('>I', crc32(payload))
        return jpeg[:2] + b'\xff\xfe' + struct.pack('>H', len(payload)+2) + payload + jpeg[2:]
    except (ArithmeticError, AttributeError, ImportError, IndexError, RuntimeError, TypeError, ValueError, struct.error):
        # Actor destruction, lost world or an incomplete snapshot must not interrupt RGB.
        return jpeg
