"""Display-only map route projected in the coordinates of the decoded CARLA image."""
from dataclasses import dataclass, replace
import math
import struct

import numpy as np

from .carla_traffic import Projection, Traffic
from .types import RoadGuidanceOutput


@dataclass
class _RouteGuidance(RoadGuidanceOutput):
    # The renderer can hide ground behind actors on a preview-only frame.
    # Keep these separate from tracked detections and advisory inputs.
    occluders: tuple[Projection, ...] = ()


def projected_actors(image):
    packet = getattr(image, 'carla_traffic', None)
    return packet.actors if isinstance(packet, Traffic) else ()


@dataclass(frozen=True)
class _Path:
    center_px: np.ndarray
    guidance: _RouteGuidance


# At 10 cm spacing, a tapered kernel with a standard deviation of 85 cm
# attenuates the map's metre-spaced segments without mixing camera frames.
_STEP = .1
_FILTER_RADIUS = 26
_WEIGHTS = np.exp(-.5 * (np.arange(-_FILTER_RADIUS, _FILTER_RADIUS + 1) * _STEP / .85)**2)
_WEIGHTS /= _WEIGHTS.sum()


def _origin_station(point):
    """Arc length from a forward-facing camera to the first visible waypoint."""
    x, y = point[:2]
    chord = math.hypot(x, y)
    # A circular arc tangent at the camera subtends twice the bearing of
    # its chord. Inferring this angle from the *next* segment would lose
    # the straight approach when the planner pops the entrance to a bend.
    bearing = math.atan2(y, x)
    if abs(bearing) < 1.e-5:
        return chord
    return min(chord + .25, chord * bearing / math.sin(bearing))


def _curve(points, focal, height):
    # Distance along the ordered plan, including sections past the apex of a
    # bend. Sorting by camera depth would connect unrelated arms of a turn.
    steps = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    # A route packet can contain a section transition that keeps the same
    # forward/lateral spacing while jumping to another elevation.  Treat
    # that as a discontinuity before interpolation so a turn or ramp cannot
    # be drawn through the unrelated level.
    vertical = np.abs(np.diff(points[:, 2]))
    breaks = np.flatnonzero((steps > 3.) | (vertical > .75))
    if breaks.size:
        points = points[:breaks[0]+1]
        steps = steps[:breaks[0]]
    if len(points) < 3:
        return None
    points = points[np.r_[True, steps > .025]]
    if len(points) < 3:
        return None
    lengths = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    s = np.r_[0., np.cumsum(lengths)]
    start = np.flatnonzero(points[:, 0] > .5)
    if not start.size:
        return None
    i = start[0]
    if len(points) - i < 3:
        return None
    s += _origin_station(points[i]) - s[i]
    # The local planner may have consumed the near waypoints while the
    # camera frame was queued.  Keep a route whose first point is up to 10 m
    # away and bridge the unseen part below instead of dropping the overlay.
    if s[i] > 10. or abs(points[i, 1]) > 2.5 or not -3. < points[i, 2] < -.4:
        return None
    # The local planner continuously pops nearby waypoints. Use a stable
    # metric join station, independent of which sample is first this tick.
    nearby = np.arange(i, min(i + 6, len(points)))
    if len(nearby) < 3 or s[nearby[-1]] - s[i] < 1.:
        return None
    grade, intercept = np.polyfit(s[nearby] - s[i], points[nearby, 2], 1)
    # Intersect the local road grade with the bottom display ray. Using each
    # frame's first waypoint height directly makes an uphill lane appear to
    # breathe as the planner consumes samples.
    vertical_ray = (height*.5+4.)/focal
    if not math.isfinite(grade) or grade + vertical_ray <= .1:
        return None
    z_at_origin = float(intercept - grade * s[i])
    near = -z_at_origin / (grade + vertical_ray)
    join = min(s[-1]-.6, max(6.5, s[i]+.5))
    if join < near+2. or s[-1] < 5. or join < s[i]:
        return None
    stations = np.arange(near, min(s[-1], 35. + _STEP*_FILTER_RADIUS), _STEP)
    route = np.column_stack([np.interp(stations, s, column) for column in points.T])
    # Match the position and tangent at the metric join, independent of
    # where it falls between the two nearest 10 cm samples.
    a, b = max(s[i], join-1.), min(s[-1], join+1.)
    before, end, after = np.column_stack([np.interp([a, join, b], s, col) for col in points.T])
    tangent = (after - before)/(b - a)
    anchor = np.array([near, 0., z_at_origin + grade * near])
    k = int(np.searchsorted(stations, join))
    span = join - near
    t = (stations[:k, None] - near)/span
    mix = t*t*(3.-2.*t)
    bridge = (anchor + mix*(end-anchor)
              + span*t*(1.-t)*((1.-t)*[1., 0., grade] - t*tangent))
    route[:k] = bridge
    # Filter the complete 3D curve across the join. Odd reflection preserves
    # straight slopes at both ends. Fade in from the original hood tangent
    # so the near corridor stays attached to the bottom of the image.
    padded = np.pad(route, ((_FILTER_RADIUS, _FILTER_RADIUS), (0, 0)),
                    mode='reflect', reflect_type='odd')
    smooth = np.column_stack([np.convolve(col, _WEIGHTS, 'valid') for col in padded.T])
    smooth[:k] = bridge + mix*(smooth[:k] - bridge)
    return smooth[stations < 35.]


def decode_path(comment, width, height):
    """Read the bounded JPEG comment. Unknown or unusable plans leave vision intact."""
    if (comment[:12] != b'CARLA-PATH-1' or not 60 <= len(comment) <= 24+64*12
            or len(comment) % 12 or width <= 0 or height <= 0):
        return None
    w, h, fov, physical_width = struct.unpack_from('>HHff', comment, 12)
    if (w, h) != (width, height) or not 1. < fov < 179. or not 1. <= physical_width <= 4.:
        return None
    points = np.frombuffer(comment, dtype='>f4', offset=24).astype(float).reshape(-1, 3)
    if not np.isfinite(points).all():
        return None
    points[:, 1] *= -1.  # CARLA is right-positive. Our ground axes are forward, left.
    focal = .5*w/math.tan(math.radians(fov*.5))
    curve = _curve(points, focal, h)
    if curve is None:
        return None
    xy = curve[:, :2]
    tangent = np.gradient(xy, axis=0)
    tangent[0] = (_STEP, 0.)  # The bridge starts parallel to the camera.
    norm = np.linalg.norm(tangent, axis=1)
    lateral = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    lateral *= (.5*physical_width/np.maximum(norm, 1.e-9))[:, None]
    left, right = xy+lateral, xy-lateral
    # Stop at a discontinuity, a foldover or a horizon crossing, before
    # projecting. Clamping individual edge pixels would draw spikes at turns.
    bad = ((norm < .02) | (left[:, 0] <= .25) | (right[:, 0] <= .25)
           | (curve[:, 2] >= -.02) | (np.abs(xy[:, 1])*focal > .55*w*xy[:, 0]))
    for edge in (left, right):
        bad[1:] |= np.sum(np.diff(edge, axis=0)*np.diff(xy, axis=0), axis=1) <= 0.
    invalid = np.flatnonzero(bad)
    n = int(invalid[0]) if invalid.size else len(xy)
    if n < 20:
        return None
    def project(ground):
        return np.column_stack((w*.5-focal*ground[:n, 1]/ground[:n, 0],
                                h*.5-focal*curve[:n, 2]/ground[:n, 0]))
    polygon = np.vstack((left[:n], right[:n][::-1]))
    polygon_px = np.vstack((project(left), project(right)[::-1]))
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy[:n], axis=0), axis=1))]
    lookahead = min(8., lengths[-1])
    target = [float(np.interp(lookahead, lengths, axis)) for axis in xy[:n].T]
    guidance = _RouteGuidance(
        valid=True, source='carla_route', reason='CARLA 地图规划路线，仅供仿真显示',
        center_ground=xy[:n], polygon_ground=polygon, polygon_px=polygon_px,
        width_m=physical_width, distance_m=float(lengths[-1]), lookahead_m=lookahead,
        target_x_m=target[0], target_y_m=target[1], vehicle_anchored=True,
        partially_visible=bool(np.any((polygon_px[:, 0] < 0.) | (polygon_px[:, 0] >= w))))
    return _Path(project(xy), guidance)


def apply_path(image, result):
    """Build a GUI copy while leaving the original measurements and decisions alone."""
    path = getattr(image, 'carla_path', None)
    if not isinstance(path, _Path):
        return result
    actors = projected_actors(image)
    guidance = replace(path.guidance, occluders=actors) if actors else path.guidance
    return replace(result, road=replace(result.road, display_center_px=path.center_px),
                   road_guidance=guidance)
