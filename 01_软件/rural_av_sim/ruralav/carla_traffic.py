"""Frame-local CARLA route evidence. No inference across missing or skipped JPEGs."""
from dataclasses import dataclass, replace
import math
from numbers import Integral, Real
import struct
from time import monotonic
from zlib import crc32


@dataclass(frozen=True)
class Projection:
    box: tuple
    forward_m: float
    lateral_m: float
    vehicle: bool
    clear: bool
    opposing: bool = False


@dataclass(frozen=True)
class Traffic:
    frame: int
    sent: float
    actors: tuple[Projection, ...]


def decode_traffic(comment, width, height):
    """Decode one JPEG COM payload. Discard the whole set if even one row is invalid."""
    marker = b'CARLA-TRAFFIC-1'
    offset = len(marker) + struct.calcsize('>HHQd')
    size = len(comment) - offset - 4
    if not 17 <= size <= 256*17 or size % 17 or comment[:len(marker)] != marker:
        return None
    if crc32(comment[:-4]) != int.from_bytes(comment[-4:], 'big'):
        return None
    w, h, frame, sent = struct.unpack_from('>HHQd', comment, len(marker))
    if (w, h) != (width, height) or not math.isfinite(sent):
        return None
    actors = []
    for x1, y1, x2, y2, forward, left, kind in struct.iter_unpack('>4HffB', comment[offset:-4]):
        if not (x1 < x2 < width and y1 < y2 < height and kind in (0, 1, 2, 3)
                and -100 <= forward <= 100 and -100 <= left <= 100):
            return None
        actors.append(Projection((x1, y1, x2, y2), forward, left, kind > 0, kind == 2, kind == 3))
    return Traffic(frame, sent, tuple(actors))


def _area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def _overlap(a, b):
    return (max(0., min(a[2], b[2]) - max(a[0], b[0]))
            * max(0., min(a[3], b[3]) - max(a[1], b[1])))


def _distant_contact_matches(ob, actor):
    # A few extra roof pixels can halve the overlap of a distant car. Require
    # both footpoints and the independently projected ground range to agree.
    left, top, right, bottom = actor.box
    height = bottom - top
    if not (8 <= height <= 15 and actor.forward_m >= 25.
            and abs(ob.x_m - actor.forward_m) <= 2*actor.forward_m/height):
        return False
    for box in (ob.detector_box, ob.box):
        if (abs((box[0]+box[2]-left-right)/2) > 2 or abs(box[3]-bottom) > 1.5
                or _overlap(box, actor.box) < .8*_area(actor.box) or _area(box) > 2.5*_area(actor.box)):
            return False
    return True


def _clipped_flank_matches(boxes, actor, width):
    # When the longitudinal footprints overlap, the first visible part of a
    # passing car may fill less than half the clipped cuboid. Require the same
    # image edge, substantial span on both axes and agreement at the wheels.
    if not (abs(actor.forward_m) <= .1 and .8 <= abs(actor.lateral_m) <= 2.2):
        return False
    left, top, right, bottom = actor.box
    edge, pixel = (0, 0) if actor.lateral_m > 0 else (2, width-1)
    if actor.box[edge] != pixel:
        return False
    for box in boxes:
        x1, y1, x2, y2 = box
        if not (abs(box[edge]-pixel) <= 2 and left-1 <= x1 and x2 <= right+1 and top-1 <= y1
                and abs(y2-bottom) <= .1*(bottom-top) and x2-x1 >= .65*(right-left)
                and y2-y1 >= .60*(bottom-top)):
            return False
    return True


def _queue_label(ob, candidates, boxes, width):
    """Display only. Resolve a centred lead in front of smaller projected cars."""
    lead = max(candidates, key=lambda actor: _area(actor.box))
    if (not lead.vehicle or lead.clear or abs(lead.lateral_m) > .15
            or not all(box[0] < width/2 < box[2] for box in (lead.box, *boxes))):
        return None
    # Close up, the projected roof and bumper overhang the visible silhouette.
    # Further back, require independent ground range and a tight fit to both
    # boxes. Allow one pixel of rounding at the edges of a smaller projection.
    close = ob.score >= .65 and 0. <= lead.forward_m <= 8.
    aligned = (ob.score >= .30 and 4. <= lead.forward_m <= 30.
               and abs(ob.x_m - lead.forward_m) <= max(2.5, .15*lead.forward_m))
    left, top, right, bottom = lead.box
    height, area = bottom-top, _area(lead.box)
    for box in boxes:
        common = _overlap(box, lead.box)
        close = close and common >= .95*_area(box) and _area(box) >= .5*area
        aligned = (aligned and common >= .70*(_area(box) + area - common)
                   and abs(box[3]-bottom) <= .10*height)
    for other in candidates:
        if other is lead:
            continue
        if not other.vehicle or other.forward_m < lead.forward_m + 5.:
            return None
        size = _area(other.box)
        close = close and size <= .12*area and _overlap(other.box, lead.box) == size
        x1, y1, x2, y2 = other.box
        aligned = (aligned and size <= .5*area and left-1 <= x1 and x2 <= right+1
                   and top-1 <= y1 and y2 <= bottom-.20*height)
    return lead if close or aligned else None


def _narrow_side_track(ob, actor, width):
    """A clipped detector can widen faster than its smoothed track on entry."""
    if not (actor.vehicle and actor.clear and abs(actor.forward_m) <= .1
            and .95 <= abs(actor.lateral_m) <= 2.2 and isinstance(ob.track_id, Integral) and ob.score >= .75
            and 0. < ob.x_m <= 3. and 1.5 <= abs(ob.y_m) <= 3. and ob.y_m*actor.lateral_m > 0.):
        return False
    edge, pixel = (0, 0) if actor.lateral_m > 0. else (2, width-1)
    raw, track = ob.detector_box, ob.box
    w, h = raw[2]-raw[0], raw[3]-raw[1]
    return (actor.box[edge] == pixel and abs(raw[edge]-pixel) <= 1.
            and .45*w <= track[2]-track[0] <= w
            and abs(track[0]+track[2]-raw[0]-raw[2]) <= .20*w
            and max(abs(track[i]-raw[i]) for i in (1, 3)) <= .10*h
            and _overlap(track, raw) >= .90*_area(track)
            and _overlap(track, actor.box) >= .98*_area(track))


def _match(ob, actors, width, *, display_only=False, claimed=()):
    # A distant ByteTrack observation can be a few pixels high. Require a
    # separately recorded raw box and stronger spatial agreement for its label.
    if display_only and (ob.detector_box is None or ob.track_id is None):
        return None
    min_score, min_size = (.10, 8) if display_only else (.5, 15)
    if (ob.cls not in ('car', 'truck', 'bus') or ob.detection_source != 'detector'
            or ob.classification_source != 'detector' or ob.observation_age_s != 0.
            or ob.wiper_contact_occluded or not min_score <= ob.score <= 1.):
        return None
    boxes = (ob.box,) if ob.detector_box is None else (ob.detector_box, ob.box)
    measured = boxes[0]
    for box in boxes:
        if not (len(box) == 4 and all(map(math.isfinite, box)) and min(box[2]-box[0], box[3]-box[1]) >= min_size):
            return None
    # A second plausible actor under either box vetoes a driving association.
    candidates = [a for a in actors if any(_overlap(box, a.box) >= .30*min(_area(box), _area(a.box))
                                            for box in boxes)]
    if _overlap(ob.box, measured) < .55*max(_area(ob.box), _area(measured)):
        if (display_only or len(candidates) != 1 or not _narrow_side_track(ob, candidates[0], width)
                or any(_overlap(box, other.box) > 0 for other in actors if other is not candidates[0] for box in boxes)):
            return None
    if display_only and len(candidates) > 1:
        # An ambiguous queue estimate cannot take a lead already matched by
        # another detection, or cancel its tighter longitudinal constraint.
        lead = _queue_label(ob, candidates, boxes, width)
        return None if lead in claimed else lead
    if len(candidates) != 1 or not candidates[0].vehicle:
        return None
    actor = candidates[0]
    common = _overlap(measured, actor.box)
    union = _area(actor.box) + _area(measured) - common
    if display_only:
        aligned = common >= .70*union and _overlap(ob.box, actor.box) >= .5*max(_area(ob.box), _area(actor.box))
        if not aligned and not _distant_contact_matches(ob, actor):
            return None
    elif common < .80*_area(measured) or (common < .5*union and not _clipped_flank_matches(boxes, actor, width)):
        return None
    return actor


def _clear(ob, actor, center):
    if not (actor.clear and -.1 <= actor.forward_m <= 12. and .8 <= abs(actor.lateral_m) <= 2.2):
        return False
    # The tracker, this frame's raw detection and the independent projection all
    # have to clear the center on the side measured in vehicle coordinates.
    for box in (ob.box, ob.detector_box, actor.box):
        if box is not None and not (box[2] < center if actor.lateral_m > 0 else box[0] > center):
            return False
    return True


def _meeting_matches(ob, actor, actors, width, age):
    """An opposing projection may only refine a well-matched off-path range."""
    if not (actor.opposing and age <= .55 and not ob.in_corridor and ob.score >= .70
            and 1.32 <= actor.lateral_m <= 2.2 and -.1 <= actor.forward_m <= 3.
            and isinstance(ob.x_m, Real) and 0. < ob.x_m <= 6.
            and isinstance(ob.y_m, Real) and 2. <= ob.y_m <= 4.):
        return False
    if actor.lateral_m < 1.45:
        # The last sliver of a departing car may have a fresh, untracked
        # detection only. Require close contact agreement on the same edge.
        left, top, right, bottom = actor.box
        if ob.track_id is not None or ob.detector_box is not None:
            return False
        _, y1, _, y2 = ob.box
        return (ob.cls == 'car' and age <= .35 and ob.score >= .75 and ob.x_m <= 3.
                and abs(actor.forward_m) <= .02 and left == 0 and right <= .18*width
                and ob.distance_source == 'metric3d' and ob.zone == 'near'
                and _clipped_flank_matches((ob.box,), actor, width)
                and abs(y1-top) <= .16*(bottom-top) and abs(y2-bottom) <= .06*(bottom-top)
                and all(_overlap(actor.box, other.box) == 0. for other in actors if other is not actor))
    if not isinstance(ob.track_id, Integral) or ob.detector_box is None:
        return False
    boxes = actor.box, ob.box, ob.detector_box
    if ob.score < .80:
        left, top, right, bottom = actor.box
        span, height = right-left, bottom-top
        if not (abs(actor.forward_m) <= .1 and ob.x_m <= 3.5 and left == 0
                and all(0. <= x1 <= 2. and x2 <= right+.12*span and x2-x1 >= .65*span
                        and abs(y1-top) <= .15*height and abs(y2-bottom) <= .20*height
                        and y2-y1 >= .60*height
                        for x1, y1, x2, y2 in boxes[1:])):
            return False
    return (all(box[2] < .35*width for box in boxes)
            and all(_overlap(box, other.box) == 0. for other in actors if other is not actor for box in boxes))


def _measure(ob, actor):
    ob.distance_forward_m, ob.distance_lateral_m = actor.forward_m, actor.lateral_m
    ob.distance_m = ob.distance_observation_m = ob.distance_unadjusted_m = math.hypot(
        actor.forward_m, actor.lateral_m)
    ob.distance_scale = 1.
    ob.distance_origin, ob.distance_target = 'ego_body', 'actor_envelope'
    ob.distance_source, ob.distance_status = 'carla_actor', 'measured'
    ob.distance_estimated = ob.distance_borrowed = ob.distance_conflict = ob.distance_limited = False
    ob.distance_std_m = ob.distance_lower_m = ob.distance_upper_m = math.nan
    ob.distance_confidence = 1.
    ob.distance_note = 'CARLA 同帧车辆包围盒之间的水平净距，前向和左侧为正'


def review_traffic(image, obstacles):
    """Update GUI ranges in place, but return a separate conservative advisory view."""
    data = getattr(image, 'carla_traffic', None)
    if not isinstance(data, Traffic):
        return obstacles
    try:
        height, width = image.shape[:2]
        age = monotonic()-data.sent
        if not (0. <= age <= .8 and isinstance(width, Integral) and isinstance(height, Integral)):
            return obstacles
        for actor in data.actors:
            x1, y1, x2, y2 = actor.box
            if not (0 <= x1 < x2 < width and 0 <= y1 < y2 < height and math.isfinite(actor.forward_m)
                    and math.isfinite(actor.lateral_m)):
                return obstacles
        matches = [_match(ob, data.actors, width) for ob in obstacles]
        ranges = [match or _match(ob, data.actors, width, display_only=True, claimed=matches)
                  for ob, match in zip(obstacles, matches)]
    except (ArithmeticError, AttributeError, IndexError, TypeError, ValueError):
        # No original observations have been changed yet. Ignore malformed evidence.
        return obstacles
    keep = []
    for ob, actor, label in zip(obstacles, matches, ranges):
        if actor is None:
            if label is not None and ranges.count(label) == 1:
                # Freeze the monocular evidence for the planner before updating
                # the GUI. A weak association must never grant a side exemption.
                keep.append(replace(ob))
                _measure(ob, label)
                ob.distance_estimated = True
                ob.distance_status = 'estimated'
                ob.distance_confidence = ob.score
                ob.distance_note = 'CARLA 同帧包围盒净距，目标关联为估计，仅供显示'
            else:
                keep.append(ob)
            continue
        if ranges.count(actor) != 1:
            keep.append(ob)
            continue
        original = replace(ob)
        # The snapshot's oriented cuboids give an independent same-frame
        # surface gap, even when a route/map lookup is unavailable.  Keep the
        # measured values for the GUI/export while deciding motion conservatively.
        _measure(ob, actor)
        if _clear(ob, actor, width/2):
            continue
        # The no-corridor fallback reads range components. Keep the detection,
        # ground point and TTC intact for all other checks.
        if _meeting_matches(original, actor, data.actors, width, age):
            _measure(original, actor)
        # Keep all visual STOP evidence. Only tighten calibrated lead distance
        # for overlapping lateral footprints, never lift an existing stop.
        if abs(actor.lateral_m) < .01 and actor.forward_m >= 0.:
            original.x_m = min(actor.forward_m, original.x_m)
        keep.append(original)
    return keep
