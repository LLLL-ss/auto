"""Review generic debris detections against CARLA's pavement covers."""
import cv2
import numpy as np


from .perception.cover_geometry import _matches_cover, vision_cover, vision_cover_box


def _near_circular_insert(image, target, camera, obstacles):
    from .carla_camera import _CarlaFrame
    from .carla_path import projected_actors

    if (not isinstance(image, _CarlaFrame) or image.carla_signal is None
            or not target.distance_valid or target.distance_m > 2.5):
        return False
    left, top, right, bottom = target.box
    # On a small lid, compressing the outline down to corner points can
    # shift the fitted hub enough to miss its central groove. Retry the
    # full contour only on weak generic detections in navigation mode.
    dense = target.clear_kind == 'blocked'
    if dense:
        if not (target.cls == 'object' and 0. < target.score < .5
                and 32 <= right - left < 60 and 12 <= bottom - top < 20):
            return False
    elif target.clear_kind != 'bypass' or right - left < 60 or bottom - top < 20:
        return False
    occluders = [other.box for other in obstacles if other is not target]
    occluders.extend(actor.box for actor in projected_actors(image))
    occluders.extend(image.carla_parked_boxes)
    occluders.extend(image.carla_parked_motorcycles)
    return _matches_cover(image, target.box, camera, square=False, circular=True,
                          close_occluders=occluders, dense=dense)


def _bronze_insert(image, target, camera, overlaps):
    # Town01 also has a large pale plate with a thin rust-coloured metal rim.
    # Require a tagged simulator exposure, independent of the RGB appearance.
    from .carla_camera import _CarlaFrame
    from .carla_path import projected_actors

    if (not isinstance(image, _CarlaFrame) or image.carla_signal is None
            or not target.distance_valid or not np.isfinite(target.box).all()):
        return False
    left, top, right, bottom = map(int, target.box)
    width, height = right-left, bottom-top
    if (left <= 0 or top <= camera.horizon_v() or right >= image.shape[1]-1
            or bottom >= image.shape[0]-1 or width < 60 or height < 20):
        return False
    actors = [actor.box for actor in projected_actors(image)]
    if any(x1 < right and x2 > left and y1 < bottom and y2 > top
           for x1, y1, x2, y2 in (*actors, *image.carla_parked_boxes, *image.carla_parked_motorcycles)):
        return False
    # A second, weak box sometimes covers the same plate. Only tolerate an
    # unmeasured generic detection spanning most of it. Never change that box.
    if overlaps:
        other = overlaps[0]
        if (len(overlaps) > 1 or other.cls != 'object' or other.distance_valid or other.clear_kind
                or not .5 <= target.score <= 1. or not 0. < other.score <= .15
                or other.detection_source != 'detector' or other.classification_source != 'detector'
                or other.original_cls not in ('', 'object') or other.observation_age_s != 0.
                or other.wiper_contact_occluded or other.wiper_overlap != 0.):
            return False
        x1, y1, x2, y2 = other.box
        if not (left-2 <= x1 and x2 <= right+2 and top-3 <= y1 and y2 <= bottom+2
                and x2-x1 >= .75*width and y2-y1 >= .80*height):
            return False

    # The plate is almost as bright as the asphalt. Locate it by colour, then
    # verify its footprint and sample the plate, rim and pavement in metres.
    x, y = max(0, left-width//3), max(0, top-height//2)
    crop = image[y:bottom+height//2, x:right+width//3]
    blue, green, red = cv2.split(crop.astype(np.int16))
    warm = np.uint8((red-blue >= 8) & (red-green >= -2))
    mask = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return False
    contour = max(contours, key=cv2.contourArea)
    a, b, w, h = cv2.boundingRect(contour)
    overlap_w = max(0, min(right, x+a+w)-max(left, x+a))
    overlap_h = max(0, min(bottom, y+b+h)-max(top, y+b))
    if len(contour) < 5 or overlap_w*overlap_h < .70*max(w*h, width*height):
        return False
    ground = np.column_stack(camera.image_to_ground(*(contour[:, 0]+(x, y)).T)).astype(np.float32)
    if not np.isfinite(ground).all():
        return False
    (cx, cy), (small, large), _ = cv2.fitEllipse(ground)
    if (not 1.40 <= small <= 1.72 or not small <= large <= 1.98 or small < .75*large
            or not .92 <= 4*cv2.contourArea(ground)/(np.pi*small*large) <= 1.02):
        return False
    radius = np.arange(43)[:, None] * .025
    angles = np.arange(48) * np.pi / 24
    u, v = camera.ground_to_image(cx+radius*np.cos(angles), cy+radius*np.sin(angles))
    # The near rim and road can project outside the detector crop. Only the
    # actual frame edge is missing evidence. Keep the zero border there.
    points = np.column_stack([u, v]).reshape(-1, len(angles), 2).astype(np.float32)
    rings = cv2.remap(image, points, None, cv2.INTER_LINEAR).astype(np.int16)
    blue, green, red = cv2.split(rings)
    plate, rim, road = green[:22], green[25:35].min(axis=0), green[39:]
    rust = (red-green)[25:35].max(axis=0)
    colour = (red-blue)[:22]
    return (plate.min() >= 110 and plate.max() <= 180 and 135 <= np.median(plate) <= 155
            and 12 <= np.median(colour) <= 24 and np.median(colour[:8]) >= 10
            and np.count_nonzero(colour < 3) <= 2
            and np.std(plate) >= 3 and np.median((green-blue)[14:22]) >= 9
            and np.median(rim) <= 122 and np.count_nonzero(rim < 95) >= 6
            and np.median(rust) >= 12 and np.count_nonzero(rust >= 23) >= 5
            and 120 <= np.median(road) <= 145 and road.min() >= 100 and road.max() <= 170
            and abs(np.median((red-blue)[39:])) <= 5)


def review_road_covers(image, obstacles, camera, *, local_lane=False):
    if camera is None:
        return
    for target in obstacles:
        square = target.clear_kind == 'blocked' or (local_lane and not target.clear_kind)
        circular = not local_lane and target.clear_kind in ('blocked', 'bypass')
        if target.cls not in ('object', 'rock') or not (square or circular) or target.detection_source != 'detector':
            continue
        if target.classification_source != 'detector' or target.original_cls not in ('', target.cls):
            continue
        if target.observation_age_s != 0. or target.wiper_contact_occluded or target.wiper_overlap != 0.:
            continue
        left, top, right, bottom = target.box
        overlaps = [other for other in obstacles if other is not target
                    and other.box[0] < right and other.box[2] > left
                    and other.box[1] < bottom and other.box[3] > top] if circular else []
        if target.cls == 'rock':
            # The double-ring insert can briefly change labels in a turn. A
            # weak rock needs both the full contour and the occlusion-checked
            # close view on the same tagged navigation frame.
            matched = (circular and target.clear_kind == 'bypass' and 0. < target.score < .5
                       and not overlaps and _near_circular_insert(image, target, camera, obstacles)
                       and _matches_cover(image, target.box, camera, square=False, circular=True))
        else:
            matched = (_matches_cover(image, target.box, camera, square=square, circular=circular and not overlaps)
                       or (circular and not overlaps and _near_circular_insert(image, target, camera, obstacles))
                       or (circular and _bronze_insert(image, target, camera, overlaps)))
        if matched:
            if not local_lane:
                target.pass_side, target.pass_width_m = '', np.nan
            target.clear_kind = 'low'
            target.clear_note = '疑似路面井盖'
            target.carla_road_cover = True


def flat_scrap(image, target):
    """Recheck only weak simulated rock labels on thin, slanted white scraps."""
    from .perception.hazards import simulator_paper
    tagged = target.cls == "object" and target.score < .9
    if ((not tagged and (target.cls != "rock" or target.score >= .33)) or target.detection_source != "detector"
            or target.classification_source != "detector" or target.original_cls not in ("", target.cls)
            or target.observation_age_s or target.wiper_overlap or target.wiper_contact_occluded
            or (not tagged and not simulator_paper(image, target.box, "object", target.score))):
        return False
    x, y, r, b = map(round, target.box)
    if not (16 <= r-x <= (44 if tagged else 31) and 7 <= b-y <= (29 if tagged else 13)
            and x >= 4 and r <= image.shape[1]-4 and 300 <= y < b <= 440):
        return False
    patch = image[y-3:b+4, x-4:r+4]
    dark = patch.min(axis=2)
    # Single dark speckles are common in the asphalt texture. A
    # connected dark edge or a shadow still disqualifies this patch.
    shadow = cv2.boxFilter((dark < 65).astype(np.uint8), -1, (3, 3), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    if tagged:
        # The printed corner of the white road decal is visible up close.
        # Do not lower the rock threshold or accept a generic white blob.
        blue = (patch[:,:,0].astype(np.int16)-patch[:,:,2] > 35) & (dark > 115)
        rows, cols = np.nonzero(blue)
        if not (7 <= len(rows) <= .06*dark.size and np.mean(rows) < .36*len(patch)
                and .22*patch.shape[1] < np.mean(cols) < .54*patch.shape[1]
                and np.ptp(cols) <= .35*patch.shape[1] and np.ptp(rows) <= .32*len(patch)):
            return False
    if shadow.max() >= (4 if tagged else 2) or np.mean(dark < 80) > (.04 if tagged else .02):
        return False
    white = ((dark >= 170) & (patch.max(axis=2)-dark <= 45)).astype(np.uint8)
    if tagged:
        white[blue] = 1
    contours = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return False
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    (cx, cy), dims, angle = cv2.minAreaRect(hull)
    a, c = sorted(dims)
    return bool(.78*(r-x) <= c <= 1.15*(r-x) and .22*c <= a <= (.46 if tagged else .42)*c
                and 10. <= min(angle, 90.-angle) <= 30.
                and abs(cx-patch.shape[1]/2) <= 3 and abs(cy-patch.shape[0]/2) <= 3
                and .43 <= white.sum()/(a*c) <= .92)
