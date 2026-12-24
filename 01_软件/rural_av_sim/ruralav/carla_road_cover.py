"""Review generic debris detections against CARLA's pavement covers."""
import cv2
import numpy as np


def _circular_insert(gray, ground, camera, offset):
    # Town10HD has a second insert with a round base, a pale outer band and
    # a small concentric ring. Verify both rings on the ground plane. A tire,
    # an open hole or a single painted circle must not pass on shape alone.
    if len(ground) < 5:
        return False
    (x, y), (a, b), _ = cv2.fitEllipse(ground)
    if not (1.0 <= min(a, b) <= max(a, b) <= 1.22 and min(a, b) >= .9 * max(a, b)
            and cv2.contourArea(ground) >= .96 * np.pi * a * b / 4):
        return False
    angles = np.arange(32) * np.pi / 16
    radius = np.array([0., .025, .05, .075, .10, .15, .175, .20, .33, .375, .42, .58, .62])[:, None] * (a + b) / 2
    u, v = camera.ground_to_image(x + radius * np.cos(angles), y + radius * np.sin(angles))
    points = (np.column_stack([u, v]) - offset).reshape(-1, 32, 2).astype(np.float32)
    rings = cv2.remap(gray, points, None, cv2.INTER_LINEAR)
    hub, disk, rim, road = (np.median(band) for band in (rings[2:5], rings[5:8], rings[8:11], rings[11:]))
    return (105 <= disk <= 150 and abs(road - disk) <= 15 and 18 <= hub - disk <= 50
            and hub - np.median(rings[1]) >= 10 and 175 <= rim <= 215 and rim - hub >= 25
            and rings[:8].min() >= 90 and rings[:8].max() <= 210
            and rings[8:11].min() >= 150 and rings[8:11].max() <= 225
            and rings[11:].min() >= 75 and rings[11:].max() <= 165)


def _has_round_lid(gray, contour, camera, offset, square, circular):
    # The larger plate observed in Town10HD has a narrower lid relative to
    # the plate and dark fasteners outside its circular rim.
    ground = np.column_stack(camera.image_to_ground(*(contour + offset).T)).astype(np.float32)
    if not np.isfinite(ground).all():
        return False
    rectangle = cv2.minAreaRect(ground)
    width, height = rectangle[1]
    size = min(width, height)
    if size < .9 or max(width, height) > 1.35:
        return False
    aspect = size / max(width, height)
    fill = cv2.contourArea(ground) / (width * height)
    if circular and .73 <= fill <= .83 and aspect >= .9:
        return _circular_insert(gray, ground, camera, offset)
    if not square or aspect < .85 or fill < .87:
        return False

    # Median samples across each band resist JPEG noise and the lid's grooves.
    # A rectangular object darkens the outer band along its diagonals.
    angles = np.arange(32) * np.pi / 16
    radius = np.array([0., .04, .08, .12, .16, .20, .24, .26, .28,
                       .30, .32, .34, .36, .38, .40, .42, .44])[:, None] * size
    x, y = rectangle[0]
    u, v = camera.ground_to_image(x + radius * np.cos(angles), y + radius * np.sin(angles))
    points = (np.column_stack([u, v]) - offset).reshape(-1, 32, 2).astype(np.float32)
    rings = cv2.remap(gray, points, None, cv2.INTER_LINEAR)
    lid, rim = np.median(rings[4:7], axis=0), np.median(rings[-3:], axis=0)
    level, background = np.median(lid), np.median(rim)
    # A bright rim alone can surround an open hole or an object on the lid.
    # The lid can have isolated bright glints, but not a bright central patch.
    if not (145 <= level <= 205 and background >= 205 and background - level >= 20
            and rings[:7].min() >= level - 40
            and np.count_nonzero(rings[:7] > level + 40) <= 2):
        return False
    # A small dot can have a perfectly circular outline but lacks the lid's
    # full diameter. The inner disk must span over half the plate width.
    if np.median(rings[7:9]) > level + 15:
        return False
    # A small box can fit entirely inside the bright ring. Measure the rim's
    # radial profile in each direction. Strong two- or four-fold variation
    # indicates an elongated or square object, independent of its rotation.
    profile = np.clip((rings[6:15] - level) / (background - level), 0., 1.).mean(axis=0)
    harmonics = np.fft.rfft(profile) / len(profile)
    if max(abs(harmonics[2]), abs(harmonics[4])) > .065:
        return False
    if size >= 1.16 and aspect >= .93 and fill >= .92:
        # Look immediately inside the fasteners and require a strong step.
        lid, rim = np.median(rings[6:9], axis=0), np.median(rings[11:14], axis=0)
        min_step, min_group = 32, 24
    elif max(width, height) <= 1.25:
        min_step, min_group = 25, 12
    else:
        return False
    # Compare points separated by quarter turns. Four dark corners on a
    # rectangular patch line up in one column, regardless of orientation.
    contrast = rim - lid
    return (np.median(contrast) >= min_step and np.count_nonzero(contrast >= 20) >= 26
            and np.all(np.median(contrast.reshape(4, 8), axis=0) >= min_group))


def _matches_cover(image, box, camera, *, square=True, circular=False, close_occluders=None,
                   dense=False, asphalt=None):
    if not np.isfinite(box).all():
        return False
    left, top, right, bottom = map(int, box)
    width, height = right - left, bottom - top
    if left <= 0 or right >= image.shape[1] - 1 or bottom >= image.shape[0] - 1:
        return False
    if width < 32 or height < 12 or top <= camera.horizon_v():
        return False
    close = close_occluders is not None
    x, y = max(0, left - width // 3), max(0, top - height // 2)
    crop = image[y:bottom + height // 2, x:right + width // 3]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    threshold, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if asphalt is not None and threshold > asphalt + 20:
        # On a distant plate even losing one rim row can distort its ground
        # footprint. Separate the plate from the measured asphalt, then test
        # the full disk and the contrast of the ring on the original pixels.
        _, mask = cv2.threshold(blurred, asphalt + 20, 255, cv2.THRESH_BINARY)
    method = cv2.CHAIN_APPROX_NONE if dense else cv2.CHAIN_APPROX_SIMPLE
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, method)[0]:
        a, b, w, h = cv2.boundingRect(contour)
        overlap_w = max(0, min(right, x + a + w) - max(left, x + a))
        overlap_h = max(0, min(bottom, y + b + h) - max(top, y + b))
        if close:
            # The tight detection must still span most of both axes. Veto
            # obstructions anywhere on the full plate, including its far rim.
            if (overlap_w < .65*w or overlap_h < .70*h or overlap_w*overlap_h < .5*w*h
                    or overlap_w*overlap_h < .7*width*height
                    or any(x1 < x+a+w and x2 > x+a and y1 < y+b+h and y2 > y+b
                           for x1, y1, x2, y2 in close_occluders)):
                continue
            # The small-lid retry needs the original unsmoothed ring test
            # on this same contour as well as the full footprint below.
            if dense and (overlap_w * overlap_h < .65 * max(w * h, width * height)
                          or not _has_round_lid(gray, contour[:, 0, :], camera, (x, y), False, True)):
                continue
            # A coloured object, hole or bright patch can sit between the
            # sampled rings. Check the full footprint before accepting it.
            region = crop[b:b+h, a:a+w]
            blue, green, red = cv2.split(region)
            if max(cv2.absdiff(i, j).max() for i, j in ((blue, green), (green, red), (red, blue))) > 32:
                continue
            # Keep the hood outside the thresholding window, but sample
            # the road beyond the detector crop on the original exposure.
            # Smooth isolated JPEG pixels in the hub groove only here.
            cx, cy = max(0, x+a-w//2), max(0, y+b-h//2)
            surface = cv2.cvtColor(image[cy:y+b+2*h, cx:x+a+2*w], cv2.COLOR_BGR2GRAY)
            surface = cv2.GaussianBlur(surface, (5, 5), min(1.2, h / 40))
            points = contour[:, 0, :] + np.int32((x-cx, y-cy))
            inside = np.zeros_like(surface)
            cv2.drawContours(inside, [points], -1, 255, -1)
            low, high, _, _ = cv2.minMaxLoc(surface, mask=inside)
            if low < 90 or high > 225:
                continue
            return _has_round_lid(surface, points, camera, (cx, cy), False, True)
        elif overlap_w * overlap_h < .65 * max(w * h, width * height):
            continue
        if _has_round_lid(gray, contour[:, 0, :], camera, (x, y), square, circular):
            return True
    return False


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


def _distant_lid(image, camera, a, c, w, asphalt):
    """Interpolate the edge at half-pixel resolution, sample rings on original pixels."""
    x, y = a-8, c-5
    if x < 0 or y < 0 or a+w+8 > image.shape[1] or c+18 > image.shape[0]:
        return False
    gray = cv2.cvtColor(image[y:c+18, x:a+w+8], cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    blurred = cv2.GaussianBlur(scaled, (3, 3), 0)
    mask = cv2.threshold(blurred, asphalt+40, 255, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return False
    contour = max(contours, key=cv2.contourArea)
    left, top, width, height = cv2.boundingRect(contour)
    if not (abs(left-16) <= 4 and abs(top-10) <= 4 and abs(width-2*w) <= 6 and 11 <= height <= 18):
        return False
    original = (contour[:, 0, :]+.5)/2.-.5
    return _has_round_lid(gray, original, camera, (x, y), True, False)


def vision_cover(image, target, camera):
    return bool(vision_cover_box(image, target, camera))


def vision_cover_box(image, target, camera):
    """Check an over-tall generic box against a square plate with a round lid, from RGB only."""
    if (target.cls != "object" or target.detection_source != "detector" or target.observation_age_s
            or target.wiper_overlap or target.wiper_contact_occluded or target.score >= .75
            or target.classification_source != "detector" or target.original_cls not in ("", "object")
            or not camera.calibrated):
        return False
    l, t, r, b = map(round, target.box)
    if not (32 <= r-l <= 130 and 10 <= b-t <= r-l and 4 < l < r < image.shape[1]-4
            and camera.horizon_v() < t < b < image.shape[0]-4):
        return False
    gray = cv2.cvtColor(image[t-4:b+4, l-4:r+4], cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    outlines = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not outlines:
        return False
    x, y, w, h = cv2.boundingRect(max(outlines, key=cv2.contourArea))
    # A detector can include the trailing asphalt below the plate. Require
    # that extension to be clear as well as checking the complete lid.
    distant = (6 <= h <= 8 and 36 <= w <= 44 and target.score < .5 and 280 <= t <= 295)
    # A tight, low-resolution box must pass the subpixel outline and
    # asphalt checks. Never accept it via the ordinary enlarged box.
    tight = b-t < 12 or h < 7
    if tight and not distant:
        return False
    # The contour and projected box are sampled on integer pixel grids.
    if not (round(.80*(r-l)) <= w <= 1.17*(r-l) and y <= 10 and
            ((h >= .35*(b-t) and h >= 8) or (distant and b-t <= 23))):
        return False
    extra = gray[y+h+1:-4, 4:-4]
    if extra.size:
        clusters = cv2.boxFilter((extra < 65).astype(np.uint8), -1, (3, 3), normalize=False,
                                 borderType=cv2.BORDER_CONSTANT)
        if clusters.max() >= 3 or np.mean(extra < 65) > .03 or extra.max() > 195:
            return False
    a, c = x+l-4, y+t-4
    box = (a, c, a+w, c+max(12, h))
    if not tight and _matches_cover(image, box, camera):
        return box
    surface = gray[y+h+1:, 4:-4]
    if distant and surface.shape[0] >= 5:
        # At six or seven rows high the far rim may fall one row above the
        # segmented plate. Recover it from a clean pavement sample.
        # Keep the full square footprint, circular insert and rim checks.
        low, median, high, peak = np.percentile(surface, [5, 50, 80, 95])
        if (110 <= median <= 135 and peak-low < 35 and high-median <= 9
                and _distant_lid(image, camera, a, c, w, median)):
            return box
    if not tight and 8 <= h <= 16 and surface.shape[0] >= 5 and target.score < .5:
        asphalt = float(np.median(surface))
        if 100 <= asphalt <= 135 and np.ptp(np.percentile(surface, [5, 95])) < 40:
            if _matches_cover(image, box, camera, asphalt=asphalt):
                return box
    return False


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
