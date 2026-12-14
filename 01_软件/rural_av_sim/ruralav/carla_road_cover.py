"""Review generic debris detections against CARLA's square pavement cover."""
import cv2
import numpy as np


def _has_round_lid(gray, contour, camera, offset):
    # On the ground the white mounting plate is approximately 1.1 m square.
    ground = np.column_stack(camera.image_to_ground(*(contour + offset).T)).astype(np.float32)
    if not np.isfinite(ground).all():
        return False
    rectangle = cv2.minAreaRect(ground)
    width, height = rectangle[1]
    if not .9 <= min(width, height) <= max(width, height) <= 1.25:
        return False
    if min(width, height) < .85 * max(width, height) or cv2.contourArea(ground) < .87 * width * height:
        return False

    # Sample concentric circles on the road plane. A rectangular shadow or
    # box also darkens the outer ring at its corners.
    angles = np.arange(16) * np.pi / 8
    radius = np.array([[.22], [.42]]) * min(width, height)
    x, y = rectangle[0]
    u, v = camera.ground_to_image(x + radius * np.cos(angles), y + radius * np.sin(angles))
    points = (np.column_stack([u, v]) - offset).reshape(2, 16, 2).astype(np.float32)
    lid, rim = cv2.remap(gray, points, None, cv2.INTER_LINEAR)
    return (145 <= np.median(lid) <= 195 and np.median(rim) >= 205
            and np.count_nonzero(rim.astype(int) - lid >= 20) >= 14)


def _matches_cover(image, box, camera):
    if not np.isfinite(box).all():
        return False
    left, top, right, bottom = map(int, box)
    width, height = right - left, bottom - top
    if left <= 0 or right >= image.shape[1] - 1 or bottom >= image.shape[0] - 1:
        return False
    if width < 32 or height < 12 or top <= camera.horizon_v():
        return False
    x, y = max(0, left - width // 3), max(0, top - height // 2)
    crop = image[y:bottom + height // 2, x:right + width // 3]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a, b, w, h = cv2.boundingRect(contour)
        overlap_w = max(0, min(right, x + a + w) - max(left, x + a))
        overlap_h = max(0, min(bottom, y + b + h) - max(top, y + b))
        if overlap_w * overlap_h < .65 * max(w * h, width * height):
            continue
        if _has_round_lid(gray, contour[:, 0, :], camera, (x, y)):
            return True
    return False


def review_road_covers(image, obstacles, camera, *, local_lane=False):
    if camera is None:
        return
    for target in obstacles:
        eligible = target.clear_kind == 'blocked' or (local_lane and not target.clear_kind)
        if target.cls != 'object' or not eligible or target.detection_source != 'detector':
            continue
        if local_lane and (target.observation_age_s > 0. or target.wiper_contact_occluded or target.wiper_overlap > 0.):
            continue
        if _matches_cover(image, target.box, camera):
            target.clear_kind = 'low'
            target.clear_note = '疑似路面井盖'
            target.carla_road_cover = True
