"""Preserve the exact pixels checked along the current preview path."""
import cv2
import numpy as np

from ruralav.geometry.camera import CameraModel
from ruralav.planning.road_preview import RoadPreviewEstimator
from ruralav.types import RoadGeometry


def test_straight_path_scans_only_its_bounds_and_checks_links_between_samples(monkeypatch):
    cam = CameraModel(1920, 1080, 100., 100., 960., 540., 0., 0., 1., True)
    cam.ground_to_image = lambda x, y: (np.asarray(x)*48., np.full(len(x), 540.))
    x = np.arange(2., 35.)
    mask = np.ones((1080, 1920), np.uint8)
    road = RoadGeometry(status='ok', confidence=.9, path_model='polyline',
                        ref_ground=np.column_stack((x, 0.*x)), support_mask=mask)
    est = RoadPreviewEstimator({}, cam)
    sizes = []
    draw = cv2.polylines

    def record(image, *args):
        sizes.append(image.size)
        return draw(image, *args)

    monkeypatch.setattr(cv2, 'polylines', record)
    for t in [0., .1, .2]:
        result = est.update(road, t)
    assert result.valid
    # The 25 tangent samples span x=816..912 in four-pixel steps. A hole
    # between them invalidates the target, even on a fully covered approach.
    mask[540, 817] = 0
    assert est.update(road, .3).status == 'unavailable'
    assert sizes and max(sizes) <= cam.width
