"""Overlapping contour fits must keep each verge's geometry and coverage independent."""
import numpy as np

from ruralav.geometry.camera import CameraModel
from ruralav.perception import preview_verge


def test_neighboring_windows_share_projections_but_keep_both_edges(monkeypatch):
    # A four metre road with two straight, symmetric edges. The projected
    # samples of either edge should land on the middle of the same road.
    camera = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)
    v, u = np.ogrid[:480, :640]
    paved = ((np.abs(u-320.) <= (v-240.)*2/1.35) & (v >= 251)).astype(np.uint8)
    cfg = {'reference_path': {'mode': 'center'}}
    original = CameraModel.image_to_ground
    projected = []

    def observe(self, x, y):
        projected.append(len(x))
        return original(self, x, y)

    monkeypatch.setattr(CameraModel, 'image_to_ground', observe)
    candidates = preview_verge._candidates(paved, paved, camera, 4., cfg)
    assert [item['edge_is_left'] for item in candidates] == [True]*5 + [False]*5
    for item in candidates:
        assert item['reference'].shape == (96, 2)
        assert np.max(np.abs(item['reference'][:, 1])) < .1
    # Seven overlapping fits per side pass the pixel-residual check. Each
    # must still contribute its 160 smoothed samples, grouped by contour.
    assert sum(projected) >= 14*160
    assert max(projected) >= 7*160


def test_batched_sides_choose_the_inward_normal_for_each_edge():
    camera = CameraModel(100, 100, 30., 30., 50., 50., 0., 0., 1., True)
    v, u = np.ogrid[:100, :100]
    paved = (np.abs(u-50.) <= 2.*(v-50.)).astype(np.uint8)
    x = np.array([1.25, 1.5, 2., 3., 5.])
    edge = np.stack([np.column_stack((x, np.full_like(x, side))) for side in (-2., 2.)])
    normal = np.zeros_like(edge)
    normal[..., 1] = 1.
    inward, inside, outside = preview_verge._pavement_sides(edge, normal, paved, camera)
    np.testing.assert_array_equal(inward, np.stack([normal[0], -normal[1]]))
    assert inside.all() and not outside.any()
