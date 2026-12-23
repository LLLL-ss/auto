"""Only current high-confidence semantic evidence can verify an uncertain patch."""
import numpy as np
import pytest

from ruralav.pipeline import _review_near_pavement


@pytest.mark.parametrize("shape", [(480, 640), (240, 320)])
@pytest.mark.parametrize("defect", ["", "strong", "missing", "edge", "wide", "nan", "conflict", "rim", "size"])
def test_review_requires_a_small_interior_disagreement(shape, defect):
    h, w = shape
    road = np.full(shape, .91, np.float32)
    y, x = int(.80*h), w//2
    patch = np.s_[y:y+h//40, x:x+w//60]
    road[patch] = .38
    other = np.ones_like(road)
    if defect == "strong":
        road[y, x] = .12
    elif defect == "missing":
        other = None
    elif defect == "edge":
        road[y:int(.87*h), x] = .4
    elif defect == "wide":
        road[y, x:x+w//10] = .42
    elif defect == "nan":
        other[y, x] = np.nan
    elif defect == "conflict":
        other[y, x] = .75
    elif defect == "rim":
        other[y-1, x] = .1
    elif defect == "size":
        other = other[::2]
    before = road.copy()
    calls = []
    result = _review_near_pavement(road, lambda: calls.append(True) or other)
    assert len(calls) == int(defect not in ("strong", "wide", "edge"))
    np.testing.assert_array_equal(road, before)
    if not defect:
        before[patch] = 1.
    np.testing.assert_array_equal(result, before)
