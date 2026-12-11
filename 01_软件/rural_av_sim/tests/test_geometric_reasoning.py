import numpy as np
import pytest

from ruralav.planning.geometric_reasoning import endpoint_alignment_cost, validated_candidate_score
from ruralav.planning.road_guidance import VisibleRoadGuidance
from test_road_guidance import scene, warm, assert_supported_polygon


def test_endpoint_relation_requires_valid_overlap():
    x = np.linspace(5., 25., 101)
    a = np.c_[x, .01*x*x]
    assert endpoint_alignment_cost(a, None) == 0.
    assert endpoint_alignment_cost(a, a[::-1]) == 0.
    assert endpoint_alignment_cost(a, a+[30., 0.]) == 0.
    assert endpoint_alignment_cost(a, a+[0., 2.]) == pytest.approx(0.)
    assert endpoint_alignment_cost(a, np.c_[x, -.01*x*x]) > 0.


def test_unvalidated_extent_cannot_inflate_candidate_score():
    long = np.c_[np.linspace(5., 15., 51), np.zeros(51)]
    short = long[:16]
    assert validated_candidate_score(10., 10., short, None) < validated_candidate_score(6., 6., long[:31], None)


@pytest.mark.parametrize('sign', [-1., 0., 1.])
def test_experimental_output_retains_full_width_and_current_support(sign):
    cfg, camera, road = scene(sign)
    cfg['road_guidance']['topology_reasoning'] = True
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    assert result.valid
    n = len(result.center_ground)
    widths = np.linalg.norm(result.polygon_ground[:n]-result.polygon_ground[n:][::-1], axis=1)
    assert widths == pytest.approx(2.3)
    assert_supported_polygon(result, road.support_mask)
