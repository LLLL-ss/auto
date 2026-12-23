"""Guard against a dark board borrowing colour from the detector padding."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import _warm_print_without_lens


def bordered_face(width=7, height=12, inset=2):
    image = np.full((40, 40, 3), 40, np.uint8)
    image[10:10+height, [10-inset, 9+width+inset]] = (82, 101, 140)
    return image, (10, 10, 10+width, 10+height)


@pytest.mark.parametrize('width,height,inset,color,score', [
    (9, 13, 0, 'yellow', .425), (8, 12, 1, 'red', .32), (7, 12, 2, 'red', .35)])
def test_vertical_edges_with_unlit_centre_cannot_create_stop_vote(width, height, inset, color, score):
    image, box = bordered_face(width, height, inset)
    assert _warm_print_without_lens(image, box, score, color)


@pytest.mark.parametrize('x,y,bgr', [(13, 11, (0, 0, 255)), (13, 16, (0, 190, 255)),
                                      (13, 12, (0, 0, 80)), (13, 16, (245,)*3),
                                      (8, 12, (0, 0, 120)), (18, 17, (205,)*3)])
def test_small_or_dim_lens_vetoes_dark_border_filter(x, y, bgr):
    image, box = bordered_face()
    image[y, x] = bgr
    assert not _warm_print_without_lens(image, box, .33, 'red')


def test_clipped_one_sided_or_confident_heads_are_preserved():
    image, box = bordered_face()
    assert not _warm_print_without_lens(image, box, .6, 'red')
    assert not _warm_print_without_lens(image, box, .31, 'green')
    assert not _warm_print_without_lens(image, box, .31, 'red', 'arrow_up')
    assert not _warm_print_without_lens(image[:, 9:], (1, 10, 8, 22), .31, 'red')
    image[10:14, 8] = 35
    assert not _warm_print_without_lens(image, box, .31, 'red')
