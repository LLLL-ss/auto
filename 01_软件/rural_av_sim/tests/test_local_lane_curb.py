"""Camera-only two-way street with a dashed yellow divider and raised curbs."""
import numpy as np
import pytest

from ruralav.perception.local_lane import LaneCamera


def street(offset=.08, slope=0., width=4., dashes=((2.5, 5.6), (10.8, 14.)),
           paint=(55, 230, 248), right_end=20., left_end=20., shadow=False):
    image = np.full((480, 640, 3), (186, 192, 201), np.uint8)
    v, u = np.mgrid[260:426, :640]
    distance = 1.35 * 268.511 / (v - 240.)
    right = (u - 320.) * distance / 268.511 - offset - slope * distance
    road = image[260:426]
    for start, end in dashes:
        road[(np.abs(right+width/2) < .065) & (distance >= start) & (distance <= end)] = paint
    sidewalk = (165, 172, 181)
    left = (right < -1.5*width) & (distance < left_end)
    road[left] = sidewalk
    road[left & (right > -1.5*width-.45)] = (61, 69, 76)
    curb = (right > width/2) & (distance < right_end)
    road[curb] = sidewalk
    road[curb & ((right < width/2+.35) | shadow)] = (147, 156, 165)
    return image


@pytest.mark.parametrize('offset,slope', [(.08, 0.), (-.18, .015), (.18, -.022)])
def test_measured_curb_and_dash_midpoint_sets_preview(offset, slope):
    lane = LaneCamera().estimate(street(offset, slope))
    assert lane.valid and lane.center(7.) == pytest.approx(offset+7*slope, abs=.06)


@pytest.mark.parametrize('dashes', [((5.25, 8.5),), ((4.25, 8.),), ((2.25, 4.25), (9.25, 12.75))])
def test_dash_can_be_between_near_and_far_gaps_with_both_curbs_visible(dashes):
    lane = LaneCamera().estimate(street(dashes=dashes))
    assert lane.valid and lane.center(7.) == pytest.approx(.08, abs=.06)


@pytest.mark.parametrize('missing', [dict(dashes=()), dict(dashes=((4., 4.75),)),
                                     dict(paint=(235, 235, 235)), dict(right_end=0.), dict(left_end=0.),
                                     dict(right_end=9.), dict(left_end=11.), dict(width=4.8),
                                     dict(shadow=True)])
def test_curb_cannot_replace_missing_paint_or_bridge_a_side_opening(missing):
    camera = LaneCamera()
    assert not camera.estimate(street(**missing)).valid


def test_conflicting_paint_through_the_car_blocks_curb_fitting():
    image = street()
    image[260:426, 317:324] = 240
    assert not LaneCamera().estimate(image).valid


def test_guardrail_beyond_curb_cannot_replace_missing_evidence_at_a_side_opening():
    image = street(offset=-.1, left_end=0., dashes=((2.25, 5.25), (10., 13.5)))
    v, u = np.mgrid[260:426, :640]
    distance = 268.511 * 1.35 / (v-240.)
    right = (u-320.) * distance / 268.511
    image[260:426][(distance >= 7.) & (distance <= 9.5) & (abs(right-2.2) < .065)] = 245
    assert not LaneCamera().estimate(image).valid
