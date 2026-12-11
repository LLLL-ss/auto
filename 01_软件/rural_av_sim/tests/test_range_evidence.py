"""Measurement provenance in the overlay/CSV must match the observation that won fusion."""
import csv
import math

import numpy as np
import pytest

from ruralav.export import ObstacleCSV
from ruralav.perception.ranging import _Estimate
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput
from test_range_consistency import ranger


def car(ident=1, **kw):
    return Obstacle(ident, 'car', .95, (520., 310., 720., 480.), **kw)


def estimate(x, y, sigma, name, target='ground_contact'):
    return _Estimate(np.array([x, y], float), sigma, name, name, name != 'ground_calibrated', target=target)


def feed(r, o, t, g=None, d=None, h=None, cropped=''):
    r._consistent(o, [o], t, g, d, h, '', False, cropped, {o.track_id})


def test_rejected_ground_cannot_supply_depth_bearing_or_measured_label():
    r, _ = ranger(); o = car()
    g, d = estimate(53, 12, 25, 'ground_calibrated'), estimate(20, -3, 1, 'metric3d')
    feed(r, o, 0., g, d)
    assert o.distance_source == 'metric3d' and o.distance_estimated and o.distance_conflict
    assert o.distance_lateral_m / o.distance_forward_m == pytest.approx(-3/20)
    assert o.distance_observation_m == pytest.approx(d.distance) and '有读数但未采纳' in o.distance_note
    assert '按默认比例' in o.distance_note and '接地点不可用' not in o.distance_note
    assert o.distance_caveat == '方法分歧' and o.distance_display_text == o.distance_text


def test_surface_then_flow_preserves_target_and_never_manufactures_an_observation():
    r, _ = ranger(flow_coast_s=.2); first = car()
    feed(r, first, 0., d=estimate(10, 2, .7, 'metric3d', 'visible_surface'))
    held = car(detection_source='optical_flow'); r.update([held], 1/16)
    assert held.distance_valid and held.distance_target == 'visible_surface'
    assert held.distance_caveat == '历史推算' and math.isnan(held.distance_observation_m)
    r.update([held], 1.)
    assert not held.distance_valid and not held.distance_caveat and math.isnan(held.distance_observation_m)


def test_clipped_update_exposes_filtered_and_current_on_consistent_scales(tmp_path):
    r, _ = ranger(); o = car(); feed(r, o, 0., g=estimate(40, 0, 2, 'ground_calibrated'))
    o = car();feed(r, o, 1/16, g=estimate(20, 0, 1, 'ground_calibrated'))
    assert o.distance_limited and o.distance_estimated and o.distance_m > o.distance_observation_m
    assert o.distance_caveat == '跟踪限幅'
    p=tmp_path/'objects.csv';log=ObstacleCSV(p);log.write(FrameResult(1, .0625, RoadGeometry(), SteeringOutput(), [o]));log.close()
    with p.open(encoding='utf-8-sig') as f: row=next(csv.DictReader(f))
    assert float(row['distance_observation_m']) == pytest.approx(20.)
    assert row['distance_conflict']=='0' and row['distance_limited']=='1' and row['distance_caveat']=='跟踪限幅'


def test_height_ratios_belong_to_the_class_used_to_learn_them():
    r, _ = ranger(ratio_min_samples=2,global_min_samples=3);o=car();feed(r,o,0.,g=estimate(25,0,1,'ground_calibrated'))
    c=r.consistency; st=c.tracks[1];st.height_ratio.extend([.6,.6]);c.height_global['truck']=[.2]*3
    assert c.method_ratio(st,'car','height')==(.6,'track')
    assert c.method_ratio(st,'truck','height')==(.2,'pool')
    assert c.height_ratio(st,'person')==(0.,False)


def test_borrowed_range_does_not_turn_into_a_rider_observation():
    r,_=ranger();bike=Obstacle(2,'motorcycle',.9,(520.,310.,720.,480.)); rider=Obstacle(3,'person',.8,(530.,240.,700.,460.))
    feed(r,bike,0.,d=estimate(12,2,1,'metric3d','visible_surface'))
    r._riders([rider,bike],0.)
    assert rider.distance_borrowed and math.isnan(rider.distance_observation_m) and rider.distance_caveat=='借用骑乘车辆'
    assert r.consistency.tracks[3].target=='visible_surface'
    # The second loan uses the new direction and the donor's real coasting age.
    r.consistency.tracks[2].unit=np.array([1.,0.]);r.consistency.tracks[2].coast=.125
    another=Obstacle(3,'person',.8,rider.box);r._riders([another,bike],.125)
    assert r.consistency.tracks[3].unit.tolist()==[1.,0.] and r.consistency.tracks[3].coast==.125


@pytest.mark.parametrize('valid,status,source,hint', [(False,'partial','height_prior',''),(True,'estimated','height_prior','按类别高度'),(True,'estimated','ground_selfcal','')])
def test_clean_and_unavailable_distances_are_not_given_false_alerts(valid,status,source,hint):
    o=car(distance_m=4. if valid else math.nan,distance_status=status,distance_source=source);assert o.distance_caveat==hint


@pytest.mark.parametrize('pool', [.8, 1.25])
def test_borrowed_depth_stays_monotone_and_continuous_on_both_sides(pool):
    # The default ratio is not always 1: the gate is on *ground* metres.
    prior = 1.1
    r, _ = ranger(depth_ratio_prior=prior, global_min_samples=3, taper_borrowed_depth=True)
    c = r.consistency
    c.depth_global.extend([math.log(pool)] * 3)
    lo = c.ratio_max_range * min(pool, prior)
    hi = lo * math.exp(2 * abs(math.log(pool / prior)))

    def result(raw):
        correction, basis = c.observation_ratio(None, 'car', 'depth', raw)
        return raw * math.exp(-correction), basis

    assert result(.9 * lo)[1] == 'pool'
    assert result(.9 * lo)[0] == pytest.approx(.9 * lo / pool)
    assert result(math.sqrt(lo * hi))[1] == 'pool_tapered'
    assert result(1.1 * hi)[1] == 'prior_far'
    assert result(1.1 * hi)[0] == pytest.approx(1.1 * hi / prior)
    for edge in [lo, hi]:
        assert result(edge * (1 - 1e-8))[0] == pytest.approx(result(edge * (1 + 1e-8))[0], rel=4e-8)
    xs = np.geomspace(.7 * lo, 1.5 * hi, 101)
    assert np.all(np.diff([result(x)[0] for x in xs]) > 0)


def test_far_depth_preserves_own_history_and_leaves_height_pool_alone():
    r, _ = ranger(ratio_min_samples=2, global_min_samples=3)
    c = r.consistency
    c.depth_global.extend([math.log(.8)] * 3)
    c.height_global['car'] = [math.log(1.4)] * 3
    o = car(); feed(r, o, 0., g=estimate(25, 0, 1, 'ground_calibrated'))
    state = c.tracks[1]; state.depth_ratio.extend([math.log(1.2)] * 2)
    assert c.depth_ratio(state, 80.) == (pytest.approx(math.log(1.2)), True)
    assert c.observation_ratio(None, 'car', 'height', 80.) == (pytest.approx(math.log(1.4)), 'pool')
    assert math.exp(c.absolute(state, 'car', None, (80., .12), None)[0]) == pytest.approx(80 / 1.2)


@pytest.mark.parametrize('raw, msg, expected', [(24., '按近期目标比例', 30.),
                                                (45., '按逐步减弱的近期目标比例', 45. / math.sqrt(.8)),
                                                (72., '按默认比例（超出近期样本距离）', 72.)])
def test_depth_observation_and_note_report_same_pool_weight(raw, msg, expected):
    r, _ = ranger(global_min_samples=3, taper_borrowed_depth=True)
    r.consistency.depth_global.extend([math.log(.8)] * 3)
    o = car(); feed(r, o, 0., d=estimate(raw, 0, 1., 'metric3d'))
    assert o.distance_observation_m == pytest.approx(expected)
    assert o.distance_m == pytest.approx(expected)
    assert msg in o.distance_note


@pytest.mark.parametrize('ground', [None, 85.])
def test_default_extrapolation_warns_only_about_accepted_depth_without_changing_it(ground):
    r, _ = ranger(global_min_samples=3); c = r.consistency
    c.depth_global.extend([math.log(.8)] * 3)
    o = car(); g = None if ground is None else estimate(ground, 0, 8., 'ground_calibrated')
    feed(r, o, 0., g=g, d=estimate(68., 0, 2., 'metric3d'))
    assert o.distance_observation_m == pytest.approx(85.) and '属外推' in o.distance_note
    if ground is not None:
        assert '地面接地点、度量深度' in o.distance_note and '未采纳' not in o.distance_note
    other = car(ident=2); feed(r, other, .1, g=estimate(30., 0, 1., 'ground_calibrated'), d=estimate(68., 0, 2., 'metric3d'))
    assert '属外推' not in other.distance_note and other.distance_observation_m == pytest.approx(30.)


def test_taper_is_strictly_opt_in():
    from ruralav.config import ConfigError, validate_range_consistency
    with pytest.raises(ConfigError, match='taper_borrowed_depth'):
        validate_range_consistency({'obstacles': {'distance': {'track_consistency': {'taper_borrowed_depth': 'false'}}}})
