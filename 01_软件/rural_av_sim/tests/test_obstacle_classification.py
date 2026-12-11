"""Competing labels must not create duplicate objects or erase new evidence."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.classification import ClassConsensus, distinct_detections
from ruralav.types import Obstacle


NAMES = {0:"car", 1:"truck", 2:"bus", 3:"person", 4:"bicycle", 5:"motorcycle", 6:"cow", 7:"horse"}


def ob(name="bus", score=.65, box=(20.,20.,100.,90.), tid=1):
    return Obstacle(tid,name,score,box)


def test_duplicate_competing_vehicle_cycle_and_animal_labels_use_current_best_score():
    rows = np.array([[10,10,90,90,.8,5], [10,10,90,90,.3,0],
                     [120,10,200,90,.7,6], [120,10,200,90,.4,7]],np.float32)
    result = distinct_detections(rows,NAMES)
    assert list(result[:,5]) == [5,6]
    assert list(result[:,4]) == pytest.approx([.8,.7])


def test_person_and_cycle_remain_distinct_even_with_identical_boxes():
    rows = np.array([[10,10,90,90,.8,3], [10,10,90,90,.7,5]],np.float32)
    assert len(distinct_detections(rows,NAMES))==2


def test_adjacent_overlapping_people_and_cows_remain_separate():
    rows=np.array([[10,10,90,90,.8,3],[60,10,140,90,.7,3],
                   [200,10,280,90,.8,6],[250,10,330,90,.7,6]],np.float32)
    assert len(distinct_detections(rows,NAMES))==4


def test_invalid_boxes_cannot_poison_overlap_or_association():
    rows=np.array([[10,10,90,90,.8,0],[10,10,np.nan,90,.9,0],[20,20,10,90,.6,1]],np.float32)
    result=distinct_detections(rows,NAMES)
    assert len(result)==1 and np.isfinite(result).all()


def test_isolated_weak_sibling_label_flicker_keeps_recent_supported_class():
    review=ClassConsensus(load_config())
    for i in range(3):review.update([ob()],i/16)
    original=ob("truck",.2)
    current=review.update([original],3/16)[0]
    assert current.cls=="bus" and current.original_cls=="truck"
    assert current.classification_source=="temporal_consensus"
    assert current.box==original.box and current.score==.2
    assert original.cls=="truck"


def test_clear_current_evidence_immediately_changes_class_and_clears_old_votes():
    # v0.34.0: with the track class hold off (hold_frames 0) this is the v0.33.0 behaviour.
    cfg=load_config(); cfg["obstacles"]["classification"]["hold_frames"]=0
    review=ClassConsensus(cfg)
    for i in range(3):review.update([ob()],i/16)
    assert review.update([ob("truck",.9)],3/16)[0].cls=="truck"
    assert review.update([ob("truck",.3)],4/16)[0].cls=="truck"
    # With the shipped hold the votes are cleared all the same, but the shown class changes on the third truck.
    review=ClassConsensus(load_config())
    for i in range(3):review.update([ob()],i/16)
    assert [review.update([ob("truck",.9)],(3+k)/16)[0].cls for k in range(3)]==["bus","bus","truck"]


def test_people_cannot_be_relabelled_as_vehicle_by_recycled_track_history():
    review=ClassConsensus(load_config())
    for i in range(3):review.update([ob()],i/16)
    person=ob("person",.2)
    assert review.update([person],3/16)[0] is person


@pytest.mark.parametrize("name",["cow","horse","sheep","dog","person","car","bus","truck","bicycle","motorcycle"])
def test_current_consistent_class_is_never_removed(name):
    review=ClassConsensus(load_config())
    target=ob(name,.24)
    for i in range(12):
        result=review.update([target],i/16)
        assert len(result)==1 and result[0] is target


@pytest.mark.parametrize("kind",["time_jump","new_position","no_detection"])
def test_stale_or_discontinuous_track_cannot_inherit_a_label(kind):
    review=ClassConsensus(load_config())
    for i in range(3):review.update([ob()],i/16)
    if kind=="no_detection":review.update([],3/16)
    target=ob("truck",.2,box=(300.,20.,380.,90.) if kind=="new_position" else (20.,20.,100.,90.))
    result=review.update([target],2. if kind in ("time_jump","no_detection") else 4/16)
    assert result[0] is target


def test_disabled_classification_and_flow_boxes_add_no_votes():
    review=ClassConsensus(load_config(overrides={"obstacles":{"classification":{"enabled":False}}}))
    target=ob("truck",.2)
    assert review.update([target],0.)[0] is target and not review.history


def test_one_missing_observation_keeps_bounded_evidence_without_creating_a_box():
    review=ClassConsensus(load_config())
    for i in range(3):review.update([ob()],i/16)
    last=review.history[1][0]
    assert review.update([],3/16)==[]
    assert review.history[1][0]==last
    target=ob("truck",.2)
    assert review.update([target],4/16)[0].cls=="bus"
    assert review.update([],1.)==[] and not review.history
    review=ClassConsensus(load_config())
    target.detection_source="optical_flow"
    assert review.update([target],0.)[0] is target and not review.history
