"""Do not discard real or occluded people when revising pole/sign false labels."""
import csv
import math

import numpy as np
import pytest
import torch

from ruralav.config import load_config
from ruralav.perception.person_review import PersonSemanticReview
from ruralav.perception.segmentation import SegFormerRoad
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput


def context(human, fixture):
    result = np.empty((2, 90, 160), np.float32)
    result[0].fill(human)
    result[1].fill(fixture)
    return result


def person(tid=7, box=(600., 200., 630., 280.)):
    return Obstacle(tid, "person", .37, box, ttc_s=2.)


def ambiguous_object(tid=8, box=(600., 200., 630., 300.)):
    return Obstacle(tid, "object", .42, box)


def test_generic_object_with_repeated_human_semantics_is_promoted_to_person():
    review = PersonSemanticReview(load_config())
    ob = ambiguous_object()
    scene = context(.70, .08)
    assert review.update([ob], scene, (1280, 720), 0.)[0].cls == "object"
    result = review.update([ob], scene, (1280, 720), .0625)
    assert result[0].cls == "person"
    assert result[0].original_cls == "object"
    assert result[0].classification_source == "semantic_review"


def test_generic_object_without_human_semantics_is_kept_as_object():
    review = PersonSemanticReview(load_config())
    ob = ambiguous_object()
    result = review.update([ob], context(.08, .60), (1280, 720), 0.)
    assert result[0] is ob and result[0].cls == "object"


def test_decisive_fixture_evidence_revises_label_but_keeps_obstacle_and_original_score():
    review = PersonSemanticReview(load_config())
    original = person()
    result = review.update([original], context(.08, .6), (1280, 720), 0.)
    assert len(result) == 1
    revised = result[0]
    assert revised.cls == "roadside_object" and revised.track_id == original.track_id
    assert revised.score == original.score and revised.box == original.box
    assert revised.original_cls == "person" and revised.classification_source == "semantic_review"
    assert math.isinf(revised.ttc_s)
    assert "杆体/标牌" in revised.classification_note
    # Detector/recovery history must retain its own observations and class.
    assert original.cls == "person" and original.ttc_s == 2.


@pytest.mark.parametrize("score", [.15, .35, .9])
def test_real_person_supported_by_semantics_is_kept_even_without_motion(score):
    review = PersonSemanticReview(load_config())
    ob = person()
    ob.score = score
    for i in range(6):
        result = review.update([ob], context(.65, .1), (1280, 720), i / 16)
        assert result == [ob] and result[0] is ob and ob.cls == "person"


def test_missing_human_evidence_without_positive_fixture_evidence_keeps_occluded_person():
    review = PersonSemanticReview(load_config())
    ob = person()
    for i in range(5):
        assert review.update([ob], context(.04, .05), (1280, 720), i / 16)[0].cls == "person"


def test_a_few_fixture_pixels_do_not_override_a_visible_human():
    review = PersonSemanticReview(load_config())
    scene = context(.02, .01)
    # A narrow sign/pole patch intersects part of an occluded body.
    scene[1, 25:29, 75:76] = .9
    assert review.update([person()], scene, (1280, 720), 0.)[0].cls == "person"


def test_moderate_evidence_needs_two_current_observations_then_human_recovers_immediately():
    review = PersonSemanticReview(load_config())
    ob = person()
    assert review.update([ob], context(.19, .34), (1280, 720), 0.)[0].cls == "person"
    assert review.update([ob], context(.19, .34), (1280, 720), .0625)[0].cls == "roadside_object"
    assert review.update([ob], context(.6, .1), (1280, 720), .125)[0].cls == "person"
    assert review.update([ob], context(.19, .34), (1280, 720), .1875)[0].cls == "person"


def test_time_jump_recycled_id_and_missing_context_cannot_reuse_votes():
    review = PersonSemanticReview(load_config())
    scene = context(.19, .34)
    assert review.update([person()], scene, (1280, 720), 1.)[0].cls == "person"
    assert review.update([person()], scene, (1280, 720), 0.)[0].cls == "person"
    elsewhere = person(box=(200., 200., 240., 280.))
    assert review.update([elsewhere], scene, (1280, 720), .0625)[0].cls == "person"
    assert review.update([elsewhere], None, (1280, 720), .125)[0].cls == "person"
    assert not review.history
    assert review.update([elsewhere], scene, (1280, 720), .1875)[0].cls == "person"
    review.reset()
    assert not review.history and review.last_t is None


def test_short_inconclusive_gap_does_not_extend_old_evidence_or_revise_without_current_support():
    review = PersonSemanticReview(load_config())
    ob = person()
    moderate = context(.19, .34)
    unknown = context(.1, .1)
    assert review.update([ob], moderate, (1280, 720), 0.)[0].cls == "person"
    assert review.update([ob], unknown, (1280, 720), .0625)[0].cls == "person"
    assert review.update([ob], moderate, (1280, 720), .125)[0].cls == "roadside_object"
    assert review.update([ob], unknown, (1280, 720), .1875)[0].cls == "person"
    assert review.update([ob], unknown, (1280, 720), .3125)[0].cls == "person"
    assert review.update([ob], unknown, (1280, 720), .4375)[0].cls == "person"
    assert review.update([ob], moderate, (1280, 720), .5)[0].cls == "person"


def test_other_classes_and_invalid_or_tiny_boxes_are_not_revised():
    review = PersonSemanticReview(load_config())
    obs = [Obstacle(1, "bus", .21, (100., 200., 250., 300.)),
           person(2, (500., 200., 505., 210.)), person(3, (500., math.nan, 530., 280.))]
    result = review.update(obs, context(.01, .9), (1280, 720), 0.)
    assert all(a is b for a, b in zip(obs, result))


def test_disabled_review_does_not_change_labels():
    review = PersonSemanticReview(load_config(overrides={"obstacles": {"person_review": {"enabled": False}}}))
    ob = person()
    assert review.update([ob], context(.01, .9), (1280, 720), 0.) == [ob]


def striped_image(box=(600, 200, 630, 280)):
    image = np.zeros((720, 1280, 3), np.uint8)
    x1, y1, x2, y2 = box
    for i in range(4):
        image[y1+20+i*15:y1+20+(i+1)*15, x1:x2] = (20, 20, 190) if i % 2 == 0 else (200, 200, 200)
    return image


def test_striped_post_shape_needs_corresponding_scene_evidence_and_temporal_confirmation():
    review = PersonSemanticReview(load_config())
    image = striped_image()
    ob = person()
    assert review.striped_post(image, ob.box)
    assert review.update([ob], context(.4, .1), (1280, 720), 0., image)[0].cls == "person"
    assert review.update([ob], context(.4, .1), (1280, 720), .0625, image)[0].cls == "roadside_object"
    # A person wearing stripes is kept with positive human scene evidence.
    assert review.update([ob], context(.7, .1), (1280, 720), .125, image)[0].cls == "person"
    # Stripes alone cannot start or sustain a revision without fixture evidence.
    for i in range(3):
        assert review.update([ob], context(.3, .01), (1280, 720), .1875 + i/16, image)[0].cls == "person"


def test_one_red_patch_or_horizontal_sign_is_not_a_striped_post():
    review = PersonSemanticReview(load_config())
    image = striped_image()
    image[220:280, 600:630] = (20, 20, 190)
    assert not review.striped_post(image, person().box)
    assert not review.striped_post(striped_image(), (590., 220., 650., 250.))


def test_strong_shape_and_scene_evidence_can_correct_a_new_track_without_waiting():
    review = PersonSemanticReview(load_config())
    result = review.update([person()], context(.24, .37), (1280, 720), 0., striped_image())
    assert result[0].cls == "roadside_object" and result[0].original_cls == "person"


def test_semantic_channels_use_this_frames_probabilities_without_another_model_call():
    segmenter = SegFormerRoad.__new__(SegFormerRoad)
    segmenter.human_idx, segmenter.fixture_idx = [1, 2], [3, 4]
    segmenter._scene_probabilities = torch.tensor([.1, .2, .1, .3, .3])[:, None, None].repeat(1, 4, 6)
    first = segmenter.person_context()
    np.testing.assert_allclose(first[:, 0, 0], [.3, .6])
    segmenter._scene_probabilities = torch.tensor([.1, .5, .2, .1, .1])[:, None, None].repeat(1, 4, 6)
    np.testing.assert_allclose(segmenter.person_context()[:, 0, 0], [.7, .2])
    segmenter._scene_probabilities = None
    assert segmenter.person_context() is None


def test_road_and_person_context_share_one_forward_and_consume_the_current_image():
    segmenter = SegFormerRoad.__new__(SegFormerRoad)
    segmenter.half, segmenter.input_size, segmenter.work_size = False, (8, 4), (8, 4)
    segmenter.device = "cpu"
    segmenter._normalization = None
    segmenter.idx, segmenter.human_idx, segmenter.fixture_idx = [0], [1, 2], [3, 4]
    calls = []

    def forward(tensor):
        calls.append(tensor.clone())
        value = tensor.mean()
        return (torch.arange(5).reshape(1, 5, 1, 1).float() * value).repeat(1, 1, 2, 4)

    segmenter.inference = forward
    for value in (20, 180):
        image = np.full((4, 8, 3), value, np.uint8)
        road = segmenter.predict(image)
        evidence = segmenter.person_context()
        p = torch.softmax(forward(calls[-1]), 1)[0]
        calls.pop()  # expected forward above is outside the product operation
        expected = segmenter._to_work(p[0])
        np.testing.assert_array_equal(road, expected)
        np.testing.assert_allclose(evidence, torch.stack((p[1:3].sum(0), p[3:5].sum(0))).numpy())
    assert len(calls) == 2 and not torch.equal(calls[0], calls[1])


def test_csv_preserves_label_revision_evidence(tmp_path):
    from ruralav.export import ObstacleCSV
    review = PersonSemanticReview(load_config())
    revised = review.update([person()], context(.08, .6), (1280, 720), 0.)
    writer = ObstacleCSV(tmp_path / "obstacles.csv")
    writer.write(FrameResult(0, 0., RoadGeometry(), SteeringOutput(), revised))
    writer.close()
    with (tmp_path / "obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["cls"] == "roadside_object" and row["original_cls"] == "person"
    assert row["classification_source"] == "semantic_review"
    assert "杆体/标牌" in row["classification_note"] and row["ttc_s"] == ""


@pytest.mark.parametrize('human_first', [False, True])
def test_human_and_fixture_votes_must_never_confirm_one_another(human_first):
    review = PersonSemanticReview(load_config())
    size = (1280, 720)
    human = (ambiguous_object(7), context(.70, .08))
    fixture = (person(7), context(.19, .34))
    first, second = (human, fixture) if human_first else (fixture, human)
    review.update([first[0]], first[1], size, 0.)
    assert review.update([second[0]], second[1], size, .1)[0] is second[0]
    assert review.update([second[0]], second[1], size, .2)[0].cls == (
        "roadside_object" if human_first else "person")


@pytest.mark.parametrize('invalid', ['nan', 'expired', 'held'])
def test_missing_or_old_human_probabilities_cannot_confirm_a_person(invalid):
    review = PersonSemanticReview(load_config())
    ob = ambiguous_object()
    review.update([ob], context(.7, .05), (1280, 720), 0.)
    if invalid == 'expired':
        ob.observation_age_s = .15
    elif invalid == 'held':
        ob.detection_source = 'tracker'
    scene = context(float('nan') if invalid == 'nan' else .7, .05)
    assert review.update([ob], scene, (1280, 720), .1)[0] is ob
