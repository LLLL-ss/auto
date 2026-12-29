"""Consecutive RGB exposures of close-by road hazards on a camera turn."""
import cv2
import numpy as np
import pytest

from test_hazard_detector import _detector


TEXTURE = np.random.default_rng(17).integers(30, 210, (16, 24), dtype=np.uint8)


def exposure(detector, t, observations, *, mask=None):
    image = np.full((360, 640, 3), 110, np.uint8)
    detector.model.rows = []
    for box, texture, score, label in observations:
        x, y, u, v = box
        image[y:v, x:u] = cv2.resize(texture, (u-x, v-y))[:, :, None]
        detector.model.rows.append([*box, score, label])
    return detector.detect(image, t, occlusion_mask=mask)


def confirmed_pair():
    detector = _detector()
    first, = exposure(detector, 0., [((345, 153, 369, 169), TEXTURE, .71, 0)])
    second, = exposure(detector, .125, [((324, 158, 348, 174), TEXTURE, .44, 0)])
    assert first.track_id == second.track_id
    return detector, second.track_id


@pytest.mark.parametrize('case', ['same', 'too_small', 'dim', 'different', 'duplicate', 'late'])
def test_subpixel_width_on_first_disjoint_step_requires_strong_current_texture(case):
    detector = _detector()
    pattern = np.array([[45, 40, 80, 195], [40, 210, 190, 130], [40, 80, 210, 210]], np.uint8)
    if case == 'dim':
        pattern = pattern//3 + 90
    initial, = exposure(detector, 0., [((315, 210, 336, 221), pattern, .78, 2)])
    # 21 * 1.15 = 24.15, within half a pixel of the new measured width.
    measured = (320, 232, 343 if case == 'too_small' else 344, 246)
    texture = pattern[::-1] if case == 'different' else pattern
    stamp = {'duplicate': 0., 'late': .4}.get(case, .2)
    found = exposure(detector, stamp, [(measured, texture, .82, 2)])
    assert any(ob.track_id == initial.track_id for ob in found) == (case == 'same')


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["clear", "weaker", "missing", "texture", "class", "masked",
                                  "late", "flat", "ambiguous", "no_growth", "lateral", "other_track"])
def test_growing_disjoint_footprints_require_two_independent_strong_measurements(case, mirror):
    detector = _detector()
    pattern = np.array([[40, 40, 80, 190], [40, 190, 190, 130], [40, 80, 210, 210]], np.uint8)
    if case == "flat":
        pattern.fill(130)

    def box(x, y, w, h):
        if mirror:
            x = 640-x-w
        return x, y, x+w, y+h

    initial = [(box(325, 213, 22, 10), pattern, .55, 2)]
    if case == "other_track":
        initial.append((box(333, 237, 28, 14), pattern, .85, 2))
    previous = exposure(detector, 0., initial)
    tid = next(ob.track_id for ob in previous if ob.box == initial[0][0])
    if case == "missing":
        assert not exposure(detector, .1, [])
    mask = None
    measured = box(333 if case != "lateral" else 342, 237, 22 if case == "no_growth" else 28, 14)
    if case == "masked":
        mask = np.ones((360, 640), np.uint8)
    observations = [(measured, pattern[::-1] if case == "texture" else pattern,
                     .44 if case == "weaker" else .79, 1 if case == "class" else 2)]
    if case == "ambiguous":
        observations.append((box(311, 237, 28, 14), pattern, .72, 2))
    now = exposure(detector, .36 if case == "late" else .26, observations, mask=mask)
    if case != "clear":
        assert all(ob.track_id != tid for ob in now)
        return
    second, = now
    assert second.track_id == tid and second.box == measured and second.score == pytest.approx(.79)
    last = box(343, 264, 36, 26)
    third, = exposure(detector, .48, [(last, pattern, .77, 2)])
    assert third.track_id == tid and third.box == last and third.observation_age_s == 0.
    assert not exposure(detector, .68, [])


@pytest.mark.parametrize('case', ['clear', 'late', 'reverse', 'vertical', 'flat', 'other', 'direction', 'jump'])
def test_expanding_small_object_centre_requires_consistent_direction_and_texture(case):
    from ruralav.perception.hazards import _Track, _appearance

    def frame(box, pattern):
        x, y, u, v = box
        image = np.full((480, 640, 3), 120, np.uint8)
        image[y:v, x:u] = cv2.resize(pattern, (u-x, v-y))[:, :, None]
        return image

    pattern = np.array([[45, 45, 210], [45, 210, 210], [45, 160, 160]], np.uint8)
    if case == 'flat':
        pattern.fill(130)
    current = (328, 344, 351, 354)
    track = _Track(7, current, 'object', .24, 5)
    track.shown = True
    track.previous = (324, 331, 343, 339), 0.
    track.hits.append(True)
    track.patch = _appearance(frame(current, pattern), current)
    x = {'reverse': 314, 'vertical': 325, 'direction': 333}.get(case, 335)
    y = 369 if case == 'jump' else 366
    target = (x, y, x+29, y+15)
    image = frame(target, 255-pattern if case == 'other' else pattern)
    assert bool(track.growing_step(image, target, .62 if case == 'late' else .47)) == (case == 'clear')


def test_moving_rock_keeps_current_moderate_vote_even_with_box_jitter():
    detector, tid = confirmed_pair()
    # The footprint travels farther than its width between samples. The
    # detector included one extra pixel at the left of this exposure.
    observed = (295, 169, 319, 185)
    shifted = np.pad(TEXTURE[:, :-1], ((0, 0), (1, 0)), constant_values=110)
    rock, = exposure(detector, .25, [(observed, shifted, .32, 0)])
    assert rock.track_id == tid
    assert rock.box == observed and rock.score == pytest.approx(.32)
    assert rock.observation_age_s == 0. and rock.detection_source == "detector"
    assert not exposure(detector, .375, [])


def test_accelerating_motion_uses_centre_not_expansion_of_the_lower_edge():
    detector, tid = confirmed_pair()
    # A near rock gets taller during the camera turn. The centre moves
    # less than two heights, though the bottom edge moves farther.
    first, = exposure(detector, .25, [((297, 172, 322, 189), TEXTURE, .76, 0)])
    last, = exposure(detector, .375, [((252, 203, 280, 224), TEXTURE, .74, 0)])
    assert first.track_id == last.track_id == tid
    assert last.box == (252, 203, 280, 224)


@pytest.mark.parametrize("fault", ["flat", "different", "missing", "masked", "too_weak",
                                   "wrong_class", "reverse", "stale", "ambiguous"])
def test_medium_vote_cannot_borrow_an_unrelated_track(fault):
    detector, _ = confirmed_pair()
    texture = {"flat": np.full_like(TEXTURE, 77), "different": 255-TEXTURE}.get(fault, TEXTURE)
    box = (354, 169, 378, 185) if fault == "reverse" else (295, 169, 319, 185)
    rows = [(box, texture, .19 if fault == "too_weak" else .32, int(fault == "wrong_class"))]
    if fault == "missing":
        assert not exposure(detector, .18, [])
    if fault == "ambiguous":
        rows.append(((295, 153, 319, 169), TEXTURE, .34, 0))
    mask = np.ones((360, 640), np.uint8) if fault == "masked" else None
    assert not exposure(detector, .45 if fault == "stale" else .25, rows, mask=mask)


def test_two_observed_rocks_do_not_exchange_ids_on_a_turn():
    detector = _detector()
    left, right = TEXTURE, 255-TEXTURE
    a, b = exposure(detector, 0., [((336, 164, 360, 180), left, .84, 0),
                                   ((379, 156, 403, 172), right, .65, 0)])
    assert len(exposure(detector, .125, [((316, 165, 340, 181), left, .59, 0),
                                         ((359, 157, 383, 173), right, .54, 0)])) == 2
    # The right stone is now closer to the previous left position.
    left_now, right_now = (288, 178, 312, 194), (331, 166, 355, 182)
    observed = exposure(detector, .25, [(right_now, right, .71, 0), (left_now, left, .43, 0)])
    assert {o.track_id: o.box for o in observed} == {a.track_id: left_now, b.track_id: right_now}


def test_a_missed_track_cannot_confirm_on_a_disjoint_weak_neighbour():
    detector, _ = confirmed_pair()
    assert not exposure(detector, .25, [])
    assert not exposure(detector, .375, [((347, 158, 371, 174), 255-TEXTURE, .13, 0)])


def test_a_weak_return_in_the_original_search_radius_still_has_its_texture():
    detector, tid = confirmed_pair()
    assert not exposure(detector, .25, [])
    rock, = exposure(detector, .375, [((301, 159, 325, 175), TEXTURE, .16, 0)])
    assert rock.track_id == tid and rock.score == pytest.approx(.16)


def test_motion_match_cannot_override_a_neighbours_current_overlap():
    detector, _ = confirmed_pair()
    # A second, similar-looking rock covers the predicted footprint.
    other = (264, 171, 288, 187)
    prior = (298, 166, 322, 182)
    first = exposure(detector, .25, [(prior, TEXTURE, .8, 0), (other, TEXTURE, .65, 0)])
    tid = next(o.track_id for o in first if o.box == other)
    remaining, = exposure(detector, .375, [(other, TEXTURE, .39, 0)])
    assert remaining.track_id == tid


def test_two_moving_tracks_cannot_reserve_one_ambiguous_vote():
    detector = _detector()
    for t, x in [(0., 345), (.125, 324)]:
        records = [((x, y, x+24, y+16), TEXTURE, .73, 0) for y in (150, 168)]
        assert len(exposure(detector, t, records)) == 2
    assert not exposure(detector, .25, [((295, 163, 319, 179), TEXTURE, .39, 0)])


def test_fast_transition_cannot_start_a_track_before_confirmation():
    detector = _detector()
    for i, x in enumerate([347, 326, 294]):
        assert not exposure(detector, i/8, [((x, 151, x+24, 167), TEXTURE, .38, 0)])


def test_a_provisional_pair_cannot_take_a_current_vote_from_a_visible_track():
    detector = _detector()
    a, = exposure(detector, 0., [((324, 158, 348, 174), TEXTURE, .71, 0),
                                 ((388, 158, 412, 174), TEXTURE, .35, 0)])
    # A speculative large shift would reserve the only vote even though
    # the confirmed, similarly textured neighbour can still use it.
    rock, = exposure(detector, .125, [((342, 158, 366, 174), TEXTURE, .37, 0)])
    assert rock.track_id == a.track_id


def test_a_provisional_pair_may_continue_into_the_normal_match_radius():
    detector = _detector()
    obs = [exposure(detector, i/8, [((x, 158, x+24, 174), TEXTURE, .35, 0)])
           for i, x in enumerate((360, 333, 312))]
    assert not obs[0] and not obs[1]
    assert [o.box for o in obs[2]] == [(312, 158, 336, 174)]


def test_turn_cannot_attach_a_reversing_neighbour_on_centre_distance_alone():
    detector, tid = confirmed_pair()
    continued, = exposure(detector, .25, [((292, 156, 316, 172), TEXTURE, .39, 0)])
    assert continued.track_id == tid
    result = exposure(detector, .375, [((308, 165, 332, 181), 255-TEXTURE, .79, 0)])
    assert len(result) == 1 and result[0].track_id != tid


def test_three_separate_detector_votes_can_confirm_a_consistent_turn():
    detector = _detector()
    boxes = [(520, 181, 544, 197), (486, 200, 510, 216), (452, 211, 476, 227),
             (416, 195, 440, 211), (372, 188, 396, 204)]
    observations = [exposure(detector, i/8, [(box, TEXTURE, score, 0)])
                    for i, (box, score) in enumerate(zip(boxes, [.38, .41, .32, .33, .36]))]
    assert not observations[0] and not observations[1]
    assert [[o.box for o in obs] for obs in observations[2:]] == [[box] for box in boxes[2:]]
    assert len({obs[0].track_id for obs in observations[2:]}) == 1


def test_an_accelerating_track_outvotes_the_unrelated_weak_box_returning_behind_it():
    detector = _detector()
    first, = exposure(detector, 0., [((472, 173, 502, 191), TEXTURE, .74, 0)])
    middle, = exposure(detector, .125, [((418, 188, 448, 208), TEXTURE, .71, 0)])
    assert middle.track_id == first.track_id
    current = (345, 215, 378, 236)
    last, = exposure(detector, .25, [(current, TEXTURE, .41, 0),
                                    ((415, 203, 442, 219), 255-TEXTURE, .21, 0)])
    assert last.box == current and last.track_id == first.track_id


def test_a_fast_accelerating_hypothesis_needs_current_texture_support():
    detector = _detector()
    first, = exposure(detector, 0., [((472, 173, 502, 191), TEXTURE, .74, 0)])
    middle, = exposure(detector, .125, [((418, 188, 448, 208), TEXTURE, .71, 0)])
    assert middle.track_id == first.track_id
    assert not exposure(detector, .25, [((345, 215, 378, 236), 255-TEXTURE, .41, 0)])


@pytest.mark.parametrize("fault", ["missed", "class", "duplicate", "flat", "reversed", "other",
                                   "stopped", "weak", "one_more", "earlier", "short_window"])
def test_unconfirmed_motion_cannot_merge_distinct_votes(fault):
    detector = _detector()
    if fault == "short_window":
        detector.confirm = 2
    for i, x in enumerate([520, 486, 452]):
        t = i/8
        if i == 2:
            if fault == "missed":
                assert not exposure(detector, t-.05, [])
            if fault == "duplicate":
                t = .125
            x = {"reversed": 520, "stopped": 486}.get(fault, x)
        texture = np.full_like(TEXTURE, 30) if fault == "flat" else TEXTURE
        if fault == "other" and i == 2:
            texture = 255-TEXTURE
        score = .19 if ((fault == "weak" and i == 2) or (fault == "earlier" and i == 1)) else .38
        rows = [((x, 165, x+24, 181), texture, score, int(fault == "class" and i == 1))]
        if fault == "one_more" and i == 1:
            rows.append(((x, 181, x+24, 197), TEXTURE, .34, 0))
        assert not exposure(detector, t, rows)


@pytest.mark.parametrize('fault', [None, 'texture', 'reverse', 'weak', 'uncertain',
                                   'gap', 'slow', 'missing', 'masked', 'class'])
def test_two_short_intervals_allow_a_longer_current_step_only_with_unique_texture(fault):
    detector = _detector()
    delta = .125 if fault == 'slow' else .0625
    first, = exposure(detector, 0., [((420, 174, 445, 193), TEXTURE, .81, 0)])
    second, = exposure(detector, delta, [((408, 174, 433, 193), TEXTURE, .65, 0)])
    assert first.track_id == second.track_id
    if fault == 'missing':
        assert not exposure(detector, delta*1.5, [])
    x = 437 if fault == 'reverse' else 379
    box = (x, 165, x+25, 184)
    texture = 255-TEXTURE if fault == 'texture' else TEXTURE
    rows = [(box, texture, .19 if fault == 'weak' else .32, int(fault == 'class'))]
    if fault == 'uncertain':
        # Keep the crops disjoint so both retain the identical texture.
        rows.append(((378, 184, 403, 203), TEXTURE, .31, 0))
    mask = np.ones((360, 640), np.uint8) if fault == 'masked' else None
    results = exposure(detector, .55 if fault == 'gap' else 2*delta, rows, mask=mask)
    if fault:
        assert not results
    else:
        rock, = results
        assert rock.track_id == first.track_id
        assert rock.box == box and rock.score == pytest.approx(.32)
        assert rock.observation_age_s == 0. and rock.detection_source == 'detector'
