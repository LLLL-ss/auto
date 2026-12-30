"""Use three current RGB measurements before publishing an unlabelled object."""
import numpy as np
import pytest

from ruralav.types import Obstacle
from test_hazard_detector import _detector


@pytest.mark.parametrize("fault", ["none", "weak_overlap", "second", "old_class", "unmatched", "old_time", "miss"])
def test_subpixel_prior_handoff_is_for_identity_only(fault):
    from types import SimpleNamespace
    from ruralav.perception.hazards import HazardDetector, _Track
    from ruralav.perception.passing import same_outline

    extent = (301.8, 322.69, 320.45, 332.25)
    if fault == 'weak_overlap':
        extent = (301.8, 323.4, 320.45, 332.25)
    outline = (302., 322., 319., 330.)
    assert not same_outline(outline, extent)
    tr = _Track(78, (302., 323., 320., 333.), 'object', .3, 5)
    tr.hits.extend((fault != 'miss', True))
    tr.previous = extent, .1
    component = SimpleNamespace(previous=((299., 319., 322., 333.), .2 if fault == 'old_time' else .1))
    history = {tr: (extent, fault != 'old_class')}
    if fault == 'second':
        history[object()] = ((301., 321., 305., 331.), True)
    result = HazardDetector._first_publication(tr, component, history, aligned=fault != 'unmatched')
    assert bool(result) == (fault == 'none')
    assert tr.previous == (extent, .1) and tr.tid == 78


@pytest.mark.parametrize("case", ["clear", "miss", "mask", "late", "other_class", "shift", "gap", "reverse"])
def test_continuous_outline_after_unique_network_handoff(case):
    detector = _detector()
    steps = [(313, 314, 14, 7), (316, 326, 17, 9), (319, 340, 21, 12),
             (319, 343, 21, 12), (319, 343, 21, 12), (319, 343, 21, 12)]
    for i, (x, y, w, h) in enumerate(steps):
        img = np.full((480, 640, 3), 103, np.uint8)
        mask = np.zeros(img.shape[:2], np.uint8)
        detector.model.rows = []
        if i == 3:
            detector.model.rows = [[x, y, x+w, y+h, .8, 0 if case == "other_class" else 2]]
        if i == 4 and case == "shift":
            x += 8
        if i == 4 and case == "mask":
            mask[y, x] = 1
        if not (i == 4 and case == "miss"):
            img[y:y+h, x:x+w] = 232
            top = y+h//2 if i == 4 and case == "reverse" else y
            img[top:top+h//2, x:x+w] = (30, 51, 216)
        stamp = .16*i + (.35 if i >= 4 and case == "late" else 0.)
        if i == 4 and case == "gap":
            stamp = .48
        found = detector.detect(img, stamp, occlusion_mask=mask)
        assert len(found) <= 1
        if i == 2:
            original, = found
        elif i == 3:
            hit, = found
            assert hit.classification_source == 'detector'
            assert (hit.track_id == original.track_id) == (case != 'other_class')
        elif i >= 4 and case == "clear":
            current, = found
            assert current.track_id == original.track_id
            assert current.classification_source == 'contrast' and current.score == 0.
            assert current.box == (x, y, x+w, y+h)
            assert current.observation_age_s == 0. and not current.low_profile_confirmed
        elif i >= 4:
            assert not any(item.track_id == original.track_id for item in found)


@pytest.mark.parametrize('case', ['same', 'no_approach', 'missing', 'covered', 'late', 'changed', 'repeated'])
def test_only_current_pixels_can_maintain_an_established_contact_during_braking(case):
    detector = _detector()
    steps = [(313, 314, 14, 7), (316, 326, 17, 9), (319, 340, 21, 12),
             (319, 343, 21, 12), (319, 343, 21, 12)]
    if case == 'no_approach':
        steps = [steps[-1]] * len(steps)
    for i, (x, y, w, h) in enumerate(steps):
        image = np.full((480, 640, 3), 103, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        t = .2*i
        if i == 4 and case == 'late':
            t += .18
        if i == 4 and case == 'repeated':
            t = .2*3
        if i == 4 and case == 'covered':
            mask[y, x] = 1
        if not (i == 4 and case == 'missing'):
            image[y:y+h, x:x+w] = 232
            top = y+h//2 if i == 4 and case == 'changed' else y
            image[top:top+h//2, x:x+w] = (30, 51, 216)
        found = detector.detect(image, t, occlusion_mask=mask)
        if i < 2 or case == 'no_approach' or (i == 4 and case != 'same'):
            assert not found
        else:
            current, = found
            if i == 2:
                original = current.track_id
            assert current.track_id == original and current.box == (x, y, x+w, y+h)
            assert current.classification_source == 'contrast' and current.score == 0.
            assert not current.low_profile_confirmed


@pytest.mark.parametrize('case', ['clear', 'mirror', 'missing', 'reversed', 'late', 'different',
                                  'gap', 'no_growth', 'occluded', 'weak_start'])
def test_equal_height_for_one_short_interval_needs_established_motion(case):
    detector = _detector()
    steps = [(345, 319, 12, 4, .0), (348, 328, 13, 4, .17), (352, 340, 15, 7, .33),
             (354, 347, 16, 7, .425), (361, 369, 21, 10, .69)]
    if case == 'weak_start':
        steps = steps[-3:]
    first = None
    for i, (x, y, width, height, stamp) in enumerate(steps):
        last = i == len(steps)-1
        if case == 'mirror':
            x = 640-x-width
        if last:
            if case == 'late':
                stamp = .85
            if case == 'reversed':
                x = 348
            if case == 'gap':
                y += 14
            if case == 'no_growth':
                width = 16
        im = np.full((480, 640, 3), 109, np.uint8)
        if not (case == 'missing' and i == len(steps)-2):
            im[y:y+height, x:x+width] = 230
            stripe = round(.4*height)
            start = y+height-stripe if last and case == 'different' else y
            im[start:start+stripe, x:x+width] = (32, 53, 220)
        others = [Obstacle(1, 'car', .8, (340, 330, 380, 375))] if last and case == 'occluded' else []
        found = detector.detect(im, stamp, others)
        if i == 2 and not last:
            first, = found
        if last and case in ('clear', 'mirror'):
            current, = found
            assert current.track_id == first.track_id and current.box == (x, y, x+width, y+height)
            assert current.score == 0. and current.observation_age_s == 0.
        elif last:
            assert not found


@pytest.mark.parametrize("case", ["clear", "mirror", "different", "slip", "stale", "vehicle", "mask",
                                  "occluded", "clipped", "no_prior", "reset", "missing"])
def test_lower_edge_only_continues_a_visible_growing_object(case):
    detector = _detector()
    steps = [(313, 334, 14, 7), (316, 352, 17, 9), (321, 375, 21, 12), (330, 414, 29, 20)]
    for i, (x, y, width, height) in enumerate(steps):
        last = i == 3
        img = np.full((480, 640, 3), 103, np.uint8)
        if case == "mirror":
            x = 640-x-width
        if last:
            if case == "slip":
                x += 8
            if case == "clipped":
                y += 23
            if case == "reset":
                detector.reset()
        box = (x, y, x+width, y+height)
        others, mask = [], None
        if not ((case == "no_prior" and i == 0) or (case == "missing" and last)):
            img[y:y+height, x:x+width] = 232
            start = y+height//2 if last and case == "different" else y
            img[start:start+height//2, x:x+width] = (30, 51, 216)
        if last and case == "vehicle":
            others = [Obstacle(1, "car", .85, (x-50, y-35, x+2, y+2))]
        if last and case == "mask":
            mask = np.zeros(img.shape[:2], np.uint8)
            mask[y+height-1, x] = 1
        if last and case == "occluded":
            img[y+height+2:y+height+5, x:x+width] = 240
        t = [0., .2, .4, .77 if case == "stale" else .67][i]
        result = detector.detect(img, t, others, mask)
        if i == 2 and case != "no_prior":
            first, = result
        if last:
            if case in ("clear", "mirror"):
                current, = result
                assert current.track_id == first.track_id and current.box == box
                assert current.score == 0. and current.classification_source == 'contrast'
                assert current.observation_age_s == 0. and not current.low_profile_confirmed
                assert not detector.detect(img, t+.15)
            else:
                assert not result


@pytest.mark.parametrize("case", ["match", "no_detector", "too_late", "reverse", "off_axis",
                                  "unrelated", "neighbour", "short_gap", "weak", "masked"])
def test_short_then_long_interval_needs_an_independent_detector_for_the_jump(case):
    d = _detector()
    for i, (x, y, w, h, t) in enumerate(((302, 314, 11, 3, 0.), (306, 324, 12, 5, .19),
                                         (312, 342, 15, 7, .49), (316, 357, 18, 8, .63),
                                         (329, 395, 26, 15, .93))):
        image = np.full((480, 640, 3), 112, np.uint8)
        mask = None
        if i == 3 and case == "short_gap":
            t = .55
        if i == 4:
            if case == "too_late":
                t = 1.
            if case == "reverse":
                x -= 34
            if case == "off_axis":
                y -= 18
            if case == "masked":
                mask = np.zeros(image.shape[:2], np.uint8)
                mask[y, x] = 1
            if case != "no_detector":
                d.model.rows = [[x, y, x+w, y+h, .3 if case == "weak" else .79, 2]]
            if case == "neighbour":
                d.model.rows.append([x-14, y, x+2, y+h, .63, 2])
        image[y:y+h, x:x+w] = 230
        top = y+h//2 if case == 'unrelated' and i == 4 else y
        image[top:top+h//2, x:x+w] = (21, 38, 224)
        items = d.detect(image, t, occlusion_mask=mask)
        if i == 2:
            first, = items
        if i == 3 and case != "short_gap":
            assert items[0].track_id == first.track_id
    if case in ("no_detector", "weak"):
        assert not items
    else:
        assert (items[0].track_id == first.track_id) == (case == "match")
        assert items[0].score == pytest.approx(.79) and not items[0].low_profile_confirmed


@pytest.mark.parametrize('case', ['growing', 'no_growth', 'reverse', 'jump', 'changed',
                                  'late', 'duplicate', 'mask', 'vehicle', 'missing'])
def test_quantized_distant_footprint_needs_a_consistent_third_view(case):
    detector = _detector()
    for i, (x, y, w, h, t) in enumerate([(307, 308, 9, 3, .0), (308, 312, 9, 3, .174),
                                         (311, 325, 12, 4, .453)]):
        img = np.full((480, 640, 3), 110, np.uint8)
        others, mask = [], None
        if i == 2:
            if case == 'no_growth':
                w = 9
            elif case == 'reverse':
                x -= 7
            elif case == 'jump':
                y += 4
            elif case == 'vehicle':
                others = [Obstacle(4, 'car', .8, (300, 283, 345, 354))]
            elif case == 'mask':
                mask = np.ones(img.shape[:2], np.uint8)
            t = dict(late=.55, duplicate=.174).get(case, t)
        if i != 1 or case != 'missing':
            img[y:y+h, x:x+w] = 229
            start = y+h-1 if i == 2 and case == 'changed' else y
            img[start, x:x+w] = (24, 37, 219)
        out = detector.detect(img, t, others, mask)
        if i == 2 and case == 'growing':
            ob, = out
            assert ob.classification_source == 'contrast' and ob.box == (311, 325, 323, 329)
            assert ob.score == 0. and not ob.low_profile_confirmed
        else:
            assert not out


@pytest.mark.parametrize('case', ['clear', 'first_confirmation', 'late', 'expired', 'mask', 'vehicle',
                                  'changed', 'stationary', 'reversed', 'missing', 'twice'])
def test_slow_exposure_only_maintains_current_texture_and_growth(case):
    detector = _detector()
    steps = [(12, 6, 282, .0), (14, 8, 290, .20), (16, 10, 300, .44), (19, 12, 318, .81)]
    if case == 'first_confirmation':
        steps.pop(0)
    elif case == 'twice':
        steps.append((22, 14, 338, 1.18))
    elif case == 'expired':
        detector.max_gap = .36
    for i, (width, height, y, t) in enumerate(steps):
        img = np.full((480, 640, 3), 110, np.uint8)
        mask, others = None, []
        last = i == len(steps)-1
        if last:
            if case == 'late':
                t = .85
            if case == 'stationary':
                width = 16
            if case == 'reversed':
                y = 291
            if case == 'vehicle':
                others = [Obstacle(4, 'car', .82, (300, 298, 345, 365))]
            if case == 'mask':
                mask = np.zeros(img.shape[:2], np.uint8)
                mask[y, 314] = 1
        if not (last and case == 'missing'):
            img[y:y+height, 314:314+width] = 230
            top = y+height//2 if last and case == 'changed' else y
            img[top:top+height//2, 314:314+width] = (22, 45, 213)
        out = detector.detect(img, t, others, mask)
        if not last and i >= 2:
            initial, = out
        elif last and case == 'clear':
            ob, = out
            assert ob.track_id == initial.track_id and ob.box == (314, 318, 333, 330)
            assert ob.classification_source == 'contrast' and ob.observation_age_s == 0.
        else:
            assert not out


@pytest.mark.parametrize("case", ["clear", "new", "reverse", "off_path", "changed", "missing",
                                  "gap", "mask", "vehicle", "repeated", "delayed"])
def test_variable_interval_can_only_continue_a_measured_growing_component(case):
    detector = _detector()
    steps = [(302, 287, 12, 6, .0), (304, 295, 14, 8, .14), (305, 301, 16, 10, .24),
             (310, 323, 20, 14, .49)]
    if case == "new":
        steps.pop(0)
    for i, (x, y, width, height, t) in enumerate(steps):
        last = i == len(steps)-1
        img = np.full((480, 640, 3), 112, np.uint8)
        mask, others = None, []
        if last:
            t = dict(gap=.66, delayed=.56, repeated=.24).get(case, t)
            if case == "reverse":
                x -= 11
            if case == "off_path":
                y -= 11
            if case == "vehicle":
                others = [Obstacle(9, "car", .9, (270, 270, 350, 335))]
            if case == "mask":
                mask = np.zeros(img.shape[:2], np.uint8)
                mask[y, x] = 1
        if not (last and case == "missing"):
            img[y:y+height, x:x+width] = 230
            start = y+height//2 if last and case == "changed" else y
            img[start:start+height//2, x:x+width] = (24, 40, 237)
        result = detector.detect(img, t, others, mask)
        if not last and i == 2:
            initial, = result
        elif last and case == "clear":
            obj, = result
            assert obj.track_id == initial.track_id
            assert obj.box == (x, y, x+width, y+height)
            assert obj.observation_age_s == 0. and obj.classification_source == "contrast"
        else:
            assert not result


@pytest.mark.parametrize("case", ["same", "weak_only", "prior_class", "prior_edge", "miss",
                                  "prior_neighbor", "neighbor", "established", "expired"])
def test_delayed_detector_publication_must_match_both_exposures(case):
    detector = _detector()
    for i, (w, h) in enumerate(((12, 6), (14, 8), (16, 10), (19, 12), (22, 14))):
        img = np.full((480, 640, 3), 110, np.uint8)
        x, y = 307+2*i, 290+7*i
        img[y:y+h, x:x+w] = 230
        img[y:y+h//2, x:x+w] = (22, 45, 213)
        detector.model.rows = []
        if i >= 2 and not (i == 3 and case == "miss"):
            score = .38 if i != 4 or case == "weak_only" else .81
            if case == "established" and i == 2:
                score = .85
            left = x+6 if i == 3 and case == "prior_edge" else x
            cls = 0 if i == 3 and case == "prior_class" else 2
            detector.model.rows = [[left, y, x+w, y+h, score, cls]]
            if (i == 3 and case == "prior_neighbor") or (i == 4 and case == "neighbor"):
                detector.model.rows.append([x-10, y, x+3, y+h, .34 if i == 3 else .67, 2])
        t = .18*i + (.3 if case == "expired" and i == 4 else 0.)
        result = detector.detect(img, t)
        if i == 2:
            initial, = result
            assert initial.classification_source == ("detector" if case == "established" else "contrast")
    current = result[0]
    assert current.classification_source == "detector"
    assert current.box == (x, y, x+w, y+h) and current.score == pytest.approx(score)
    assert not current.low_profile_confirmed and current.observation_age_s == 0.
    assert (current.track_id == initial.track_id) == (case in ("same", "weak_only", "established"))
    assert len(set(ob.track_id for ob in result)) == len(result)


@pytest.mark.parametrize("case", ["same", "rock", "edge", "drop", "stale", "second_box"])
def test_first_network_measurement_can_take_over_only_one_confirmed_component(case):
    detector = _detector()
    for i, (w, h) in enumerate(((12, 6), (15, 8), (18, 10), (23, 13))):
        img = np.full((480, 640, 3), 107, np.uint8)
        x, y = 305+2*i, 300+10*i
        if i != 3 or case != "drop":
            img[y:y+h, x:x+w] = 230
            img[y:y+h//2, x:x+w] = (25, 40, 235)
        if i == 3:
            box = (x+(8 if case == "edge" else 0), y, x+w, y+h)
            detector.model.rows = [[*box, .8, 0 if case == "rock" else 2]]
            if case == "second_box":
                detector.model.rows.append([x-9, y, x+3, y+h, .6, 2])
        result = detector.detect(img, .15*i+(.45 if i == 3 and case == "stale" else 0.))
        if i == 2:
            initial, = result
            assert initial.classification_source == "contrast"
    current = result[0]
    assert current.classification_source == "detector"
    assert current.box == box and current.score == pytest.approx(.8)
    assert (current.track_id == initial.track_id) == (case == "same")
    assert len(set(ob.track_id for ob in result)) == len(result)
    if case == "same":
        continued, = detector.detect(img, .60)
        assert continued.track_id == current.track_id


@pytest.mark.parametrize("case", ["same", "no_model", "reverse", "rock", "edge", "different",
                                  "second", "stale", "masked", "vehicle"])
def test_fast_expansion_only_transfers_a_confirmed_id_to_a_unique_fresh_box(case):
    detector = _detector()
    boxes = [(280, 286, 292, 292), (284, 300, 299, 308), (291, 321, 310, 331),
             (305, 360, 330, 374)]
    for i, (x, y, r, b) in enumerate(boxes):
        img = np.full((480, 640, 3), 112, np.uint8)
        others, mask = [], None
        if i == 3 and case == "reverse":
            x, r = 271, 296
        img[y:b, x:r] = 233
        mid = (y+b)//2
        if i == 3 and case == "different":
            img[mid:b, x:r] = (22, 43, 220)
        else:
            img[y:mid, x:r] = (22, 43, 220)
        if i == 3:
            box = (x+(9 if case == "edge" else 0), y, r, b)
            if case != "no_model":
                detector.model.rows = [[*box, .82, 0 if case == "rock" else 2]]
            if case == "second":
                detector.model.rows.append([x-11, y, x+3, b, .78, 2])
            if case == "masked":
                mask = np.zeros(img.shape[:2], np.uint8)
                mask[y:y+2, x:r] = 1
            if case == "vehicle":
                others = [Obstacle(7, "car", .95, (x-40, y-25, x+1, b))]
        t = .25*i + (.17 if i == 3 and case == "stale" else 0.)
        result = detector.detect(img, t, others, mask)
        if i == 2:
            initial, = result
            assert initial.classification_source == "contrast"
    if case == "no_model":
        assert not result
        return
    current = result[0]
    assert current.classification_source == "detector"
    assert current.box == box and current.score == pytest.approx(.82)
    assert (current.track_id == initial.track_id) == (case == "same")
    assert len(set(ob.track_id for ob in result)) == len(result)


@pytest.mark.parametrize("colour", [(25, 40, 235), (230, 140, 36), (70, 201, 73)])
@pytest.mark.parametrize("case", ["clear", "paint", "grey", "no_growth", "stationary", "reverse",
                                  "duplicate", "drop", "reset", "masked", "vehicle", "below",
                                  "above", "gap", "model", "excluded"])
def test_compact_contrast_needs_current_views(colour, case):
    detector = _detector()
    if case == "excluded":
        detector.class_ids = [0, 1]
    results = []
    for i, (w, h) in enumerate([(12, 6), (15, 8), (18, 10)]):
        if case == "no_growth":
            w, h = 14, 7
        y = {"stationary": 312, "reverse": 318-8*i, "below": 435+7*i,
             "above": 150+8*i}.get(case, 300+9*i)
        img = np.full((480, 640, 3), 107, np.uint8)
        x = 305+2*i
        box = (x, y, x+w, y+h)
        if not (i == 1 and case == "drop"):
            img[y:y+h, x:x+w] = 230
            img[y:y+h//2, x:x+w] = {"paint": (250, 250, 250), "grey": (70, 70, 70)}.get(case, colour)
        t = i*.15
        others, mask = [], None
        if i == 2:
            if case == "reset":
                detector.reset()
            elif case == "duplicate":
                t = .15
            elif case == "gap":
                t = .62
            elif case == "masked":
                mask = np.ones(img.shape[:2], np.uint8)
            elif case == "vehicle":
                others = [Obstacle(1, "car", .87, (270, 250, 355, 380))]
            elif case == "model":
                detector.model.rows = [[*box, .87, 1]]
        results.append(detector.detect(img, t, others, mask))
    assert results[:2] == [[], []]
    if case in ("clear", "model"):
        obj, = results[2]
        assert obj.box == box
        assert obj.observation_age_s == 0.
        if case == "model":
            assert obj.classification_source == "detector" and obj.cls == "debris"
        else:
            assert obj.classification_source == "contrast" and obj.cls == "object"
            assert obj.score == 0.
            assert not detector.detect(np.zeros_like(img), .45)
    else:
        assert not results[2]


@pytest.mark.parametrize("coloured_pixels", [0, 1, 2, 3])
def test_foreshortened_object_requires_two_coloured_pixels(coloured_pixels):
    from ruralav.perception.hazards import _contrast_boxes

    img = np.full((480, 640, 3), 128, np.uint8)
    img[320:323, 305:315] = (164, 178, 188)
    img[320, 309:309+coloured_pixels] = (118, 125, 164)
    expected = [(305, 320, 315, 323)] if coloured_pixels >= 2 else []
    assert list(_contrast_boxes(img)) == expected


@pytest.mark.parametrize("width", [11, 12, 13])
def test_alignment_border_does_not_mask_two_columns_of_growth(width):
    detector = _detector()
    detector.model.rows = []
    boxes = []
    for i, (w, h) in enumerate(((11, 3), (11, 3), (width, 5))):
        img = np.full((480, 640, 3), 110, np.uint8)
        y = 306+8*i
        img[y:y+h, 312:312+w] = 229
        img[y, 314:319] = (60, 99, 200)
        boxes.append(detector.detect(img, .18*i))
    assert boxes[:2] == [[], []]
    assert len(boxes[2]) == int(width == 13)


@pytest.mark.parametrize("status", ["unavailable", "low", "partial", "beyond_range"])
def test_advice_never_substitutes_camera_projection_for_range(status):
    from ruralav.planning.advisory import AdvisoryFSM
    from test_camera_stop_stability import profile
    from test_traffic_light import ok_road

    ob = Obstacle(76, "object", .45, (300, 300, 315, 305), zone="mid", in_corridor=True,
                  x_m=3.45, distance_status=status, distance_estimated=True,
                  distance_m=15.0 if status == "low" else float("nan"))
    decision = AdvisoryFSM(profile(None)).update(ok_road(), [ob], .1, True, None, 2.,
                                                 corridor_verified=True)
    assert decision.state == "SLOW"
    assert ob.distance_text in decision.reason
    assert "3.5 m" not in decision.reason


@pytest.mark.parametrize("case", ["growing", "flat", "missing", "stationary", "retreating"])
def test_one_column_growth_can_only_maintain_a_confirmed_track(case):
    detector = _detector()
    detector.model.rows = []
    trace = []
    for i, (w, h) in enumerate(((9, 3), (11, 3), (11, 4), (12, 5))):
        img = np.full((480, 640, 3), 110, np.uint8)
        y = 306+8*i
        if i == 3:
            if case == "flat":
                h = 4
            elif case == "stationary":
                y = 322
            elif case == "retreating":
                y = 310
        if i != 3 or case != "missing":
            img[y:y+h, 312:312+w] = 229
            img[y, 314:319] = (60, 99, 200)
        trace.append(detector.detect(img, .18*i))
    assert trace[:2] == [[], []]
    initial, = trace[2]
    if case == "growing":
        current, = trace[3]
        assert current.track_id == initial.track_id and current.box == (312, 330, 324, 335)
    else:
        assert not trace[3]


@pytest.mark.parametrize('dx,dy', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_subpixel_contact_alignment_is_translation_invariant(dx, dy):
    from ruralav.perception.passing import HazardAssessor, same_outline
    box = (300+dx, 350+dy, 318+dx, 358+dy)
    neural = (300.5+dx, 350.5+dy, 318.5+dx, 359.5+dy)
    assert same_outline(box, neural)
    assert not same_outline(box, (neural[0], 351.51+dy, neural[2], neural[3]))
    ob = Obstacle(9, 'object', .4, neural, compact_box=box)
    assert HazardAssessor.footprint(ob) == (box[0], box[1], neural[2], neural[3])


@pytest.mark.parametrize('fault', ['none', 'weak_overlap', 'second', 'old_class', 'bad_stamp',
                                   'missing', 'changed', 'wrong_time', 'unmatched'])
def test_offset_prior_association_requires_a_unique_road_match(fault):
    from types import SimpleNamespace
    from ruralav.perception.hazards import HazardDetector, _Track
    from ruralav.perception.passing import same_outline
    from test_surface_observation_flow import _asphalt

    extent = (309.75, 359., 328., 368.) if fault != 'weak_overlap' else (312., 360., 331., 369.)
    box = (309, 358, 327, 366)
    assert not same_outline(box, extent)
    tr = _Track(71, (309., 358., 327., 367.), 'object', .3 if fault != 'bad_stamp' else .7, 5)
    tr.hits.extend((True, True))
    tr.previous = extent, .1
    rect = (306, 355, 330, 369)
    component = SimpleNamespace(previous=(rect, .15 if fault == 'wrong_time' else .1), box=rect)
    prior = {tr: (extent, fault != 'old_class')}
    if fault == 'second':
        prior[object()] = (extent, True)
    image = _asphalt()
    image[358:366, 313:323] = 235
    image[361:364, 309:327] = 235
    image[358:361, 313:321] = (40, 88, 197)
    now = image.copy()
    if fault == 'changed':
        now[358:361, 313:321] = 235
    images = None if fault == 'missing' else (now, image)
    result = HazardDetector._first_publication(tr, component, prior,
                                               aligned=fault != 'unmatched', images=images)
    assert bool(result) == (fault == 'none')
    assert tr.previous == (extent, .1) and tr.tid == 71
