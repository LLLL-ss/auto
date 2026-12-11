"""v0.24.0: displayed-mask stability, shaded pavement review, post/person size review, lost-track pickup."""
import math
from types import SimpleNamespace

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.perception.display_mask import DisplayMaskStabilizer
from ruralav.perception.obstacles import reacquire_lost
from ruralav.perception.person_review import PersonSemanticReview
from ruralav.perception.shadow import ShadowPavementReview
from ruralav.types import Obstacle

DT = 1/16


def road_mask(h=90, w=160):
    mask = np.zeros((h, w), np.uint8)
    mask[40:, 30:130] = 1
    return mask


def test_one_bad_frame_does_not_blink_the_displayed_mask():
    stab = DisplayMaskStabilizer(load_config())
    base = road_mask()
    shown = [stab.update(base, i*DT) for i in range(4)]
    broken = base.copy()
    broken[40:, 30:80] = 0                       # half the road missing for one frame
    extra = base.copy()
    extra[10:40, 30:130] = 1                     # a block appearing for one frame
    assert np.array_equal(stab.update(broken, 4*DT), shown[-1])
    assert np.array_equal(stab.update(base, 5*DT), base)
    assert np.array_equal(stab.update(extra, 6*DT), base)
    assert np.array_equal(stab.update(base, 7*DT), base)


def test_a_lasting_change_is_shown_after_one_frame_of_lag():
    stab = DisplayMaskStabilizer(load_config())
    base = road_mask()
    for i in range(4):
        stab.update(base, i*DT)
    moved = np.roll(base, 12, axis=1)
    stab.update(moved, 4*DT)
    assert np.array_equal(stab.update(moved, 5*DT), moved)


def test_wiper_pixels_keep_the_last_state_for_a_bounded_time_only():
    stab = DisplayMaskStabilizer(load_config())
    base = road_mask()
    for i in range(4):
        stab.update(base, i*DT)
    hidden = np.zeros(base.shape, bool)
    hidden[50:60] = True
    blanked = base.copy()
    blanked[hidden] = 0                          # what the per-frame mask shows under the blade
    assert np.array_equal(stab.update(blanked, 4*DT, hidden), base)
    t, out = 4*DT, None
    for _ in range(int(stab.hold/DT)+4):
        t += DT
        out = stab.update(blanked, t, hidden)
    assert not out[hidden].any() and np.array_equal(out[~hidden], base[~hidden])


def test_display_memory_restarts_after_a_time_gap_and_does_not_touch_the_input():
    stab = DisplayMaskStabilizer(load_config())
    base = road_mask()
    for i in range(4):
        stab.update(base, i*DT)
    other = np.roll(base, 40, axis=1)
    before = other.copy()
    assert np.array_equal(stab.update(other, 5.), other)
    assert np.array_equal(other, before)


def person(box, track_id=3, score=.7):
    return Obstacle(track_id, "person", score, box)


def test_post_far_below_the_horizon_is_not_a_standing_person():
    review = PersonSemanticReview(load_config())
    horizon = 200.
    post = person((905., 272., 926., 310.))      # top 72 px below the horizon: about 0.5 m tall
    out = review.update([post], None, (1280, 720), 0., None, horizon_v=horizon)
    assert out[0].cls == "roadside_object" and out[0].original_cls == "person"
    assert "路桩" in out[0].classification_note


def test_adult_cut_or_wide_boxes_stay_person():
    review = PersonSemanticReview(load_config())
    horizon = 200.
    adult = person((1065., 195., 1121., 405.), 1)             # head at the horizon
    cut = person((600., 500., 640., 719.), 2)                 # bottom cut by the image
    crouching = person((300., 330., 380., 400.), 4)           # wide box: not measured
    far = person((700., 205., 708., 230.), 5)                 # too close to the horizon
    out = review.update([adult, cut, crouching, far], None, (1280, 720), 0., None, horizon_v=horizon)
    assert [o.cls for o in out] == ["person"]*4


def test_borderline_short_box_needs_two_frames_and_rider_is_exempt():
    review = PersonSemanticReview(load_config())
    horizon = 200.
    borderline = (500., 300., 530., 400.)        # ratio 0.5: short, not decisive
    first = review.update([person(borderline)], None, (1280, 720), 0., None, horizon_v=horizon)
    second = review.update([person(borderline)], None, (1280, 720), DT, None, horizon_v=horizon)
    assert first[0].cls == "person" and second[0].cls == "roadside_object"
    review.reset()
    rider = person((500., 300., 530., 400.), 8)
    cycle = Obstacle(9, "motorcycle", .8, (490., 330., 545., 420.))
    out = review.update([rider, cycle], None, (1280, 720), 0., None, horizon_v=horizon)
    out = review.update([rider, cycle], None, (1280, 720), DT, None, horizon_v=horizon)
    assert out[0].cls == "person"


class _Track:
    def __init__(self, track_id, box, cls, end_frame):
        self.track_id, self.cls, self.end_frame = track_id, cls, end_frame
        self.is_activated = True
        self.mean = np.zeros(8)
        self._box = np.asarray(box, float)

    @property
    def xyxy(self):
        return self._box

    @staticmethod
    def convert_coords(tlwh):
        return np.r_[tlwh[0]+tlwh[2]/2, tlwh[1]+tlwh[3]/2, tlwh[2]/max(tlwh[3], 1e-6), tlwh[3]]


def test_weak_detection_at_a_lost_track_is_offered_for_pickup():
    names = {0: "person", 2: "car"}
    tracker = SimpleNamespace(frame_id=20, lost_stracks=[_Track(1, (1000., 230., 1030., 340.), 0., 17)])
    detections = np.array([[1008., 232., 1040., 345., .18, 0.],      # same person, weak
                           [1008., 232., 1040., 345., .30, 2.],      # another kind at the same place
                           [300., 232., 332., 345., .30, 0.]],       # a weak person elsewhere
                          np.float32)
    out = reacquire_lost(detections, detections.copy(), names, tracker, strong=.45, max_age_frames=24)
    assert out[0, 4] > .45 and out[1, 4] == detections[1, 4] and out[2, 4] == detections[2, 4]
    assert np.array_equal(out[:, :4], detections[:, :4]) and detections[0, 4] == np.float32(.18)


def test_old_lost_tracks_and_very_weak_boxes_are_left_alone():
    names = {0: "person"}
    detections = np.array([[1008., 232., 1040., 345., .18, 0.]], np.float32)
    stale = SimpleNamespace(frame_id=80, lost_stracks=[_Track(1, (1000., 230., 1030., 340.), 0., 17)])
    assert reacquire_lost(detections, detections, names, stale, .45, 24)[0, 4] == detections[0, 4]
    recent = SimpleNamespace(frame_id=20, lost_stracks=[_Track(1, (1000., 230., 1030., 340.), 0., 17)])
    faint = detections.copy()
    faint[0, 4] = .05
    assert reacquire_lost(faint, faint, names, recent, .45, 24, minimum=.10)[0, 4] == faint[0, 4]


def test_followed_position_replaces_a_drifted_prediction():
    names = {0: "person"}
    track = _Track(1, (900., 230., 930., 340.), 0., 17)            # the tracker's own prediction drifted away
    tracker = SimpleNamespace(frame_id=20, lost_stracks=[track])
    detections = np.array([[1108., 201., 1173., 417., .35, 0.]], np.float32)
    assert reacquire_lost(detections, detections, names, tracker, .45, 24)[0, 4] == detections[0, 4]
    track.mean = np.zeros(8)

    class Followed(_Track):
        @property
        def xyxy(self):
            cx, cy, a, h = self.mean[:4]
            w = a*h
            return np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])

    track = Followed(1, (900., 230., 930., 340.), 0., 17)
    tracker = SimpleNamespace(frame_id=20, lost_stracks=[track])
    followed = {1: ((1085., 205., 1144., 400.), np.array([14., 4.]), 2)}
    out = reacquire_lost(detections, detections, names, tracker, .45, 24, followed=followed)
    assert out[0, 4] > .45


def shaded_scene(patch, colour=(38, 38, 38)):
    """Bright road in the lower middle; `patch` (x0, y0, x1, y1 in work pixels) is dark ground beside it."""
    h, w = 360, 640
    image = np.full((720, 1280, 3), (60, 110, 60), np.uint8)       # grass
    prob = np.zeros((h, w), np.float32)
    prob[150:, 220:520] = .97
    image[300:, 440:1040] = (150, 150, 150)
    x0, y0, x1, y1 = patch
    image[2*y0:2*y1, 2*x0:2*x1] = colour
    prob[y0:y1, x0:x1] = .05
    return image, prob


def test_broad_shaded_patch_beside_the_road_is_recovered_only_with_model_support():
    review = ShadowPavementReview(load_config())
    image, prob = shaded_scene((120, 220, 222, 300))
    patch = review.suspect(prob, image, horizon_v=200.)
    assert patch is not None and patch[240:290, 140:210].mean() > .9
    assert review.wants_model(0.)
    assert review.apply(prob, patch, 0.) is prob                    # no model answer yet: nothing changes
    rejected = np.zeros_like(prob)
    review.observe(rejected, 0.)
    assert review.apply(prob, patch, 0.) is prob                    # the model does not call it road
    licence = np.full_like(prob, .9)
    review.observe(licence, DT)
    out = review.apply(prob, patch, DT)
    assert out[240:290, 140:210].min() >= .7 and review.last_fraction > 0
    assert np.all(out >= prob)                                      # never removes road
    assert out[100:140, 240:500].max() == 0.                        # nothing outside this frame's dark patch


def test_thin_strip_coloured_ground_and_objects_are_not_recovered():
    review = ShadowPavementReview(load_config())
    licence = np.full((360, 640), .95, np.float32)
    image, prob = shaded_scene((204, 200, 222, 340))                # 18 px wide strip along the verge
    patch = review.suspect(prob, image, horizon_v=200.)
    review.observe(licence, 0.)
    assert patch is None or review.apply(prob, patch, 0.) is prob
    image, prob = shaded_scene((120, 220, 222, 300), colour=(25, 45, 90))   # dark red-brown mud
    assert review.suspect(prob, image, horizon_v=200.) is None
    image, prob = shaded_scene((120, 220, 222, 300))
    box = (2*118., 2*218., 2*224., 2*302.)
    assert review.suspect(prob, image, horizon_v=200., boxes=[box]) is None


def test_model_is_asked_at_a_bounded_rate_and_backs_off_when_useless():
    review = ShadowPavementReview(load_config())
    image, prob = shaded_scene((120, 220, 222, 300))
    patch = review.suspect(prob, image, horizon_v=200.)
    review.observe(np.zeros_like(prob), 0.)
    review.apply(prob, patch, 0.)
    assert not review.wants_model(.5) and review.wants_model(review.idle_interval+.01)
    review.observe(np.full_like(prob, .9), 2.)
    review.apply(prob, patch, 2.)
    assert not review.wants_model(2.+DT) and review.wants_model(2.+review.interval+.01)
    review.reset()
    assert review.wants_model(0.) and review.license is None


def test_low_cow_shaped_boxes_are_posts_after_two_frames_and_tall_cattle_stay():
    review = PersonSemanticReview(load_config())
    horizon = 200.
    stone = Obstacle(5, "cow", .5, (300., 245., 326., 270.))       # 0.36 camera heights
    cattle = Obstacle(6, "cow", .6, (600., 215., 700., 300.))      # 0.85 camera heights
    first = review.update([stone, cattle], None, (1280, 720), 0., None, horizon_v=horizon)
    second = review.update([stone, cattle], None, (1280, 720), DT, None, horizon_v=horizon)
    assert [o.cls for o in first] == ["cow", "cow"]
    assert second[0].cls == "roadside_object" and second[0].original_cls == "cow"
    assert second[1].cls == "cow"
