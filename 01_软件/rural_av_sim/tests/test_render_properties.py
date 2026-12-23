"""Generated renderer regressions for obstacle labels and layout stability."""
import math
import random

import numpy as np

import ruralav.viz.render as render_module
from ruralav.config import load_config
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput
from ruralav.viz.render import Renderer


def _scalar_overlap_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _reference_labels(renderer, obstacles, width, height, reserved=()):
    """Scalar oracle for the pre-optimization label placement order and cost."""
    occupied = list(reserved)
    boxes = [o.box for o in obstacles if all(math.isfinite(v) for v in o.box)]
    positions = []
    for ob in obstacles:
        if not all(math.isfinite(v) for v in ob.box):
            continue
        x1, y1, x2, y2 = (int(v) for v in ob.box)
        if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
            continue
        lab = f"{render_module.CLS_TEXT.get(ob.cls, ob.cls)} #{ob.track_id if ob.track_id is not None else '-'}  {ob.score:.2f}"
        if ob.detection_source == "optical_flow":
            lab += "  遮挡跟踪"
        if math.isfinite(ob.ttc_s) and ob.ttc_s < 10:
            lab += f"  TTC {ob.ttc_s:.1f}s"
        distance = ob.distance_display_text
        box_width = min(width, max(renderer.tp.text_width(lab, 14), renderer.tp.text_width(distance, 18)) + 12)
        candidates = [(x1, y1 - 50), (x1, y2 + 4), (x2 + 6, y1 - 50), (x1 - box_width - 6, y1 - 50)]
        candidates.extend((x1, bottom + 4) for _, _, _, bottom in reserved)
        candidates += [(x1, y1 - 50 - n * 50) for n in range(1, len(occupied) + 2)]
        rects = [(max(0, min(x, width - box_width)), max(0, min(y, height - 46))) for x, y in candidates]

        def cost(pos):
            x, y = pos
            rect = (x, y, x + box_width, y + 46)
            label_overlap = sum(_scalar_overlap_area(rect, (a - 3, b - 3, c + 3, d + 3)) for a, b, c, d in occupied)
            box_overlap = sum(_scalar_overlap_area(rect, box) for box in boxes)
            return label_overlap * 10000 + box_overlap * 5 + abs(x - x1) + abs(y - (y1 - 60))

        position = min(rects, key=cost)
        positions.append(position)
        occupied.append((position[0], position[1], position[0] + box_width, position[1] + 46))
    return positions


def test_vectorized_overlap_scorer_exists_and_matches_independent_scalar_geometry():
    """The placement speed path must retain the scalar area totals used for label tie-breaking."""
    scorer = getattr(render_module, "_overlap_areas", None)
    assert callable(scorer), "renderer should provide the optimized overlap scorer"

    rng = random.Random(720542)
    for count in range(0, 25):
        boxes = [tuple(rng.uniform(-20, 1300) for _ in range(4)) for _ in range(count)]
        rects = [tuple(rng.randrange(-20, 1300) for _ in range(4)) for _ in range(30)]
        expected = [sum(_scalar_overlap_area(rect, box) for box in boxes) for rect in rects]
        np.testing.assert_array_equal(scorer(rects, boxes), expected)


def test_generated_obstacle_layouts_preserve_label_text_and_legacy_candidate_choice():
    """v0.4.0 overlap layout, v0.5.3 reference scale, v0.5.4 unknown-distance display regressions."""
    rng = random.Random(510354)
    renderer = Renderer(load_config())
    renderer.tp.panel = lambda *args, **kwargs: None

    for count in (1, 2, 4, 7, 12, 18):
        obstacles = []
        for index in range(count):
            x = rng.randrange(-8, 1228)
            y = rng.randrange(-4, 646)
            status = ("partial", "beyond_range", "measured", "estimated", "unavailable")[index % 5]
            valid_distance = status in ("measured", "estimated")
            obstacles.append(Obstacle(
                index, rng.choice(("car", "person", "bicycle", "debris")), rng.uniform(.4, 1.),
                (float(x), float(y), float(x + rng.randrange(24, 160)), float(y + rng.randrange(30, 120))),
                zone=rng.choice(("far", "mid", "near", "truncated")),
                in_corridor=bool(index % 2),
                distance_m=round(rng.uniform(0, 80), 1) if valid_distance else math.nan,
                distance_status=status, distance_estimated=status == "estimated",
                distance_unadjusted_m=round(rng.uniform(5, 20), 1), distance_scale=.55,
                detection_source="optical_flow" if index % 4 == 0 else "detector",
                ttc_s=rng.uniform(.2, 9.) if index % 5 == 0 else math.inf,
            ))
        # These malformed/off-screen rows should be ignored without hiding nearby detections.
        obstacles.extend((
            Obstacle(80, "car", .9, (math.nan, 2., 30., 50.), distance_m=4.),
            Obstacle(81, "person", .9, (1300., 2., 1360., 50.), distance_m=4.),
        ))
        reserved = ((8, 68, 408, 194), (450, 6, 570, 34)) if count % 2 else ()
        result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), obstacles)
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        captured = []
        renderer.tp.panel = lambda frame, rect, lines, **kwargs: captured.append((rect, lines))

        renderer._obstacles(img, result, reserved)

        expected_rects = _reference_labels(renderer, obstacles, 1280, 720, reserved)
        assert [rect[:2] for rect, _ in captured] == expected_rects
        assert len(captured) == count
        assert [lines[1][2] for _, lines in captured] == [ob.distance_display_text for ob in obstacles[:count]]
        assert all(0 <= rect[0] <= rect[2] <= 1280 and 0 <= rect[1] <= rect[3] <= 720
                   for rect, _ in captured)
