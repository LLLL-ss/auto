"""Offline regressions for the no-navigation camera-lane overlay."""
import numpy as np

from ruralav.config import load_config
from ruralav.types import FrameResult, RoadGeometry, RoadGuidanceOutput, SteeringOutput
from ruralav.viz.render import C_CENTER, DEFAULT_LAYERS, Renderer


def result_with_distinct_visual_and_lane_centers():
    rows = np.linspace(440., 270., 35)
    lane_center = np.column_stack((320. + .0035 * (440. - rows) ** 2, rows))
    offset = np.column_stack((np.full(len(rows), 28.), np.zeros(len(rows))))
    polygon = np.vstack((lane_center - offset, (lane_center + offset)[::-1]))
    forward = np.linspace(2.25, 12., len(rows))
    guidance = RoadGuidanceOutput(source="carla_local_lane", valid=True, center_ground=np.column_stack((forward, np.zeros(len(rows)))),
                                  polygon_px=polygon, distance_m=12., lookahead_m=7.)
    visual_center = np.column_stack((np.full(20, 470.), np.linspace(430., 270., 20)))
    road = RoadGeometry(status="ok", center_px=visual_center)
    return FrameResult(0, 0., road, SteeringOutput(), road_guidance=guidance)


def draw(*, corridor, centerline):
    image = np.full((480, 640, 3), 40, np.uint8)
    layers = dict.fromkeys(DEFAULT_LAYERS, False)
    layers.update(corridor=corridor, centerline=centerline)
    return Renderer(load_config()).draw(image, result_with_distinct_visual_and_lane_centers(), layers)


def test_local_lane_centerline_layer_uses_road_center_when_corridor_is_hidden():
    output = draw(corridor=False, centerline=True)
    marked = np.all(output == C_CENTER, axis=2)
    assert marked.sum() > 50
    assert np.any(marked[310:420, 465:476])
    assert not np.any(marked[397:403, 320:332])


def test_local_lane_corridor_does_not_force_a_centerline_when_the_layer_is_disabled():
    output = draw(corridor=True, centerline=False)
    marked = np.all(output == C_CENTER, axis=2)
    assert marked.sum() < 60
    assert not np.any(marked[397:403, 320:332])
    assert np.any(output != 40)


def test_local_lane_corridor_and_centerline_use_only_road_center():
    output = draw(corridor=True, centerline=True)
    marked = np.all(output == C_CENTER, axis=2)
    assert np.any(marked[310:420, 465:476])
    assert not np.any(marked[397:403, 320:332])
