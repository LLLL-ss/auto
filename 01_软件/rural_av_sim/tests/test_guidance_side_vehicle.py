import numpy as np
import cv2
from dataclasses import replace

from ruralav.geometry.camera import CameraModel
from ruralav.perception.side_opening import SideOpening
from ruralav.pipeline import _guidance_road_and_occlusion, _side_vehicle_outside_guidance
from ruralav.types import Obstacle, RoadGeometry, RoadGuidanceOutput


def _scene():
    camera = CameraModel(1280, 720, 650., 650., 640., 360., .14, 0.,
                         height_m=1.5, calibrated=True)
    x = np.linspace(5., 25., 401)
    centre = np.c_[x, np.zeros_like(x)]
    normal = np.tile([[0., 1.]], (len(x), 1))
    left, right = centre + 3.*normal, centre - 3.*normal
    polygon = np.vstack((left, right[::-1]))
    pixels = np.column_stack(camera.ground_to_image(*polygon.T))
    mask = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mask, [np.rint(pixels).astype(np.int32)], 1)
    road = RoadGeometry(status="ok", confidence=.9, unit="m", ref_ground=centre,
                        center_ground=centre, path_camera=camera, support_mask=mask)
    return camera, road


def _vehicle(camera, lateral, *, source="detector"):
    u, v = camera.ground_to_image([10.], [lateral])
    box = (float(u[0]-24.), float(v[0]-60.), float(u[0]+24.), float(v[0]))
    return Obstacle(1, "car", .9, box, detection_source=source)


def test_side_vehicle_does_not_make_current_pavement_look_missing():
    camera, road = _scene()
    side = _vehicle(camera, 2.2)
    assert _side_vehicle_outside_guidance(side, road, camera, {"width_m": 1.8}, 1.5)
    filtered, _ = _guidance_road_and_occlusion(
        road, road.support_mask, None, [side], 1280, 720,
        projection=camera, vehicle={"width_m": 1.8}, selfcal_height=1.5)
    assert np.array_equal(filtered.support_mask, road.support_mask)


def test_narrow_box_wholly_outside_image_centre_is_a_passing_flank():
    camera, road = _scene()
    # A close vehicle at the right edge can project across the fitted path
    # after clipping.  Its fresh detector box still stays wholly in the
    # adjacent image lane and must not erase the ego pavement.
    side = Obstacle(2, "motorcycle", .9, (1100., 238., 1279., 405.))
    assert _side_vehicle_outside_guidance(side, road, camera, {"width_m": 1.8}, 1.5)


def test_central_vehicle_still_removes_pavement_support():
    camera, road = _scene()
    lead = _vehicle(camera, 0.)
    assert not _side_vehicle_outside_guidance(lead, road, camera, {"width_m": 1.8}, 1.5)
    filtered, _ = _guidance_road_and_occlusion(
        road, road.support_mask, None, [lead], 1280, 720,
        projection=camera, vehicle={"width_m": 1.8}, selfcal_height=1.5)
    assert np.count_nonzero(filtered.support_mask) < np.count_nonzero(road.support_mask)


def test_narrow_motorcycle_beyond_measured_road_edge_is_a_flank():
    camera, road = _scene()
    road = replace(road,
                   rows_v=np.array([200., 260., 320., 380.]),
                   left_u=np.array([80., 120., 160., 200.]),
                   right_u=np.array([500., 520., 540., 560.]))
    side = Obstacle(3, "motorcycle", .9, (570., 220., 606., 260.))
    assert _side_vehicle_outside_guidance(side, road, camera, {"width_m": 1.8}, 1.5)


def test_motorcycle_touching_measured_road_edge_stays_a_safety_obstacle():
    camera, road = _scene()
    road = replace(road,
                   rows_v=np.array([200., 260., 320., 380.]),
                   left_u=np.array([80., 120., 160., 200.]),
                   right_u=np.array([500., 520., 540., 560.]))
    central = Obstacle(4, "motorcycle", .9, (470., 220., 520., 260.))
    assert not _side_vehicle_outside_guidance(central, road, camera, {"width_m": 1.8}, 1.5)


def test_optical_flow_side_box_remains_conservative():
    camera, road = _scene()
    side = _vehicle(camera, 2.2, source="optical_flow")
    assert not _side_vehicle_outside_guidance(side, road, camera, {"width_m": 1.8}, 1.5)


def test_passing_vehicle_cannot_confirm_side_opening():
    from test_side_opening import OPENING

    detector = SideOpening()
    side = Obstacle(1, "car", .9, (0., 210., 140., 330.))
    guidance = RoadGuidanceOutput()
    assert not detector.update(OPENING, .4, 0., guidance, [side], 640.)
    assert not detector.update(OPENING, .4, .1, guidance, [side], 640.)
    assert not detector.update(OPENING, .4, .2, guidance, [side], 640.)


def test_empty_projection_clears_old_occupancy_then_planned_path_checks_the_contact_again():
    from types import SimpleNamespace
    from ruralav.perception.obstacles import assign_zones
    from ruralav.pipeline import _anchor_obstacles
    side = Obstacle(7, "car", .9, (90., 210., 210., 350.), in_corridor=True)
    assign_zones([side], None, 240., 480, .2, .55, parametric=True)
    assert not side.in_corridor
    paint = np.array([[230., 460.], [280., 255.], [360., 255.], [410., 460.]])
    lane = SimpleNamespace(band=paint, separated={id(side)}, contact_span=lambda *_: (90., 185.))
    marked = RoadGuidanceOutput(valid=True, source="painted_lane", polygon_px=paint)
    assert not _anchor_obstacles([side], marked, None, lane, marked, None, None, set())
    turning = replace(marked, polygon_px=paint-[160., 0.])
    assert _anchor_obstacles([side], turning, None, lane, marked, None, None, set()) == [side.box]
    assert side.in_corridor


def test_current_follower_cut_in_and_pedestrian_override_stale_flank_labels():
    from ruralav.config import load_config
    from ruralav.pipeline import _anchor_obstacles
    from ruralav.planning.advisory import AdvisoryFSM
    path = np.array([[220., 460.], [280., 255.], [360., 255.], [420., 460.]])
    road = RoadGeometry(status="ok")
    g = RoadGuidanceOutput(valid=True, polygon_px=path)
    side = Obstacle(2, "car", .9, (0., 210., 145., 360.), lane_outside=True)
    for name, start in (("car", 285.), ("car", 190.), ("person", 295.)):
        obj = Obstacle(3, name, .9, (start, 200., start+120., 360.), x_m=2., zone="near",
                       lane_outside=True, edge_flank=True)
        _anchor_obstacles([side, obj], g, None, None, None, None, None, set())
        assert obj.in_corridor and not side.in_corridor
        fsm = AdvisoryFSM(load_config())
        adv = fsm.update(road, [side, obj], 0., True, speed_mps=2.)
        assert (adv.state, adv.blocker_kind, adv.blocker_index) == ("STOP", "corridor", 1)
        held = fsm.update(road, [side], .1, True, speed_mps=2.)
        assert held.blocker_index is None and not held.blocker_kind


def test_nearest_real_object_identified_without_corridor_and_never_a_flank():
    from ruralav.config import load_config
    from ruralav.planning.advisory import AdvisoryFSM
    objs = [Obstacle(i, "car", .9, (220., 202., 365., 350.), distance_m=d, distance_forward_m=d,
                     distance_lateral_m=.2, lane_outside=i == 0) for i, d in enumerate((1., 4., 2.))]
    adv = AdvisoryFSM(load_config()).update(RoadGeometry(status="ok"), objs, .1, True,
                                            speed_mps=2., corridor_available=False)
    assert (adv.state, adv.blocker_kind, adv.blocker_index) == ("WAIT", "ahead", 2)
