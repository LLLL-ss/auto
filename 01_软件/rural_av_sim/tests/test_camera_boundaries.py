"""Control must depend on RGB evidence and its time, independent of launch profile."""
import numpy as np
import pytest

from ruralav import config
from ruralav.pipeline import _anchor_obstacles, _guidance_obstacles
from ruralav.types import Obstacle, RoadGeometry, RoadGuidanceOutput
from ruralav.vehicle import protocol
from test_camera_stop_stability import PROFILES, profile
from test_recovery_link_road_loss import camera_link
from test_vehicle_link import fresh_camera_frame
from tools import compare_camera_profiles


def _observation(link, index, captured, advice):
    frame = fresh_camera_frame(index, index * .05, advice, angle=0., kmh=7.)
    frame.prediction.speed_source = ("carla_telemetry" if config.carla_live_vehicle(link.options)
                                     else "live_operator")
    frame.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, restart_path_verified=True)
    frame.lane_capture_time = captured
    return frame


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("captured", [9.85, 9.90])
def test_reordered_clear_exposure_cannot_override_more_recent_caution(tmp_path, path, captured):
    link = camera_link(path, tmp_path, "rolling", speed=7.)
    link.update(_observation(link, 1, 9.90, "SLOW"))
    assert link.target.mode == "slow"
    original = link.target
    sent_at = link.controller._target_time
    link.update(_observation(link, 2, captured, "CRUISE"))
    assert link.target is original and link.controller._target_time == sent_at
    assert not link.controller.stopping(10.)
    link.update(_observation(link, 3, 9.95, "CRUISE"))
    assert link.target.mode == "cruise"


@pytest.mark.parametrize("path", PROFILES)
def test_emergency_upgrade_on_same_exposure_wins_over_deduplication(tmp_path, path):
    link = camera_link(path, tmp_path, "rolling", speed=7.)
    link.update(_observation(link, 1, 9.9, "WAIT"))
    link.update(_observation(link, 1, 9.9, "STOP"))
    assert link.controller.poll(10.) is protocol.EMERGENCY_STOP


def test_legacy_simulator_flag_cannot_exclude_a_current_in_path_obstacle():
    ob = Obstacle(2, "object", .94, (310., 220., 350., 381.), x_m=2.)
    ob.carla_road_cover = True
    guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True,
                                  polygon_px=np.array([[205., 475.], [290., 235.],
                                                       [350., 235.], [448., 475.]]))
    assert _guidance_obstacles(RoadGeometry(), [ob], None) == [ob]
    assert _anchor_obstacles([ob], guidance, None, None, None, None, None, set()) == [ob.box]
    assert ob.in_corridor


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("bottom_glint", [False, True])
@pytest.mark.parametrize("lens", [None, (0, 97, 135), (75, 112, 134), (225, 225, 225)])
def test_dark_panel_with_reflected_border_preserves_actual_stop_aperture(path, bottom_glint, lens):
    from ruralav.perception.traffic_light import TrafficLightRecognizer
    from test_traffic_light import light

    image = np.full((480, 640, 3), 55, np.uint8)
    # A pale exterior stripe falls under the HSV threshold beside the
    # detector's edge. Padding and a bottom glint can join into a blob.
    patch = image[160:184, 270:288]
    patch[2:-2, 2:-2] = 28
    patch[7:15, 0:2] = (80, 105, 115)
    patch[9:14, 2] = (82, 115, 130)
    patch[-2:, 1:8] = (82, 115, 130)
    if bottom_glint:
        patch[-3, 2:8] = 235
    if lens:
        patch[12, 9] = lens
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    box = light((272, 162, 286, 182), .23)
    signal = reader.update(image, [box], 0.)
    assert signal.raw_state == ("yellow" if lens else "none")


@pytest.mark.parametrize("path", PROFILES)
def test_low_score_tall_amber_panel_is_not_an_arrow_signal(path):
    from ruralav.perception.traffic_light import classify_lamp

    image = np.full((480, 640, 3), 55, np.uint8)
    x, y, width, height = 408, 153, 20, 48
    panel = image[y:y + height, x:x + width]
    # A billboard edge can form a tall, sparse amber blob that the shape
    # classifier otherwise calls an arrow. Its colour spans a panel edge,
    # with no compact aperture in a dark housing.
    panel[9:35, :5] = (0, 180, 220)
    panel[28:35, 5:10] = (0, 180, 220)
    options = profile(path)["obstacles"]["traffic_lights"]
    assert classify_lamp(image, (x, y, x + width, y + height), options, .217)[0] == "off"


@pytest.mark.parametrize("key", ["crosswalk_only", "crosswalk", "blocker_kind", "observation_age_s",
                                 "turning", "unresolved_amber", "guidance_age_s"])
def test_parity_rejects_same_advice_with_different_safety_evidence(key):
    from tools.benchmark_pipeline import compare
    from test_camera_decision_audit import frame
    before = frame("none", 0., False, "red")
    after = frame("none", 0., False, "red")
    before["trace"][0][key] = False
    after["trace"][0][key] = True
    assert not compare_camera_profiles.matches_reference(compare(before, after))


def test_profile_comparison_includes_switches_from_each_playback_preset():
    profiles = dict(compare_camera_profiles.profiles(config.load_config(), "cpu", 7., include_presets=True))
    for name in ("fast_to_camera", "accurate_to_camera"):
        assert name in profiles
        cfg = profiles[name]
        assert cfg["live"]["active"] and not cfg["vehicle"]["enabled"]
        assert cfg["vehicle"]["transport"]["dry_run"]
        for key in ("segmentation", "obstacles", "advisory", "steering_wheel"):
            assert cfg[key] == profiles["camera_preview"][key]


def test_packaged_planner_can_describe_camera_stops_without_simulator_modules(monkeypatch):
    import sys
    from ruralav.planning.advisory import stop_place_text
    from ruralav.types import StopTarget
    monkeypatch.setitem(sys.modules, "ruralav.carla_camera", None)
    try:
        note = stop_place_text(StopTarget("stop_line", 3.5))
    except ImportError:
        pytest.fail("A camera stop required the simulator adapter")
    assert "3.5" in note and "地图" not in note
