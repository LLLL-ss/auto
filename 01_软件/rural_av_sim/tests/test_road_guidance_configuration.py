"""Validate road-guidance limits before constructing a live pipeline."""
import math

import pytest

from ruralav.config import ConfigError, load_config


@pytest.mark.parametrize("options", [None, [], "enabled", {"enabled": "yes"}, {"enabled": 1},
                                     {"allow_side_clipping": 1}])
def test_road_guidance_requires_mapping_and_boolean_enabled(options):
    with pytest.raises(ConfigError, match="road_guidance"):
        load_config(overrides={"road_guidance": options})


@pytest.mark.parametrize("field,value", [
    ("min_speed_mps", .1), ("min_confidence", 1.1), ("confirm_s", .05),
    ("min_length_m", 20.), ("preview_distance_m", 1.), ("lookahead_time_s", 0.),
    ("max_distance_m", 100.), ("width_m", .1), ("margin_m", -1.),
    ("max_lateral_adjustment_m", 4.), ("min_visible_height_ratio", 0.),
    ("confirm_s", math.nan), ("max_distance_m", math.inf),
    ("width_m", True), ("margin_m", None),
    ("ego_anchor_weight", -1.), ("near_connection_max_gap_m", math.nan),
])
def test_bad_numeric_guidance_limit_is_rejected(field, value):
    with pytest.raises(ConfigError, match="road_guidance\\." + field):
        load_config(overrides={"road_guidance": {field: value}})


@pytest.mark.parametrize("options", [
    {"min_length_m": 12., "max_distance_m": 10.},
    {"preview_distance_m": 12., "max_distance_m": 10.},
])
def test_guidance_distance_limits_have_consistent_order(options):
    with pytest.raises(ConfigError, match="road_guidance"):
        load_config(overrides={"road_guidance": options})


def test_fast_and_cpu_profiles_inherit_default_guidance():
    expected = load_config()["road_guidance"]
    assert expected["enabled"] is True
    assert expected["max_distance_m"] >= expected["min_length_m"]
    assert expected["preview_distance_m"] <= expected["max_distance_m"]
    for path in ("configs/fast.yaml", "configs/cpu.yaml"):
        assert load_config(path)["road_guidance"] == expected


def test_disabled_guidance_remains_an_explicit_valid_configuration():
    assert load_config(overrides={"road_guidance": {"enabled": False}})["road_guidance"]["enabled"] is False
