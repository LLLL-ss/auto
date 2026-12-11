"""Reject invalid response limits before constructing a live pipeline."""
import math

import pytest

from ruralav.config import ConfigError, load_config


@pytest.mark.parametrize("path,options", [
    ("steering_wheel", {"mode": "future"}),
    ("steering_wheel", {"corridor_control": []}),
    ("steering_wheel", {"corridor_control": {"enabled": "yes"}}),
    ("steering_wheel", {"corridor_control": {"return_tau_s": math.nan}}),
    ("steering_wheel", {"corridor_control": {"return_rate_limit_deg_s": 0}}),
    ("steering_wheel", {"corridor_control": {"min_lookahead_m": 20., "max_lookahead_m": 3.}}),
    ("steering_wheel", {"corridor_control": {"straight_enter_deg": 7., "straight_exit_deg": 8.}}),
    ("prediction", {"response": []}),
    ("prediction", {"response": {"enabled": "true"}}),
    ("prediction", {"response": {"turn_tau_s": 0.}}),
    ("prediction", {"response": {"straight_confirm_s": math.inf}}),
    ("prediction", {"response": {"aggregation_window_s": True}}),
    ("prediction", {"response": {"wiper_consensus_span_s": math.nan}}),
    ("prediction", {"response": {"wiper_consensus_window_s": 0.}}),
    ("prediction", {"response": {"wiper_consensus_relative_spread": True}}),
    ("prediction", {"response": {"wiper_consensus_relative_spread": 2.}}),
    ("prediction", {"response": {"wiper_consensus_span_s": .3, "wiper_consensus_window_s": .1}}),
])
def test_invalid_corridor_configuration_is_rejected(path, options):
    with pytest.raises(ConfigError):
        load_config(overrides={path: options})


def test_default_fast_and_cpu_profiles_share_corridor_mode_and_straight_band():
    for path in (None, "configs/fast.yaml", "configs/cpu.yaml"):
        cfg = load_config(path)
        assert cfg["steering_wheel"]["mode"] == "corridor"
        assert cfg["steering_wheel"]["corridor_control"]["straight_exit_deg"] == 8.
        assert cfg["steering_wheel"]["corridor_control"]["straight_enter_deg"] == 10.
        assert cfg["prediction"]["response"]["enabled"] is True
