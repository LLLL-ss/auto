"""Causal OSD identities distinguish held rows from independent evidence."""
import math

from ruralav.speed import SpeedSource


def test_speed_sample_identity_obeys_causality_and_expiry(tmp_path):
    path = tmp_path / "osd.csv"
    path.write_text("t_s,speed_kmh\n1,36\n2,36\n3,7.56\n", encoding="utf-8")
    cfg = {"speed": {"source": "osd_csv", "osd_csv": str(path), "constant_kmh": 30.},
           "prediction": {"speed_source": "osd_csv", "speed_max_age_s": .5}}
    speed = SpeedSource(cfg)
    assert speed.observation_key_at(.9) is None
    assert speed.observation_key_at(1.) == 1.
    assert speed.observation_key_at(1.4) == 1.
    assert speed.observation_key_at(1.6) is None
    # Same speed value, independent observation.
    assert speed.observed_at(1.)[0] == speed.observed_at(2.)[0]
    assert speed.observation_key_at(2.) == 2.
    assert speed.observation_key_at(3.) == 3.
    assert speed.observation_key_at(math.nan) is None


def test_assumed_constant_speed_has_no_observation_identity():
    speed = SpeedSource({"speed": {"source": "constant", "constant_kmh": 30.},
                         "prediction": {"speed_source": "constant"}})
    assert speed.observation_key_at(1.) is None
