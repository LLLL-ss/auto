"""Check range provenance at the point a visually closed cover could permit travel."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.perception.motion import VisualMotionTracker
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import VisualMotion
from test_roaming_modes import PROFILES, replay  # noqa: F401 - shared offline fixture
from test_shared_cover_review import exposure


@pytest.mark.parametrize("path", PROFILES)
def test_visible_cover_requires_its_own_current_range(replay, monkeypatch, path):
    motion = VisualMotion(valid=True, direction="straight", yaw_rate_deg_s=0., sd_rate_deg_s=.02,
                          n_tracks=150, n_inliers=130, confidence=.9, observation_dt_s=.228)
    monkeypatch.setattr(VisualMotionTracker, "update", lambda *_a, **_k: replace(motion))
    original = ObstacleRanger.update
    # Keep identical visual tests and scene geometry. Change only the range available to planning.
    cases = {
        5: dict(distance_status="conflict", distance_conflict=True),
        6: dict(distance_status="low", distance_source="track_predicted", distance_observation_m=math.nan),
        7: dict(distance_borrowed=True, distance_observation_m=math.nan),
        8: dict(distance_status="low", distance_observation_m=math.nan),
        9: dict(distance_status="low"),
    }

    def ranges(self, objects, t, depth):
        original(self, objects, t, depth)
        for ob in objects:
            assert ob.distance_valid and math.isfinite(ob.distance_observation_m)
            for name, value in cases[round(t/.228)].items():
                setattr(ob, name, value)

    monkeypatch.setattr(ObstacleRanger, "update", ranges)
    mask = np.zeros((240, 320), np.float32)
    mask[124:211] = 1.
    frames = []
    for i in range(10):
        image, box = exposure(7.6-i*.456)
        frames.append((image, [(17, "object", .35, box)] if i >= 5 else [], "none"))
    trace = replay(path, mask, frames, speed_kmh=7.2)
    for i in (5, 6, 7, 8):
        result = trace[i]
        assert result.advisory.state in ("WAIT", "STOP"), (i, result.advisory.reason)
        assert "井盖" not in result.obstacles[0].clear_note
    assert "冲突" in trace[5].advisory.reason
    # One good observation can restore the label, but the prior STOP
    # still requires its normal sequence of clearance observations.
    assert trace[9].obstacles[0].clear_kind == "low" and "井盖" in trace[9].obstacles[0].clear_note
    if trace[8].advisory.state == "STOP":
        assert trace[9].advisory.state == "STOP"
