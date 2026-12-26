"""Unequal top-lens sampling must never substitute for a currently lit green pair."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import _red_faces, _stationary_change


@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("fault", ["clear", "shift", "red", "middle", "dark", "old_green",
                                   "missing_rim", "changed", "dim", "no_red", "glare"])
def test_mixed_row_lower_discs(mirror, fault):
    upper = [(303., 191.), (333., 191.5)]
    lower = [(303., 197.), (333., 197.)]
    old = np.full((480, 640, 3), 54, np.uint8)
    for x in (303, 333):
        old[192:196:3, x-1:x+1] = (8, 211, 242)
    now = old.copy()
    old[191, 302:304] = old[191, 332:334] = old[190, 303] = (87, 172, 254)
    now[196:198, 302:304] = now[196:198, 332:334] = (163, 254, 210)
    if fault == "shift":
        lower[0] = (304., 197.)
    elif fault == "red":
        now[191, 302] = (20, 83, 250)
    elif fault == "middle":
        now[193, 332:334] = (4, 205, 251)
    elif fault == "dark":
        now[196, 302:304] = 54
    elif fault == "old_green":
        old[196:198, 332:334] = (150, 244, 200)
    elif fault == "missing_rim":
        now[195, 332:334] = 54
    elif fault == "changed":
        now[190, 304] = 128
    elif fault == "dim":
        now[196:198, 302:304] = (132, 225, 191)
    elif fault == "no_red":
        old[191, 332:334] = 54
    elif fault == "glare":
        now[194, 303] = 255
    if mirror:
        old, now = old[:, ::-1].copy(), now[:, ::-1].copy()
        lower, upper = ([(640-x, y) for x, y in points] for points in (lower, upper))
    faces = _red_faces(old, upper)
    assert len(faces) == 2
    assert _stationary_change(now, faces, lower) == (fault == "clear")
