import sys
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import numpy as np
from ruralav.config import load_config, ConfigError
from ruralav.perception.reference_offset import reference_fraction_from_left
for r in (0.25, 0.6, 0.8, 1.0, -0.9):
    try:
        cfg = load_config(overrides={"reference_path": {"mode": "keep_right", "offset_ratio": r}})
        frac = reference_fraction_from_left(cfg)
        # approach_path.py:107-108 formula, straight path along +x, normal=+y(left), width=4
        w = 4.; n = np.array([0., 1.]); p = np.array([5., 0.])
        left = p + (.5 + r) * w * n; right = p - (.5 - r) * w * n
        print(f"ratio={r}: load_config OK, fraction_from_left={frac:.2f}, ref_y=0, left_y={left[1]:+.2f}, right_y={right[1]:+.2f}, right_on_wrong_side={right[1] > 0}")
    except ConfigError as e:
        print(f"ratio={r}: ConfigError {e}")
