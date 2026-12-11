# R1-2 复现：advisory_map 把 STOP/WAIT 映射为巡航能否通过校验，映射后车辆目标是什么
import copy, sys, types
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav.config import load_config, validate_vehicle, ConfigError
from ruralav.vehicle.mapping import target_from_result

base = load_config()
for state, mode in (("STOP", "cruise"), ("STOP", "coast"), ("WAIT", "cruise"), ("PASS", "cruise"), ("LOST", "cruise")):
    cfg = {"vehicle": copy.deepcopy(base["vehicle"])}
    cfg["vehicle"]["advisory_map"][state] = mode
    try:
        validate_vehicle(cfg)
        verdict = "accepted"
    except ConfigError as e:
        verdict = f"rejected: {e}"
    result = types.SimpleNamespace(
        advisory=types.SimpleNamespace(state=state),
        steering_wheel_turn=None,
        prediction=types.SimpleNamespace(raw_speed_mps=30 / 3.6))
    target = target_from_result(result, cfg["vehicle"], 16.)
    print(f"{state}->{mode}: validate {verdict}; DriveTarget mode={target.mode} reason={target.reason if hasattr(target,'reason') else target}")
