"""Writes 10_signal_distance_memory.json: the lights stay where they were while their size cannot be measured."""
import json
from pathlib import Path

advisory = [
    dict(old="""        self.release_now = False
        self.right_active = False

    def _right_heading(""",
         new="""        self.release_now = False
        self.right_active = False
        self.light_memory = None

    def _right_heading("""),
    dict(old="""        cand = self._signal(signal, speed_mps, known, moving, turning_right, bypass) if self.signal_enabled else None
""",
         new="""        cand = (self._signal(signal, speed_mps, known, moving, turning_right, bypass, t)
                if self.signal_enabled else None)
"""),
    dict(old="""    def _signal(self, signal, speed_mps, known, moving, turning_right=(False, 0.), bypass=""):
        if signal is None or not getattr(signal, "enabled", False) or signal.state not in ("red", "yellow"):
            self.right_active = False
            return None
""",
         new="""    def _light_distance(self, signal, speed_mps: float, t: float) -> tuple[float, bool]:
        \"\"\"(distance to the lights in metres, whether it is carried over from an earlier estimate).

        The lamp-size estimate ends a moment before the held light state does. The lights are then still
        where they were, less the distance driven since; only lights whose distance was never estimated
        are unknown.
        \"\"\"
        measured = signal.light_distance_m
        if math.isfinite(measured):
            self.light_memory = (t, measured)
            return measured, False
        if self.light_memory is None:
            return math.nan, False
        seen, distance = self.light_memory
        if not 0. <= t-seen <= .5:
            self.light_memory = None            # frames further apart are not one approach
            return math.nan, False
        if math.isfinite(speed_mps):
            distance = max(distance-max(speed_mps, 0.)*(t-seen), 0.)
        self.light_memory = (t, distance)
        return distance, True

    def _signal(self, signal, speed_mps, known, moving, turning_right=(False, 0.), bypass="", t=math.nan):
        if signal is None or not getattr(signal, "enabled", False) or signal.state not in ("red", "yellow"):
            self.right_active = False
            self.light_memory = None
            return None
        light, carried = self._light_distance(signal, speed_mps, t)
"""),
    dict(old="""        close = located or (math.isfinite(signal.light_distance_m) and signal.light_distance_m <= self.right_light)
""",
         new="""        close = located or (math.isfinite(light) and light <= self.right_light)
"""),
    dict(old="""        elif math.isfinite(signal.light_distance_m):
            near = signal.light_distance_m <= max(self.signal_light_near, braking)
        else:
            near = True
""",
         new="""        elif math.isfinite(light):
            near = light <= max(self.signal_light_near, braking)
        else:
            near = True                         # no distance was ever estimated for these lights
"""),
    dict(old="""        far = f"，信号灯约 {signal.light_distance_m:.0f} m（按灯径估算）" if math.isfinite(signal.light_distance_m) else ""
""",
         new="""        basis = "按此前的灯径估算和已行驶距离推算" if carried else "按灯径估算"
        far = f"，信号灯约 {light:.0f} m（{basis}）" if math.isfinite(light) else ""
"""),
]

yaml = [
    dict(old="""    light_within_m: 60.0          # 未识别到停车位置时，改用信号灯估算距离判断远近
""",
         new="""    light_within_m: 60.0          # 未识别到停车位置时，改用信号灯估算距离判断远近；灯暂时量不到时沿用此前的估算值并扣除已行驶距离，从未估算过距离的灯按“已到路口”处理
"""),
]

spec = [dict(file="ruralav/planning/advisory.py", edits=advisory),
        dict(file="configs/default.yaml", edits=yaml)]
Path(__file__).with_name("10_signal_distance_memory.json").write_text(
    json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", sum(len(job["edits"]) for job in spec), "edits")
