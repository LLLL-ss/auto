"""R1-3 复现：throttle.released < 254 被配置接受，停车/刹车等待/松油门路径发出非 254 的油门值。"""
import copy, inspect, os, sys, tempfile
ROOT = r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim"
sys.path.insert(0, ROOT)
import yaml
from ruralav import config as cfg
from ruralav.config import load_config
from ruralav.vehicle import protocol
from ruralav.vehicle.controller import DriveTarget, VehicleController
from ruralav.vehicle.simulator import SimulatedVehicle

print("load_config signature:", inspect.signature(load_config))
with open(os.path.join(ROOT, "configs", "default.yaml"), encoding="utf-8") as f:
    raw = yaml.safe_load(f)

def try_released(value, cruise=None, slow=None):
    data = copy.deepcopy(raw)
    g = data["vehicle"]["throttle"]
    g["released"] = value
    if cruise is not None: g["cruise"] = cruise
    if slow is not None: g["slow"] = slow
    fd, path = tempfile.mkstemp(suffix=".yaml"); os.close(fd)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True)
    try:
        c = load_config(path)
        print(f"ACCEPTED released={value} cruise={g['cruise']} slow={g['slow']}")
        return c
    except Exception as e:
        print(f"REJECTED released={value}: {type(e).__name__}: {e}")
        return None
    finally:
        os.remove(path)

class Bench:
    def __init__(self, options):
        self.c, self.v = VehicleController(options), SimulatedVehicle()
        self.t, self.sent = 0., []
    def run(self, seconds, target=None):
        end = self.t + seconds
        while self.t < end - 1e-9:
            if target is not None: self.c.set_target(target, self.t)
            cmd = self.c.poll(self.t)
            if cmd is not None:
                if cmd is not protocol.STATUS_POLL: self.sent.append(cmd.text)
                self.v.handle(cmd.text, self.t); self.c.sent(self.t)
            self.t = round(self.t + .01, 6)
        return self

try_released(255)
for rel, cr, sl in ((220, None, None), (150, 150, 150)):
    c = try_released(rel, cr, sl)
    if c is None: continue
    opts = c["vehicle"]
    # 1) 起始 hold（启用自动输出后第一件事：松油门并刹车）
    b = Bench(opts); b.c.engage(0.)
    b.run(.5, DriveTarget("hold", 0., "停车等待"))
    print(f"[released={rel}] initial/hold:", b.sent[:4])
    # 2) 起步巡航后转 hold、coast、disengage
    for mode in ("hold", "coast"):
        b = Bench(opts); b.c.engage(0.); b.run(5., DriveTarget("cruise", 0., "正常"))
        mark = len(b.sent)
        b.run(2., DriveTarget(mode, 0., mode))
        print(f"[released={rel}] cruise->{mode}:", b.sent[mark:mark+4], "sim throttle=", getattr(b.v, 'throttle', '?'), "brake=", getattr(b.v, 'brake', '?'))
    b = Bench(opts); b.c.engage(0.); b.run(5., DriveTarget("cruise", 0., "正常"))
    mark = len(b.sent)
    b.c.disengage(b.t) if 'disengage' in dir(b.c) else None
    b.run(3.)
    print(f"[released={rel}] disengage/park:", b.sent[mark:mark+5], "sim throttle=", getattr(b.v, 'throttle', '?'))
