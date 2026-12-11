import sys, yaml
root = r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim"
sys.path.insert(0, root)
from ruralav.vehicle.controller import VehicleController
from ruralav.vehicle import protocol
cfg = yaml.safe_load(open(root + "/configs/default.yaml", encoding="utf-8"))["vehicle"]
c = VehicleController(cfg)
t = 0.0
c.emergency_stop(t)
sent = []
def drain(t):
    for _ in range(200):
        t += 0.6
        cmd = c.poll(t)
        if cmd is not None:
            sent.append(cmd.text); c.sent(t)
    return t
t = drain(t)
print("after estop: latched=", c.estop_latched, "busy=", c.busy, "sent=", sent)
sent.clear()
for txt in ("AT+D249", "AT+C200"):
    c.send_manual(protocol.raw(txt))
t = drain(t)
print("latched=", c.estop_latched, "sent while latched:", sent, "motion=", c.motion, "gear=", c.gear)
