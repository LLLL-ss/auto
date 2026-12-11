"""R1-1 复现：急停锁定期间人工指令仍被接受并发出。"""
import sys
sys.path.insert(0, "D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav.config import load_config
from ruralav.vehicle import protocol
from ruralav.vehicle.controller import VehicleController

c = VehicleController(load_config()["vehicle"])
t = 0.0
sent = []

def pump(until):
    global t
    while t < until:
        cmd = c.poll(t)
        if cmd is not None:
            sent.append(cmd.text)
            c.sent(t)
        t += 0.05

c.emergency_stop(t)
pump(1.0)
print("after estop: latched=", c.estop_latched, "busy=", c.busy, "sent=", sent)
# 面板 341 行启用条件：usable and not engaged and not busy（不看 estop_latched）
print("panel manual enabled (usable assumed):", (not c.engaged) and (not c.busy))
sent.clear()
for text in ("D249", "C200"):
    try:
        c.send_manual(protocol.raw(text))
        print("accepted", text)
    except RuntimeError as e:
        print("rejected", text, e)
pump(t + 3.0)
print("latched=", c.estop_latched, "motion=", c.motion, "gear=", c.gear, "throttle=", c.throttle)
print("sent while latched:", sent)
