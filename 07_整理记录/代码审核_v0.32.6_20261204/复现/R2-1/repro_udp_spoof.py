"""R2-1 复现：UDP 直连下，任意来源的数据报都被当作车辆回传。

阶段 A（3 s）：模拟车正常回传 AT+STA。
阶段 B（5 s）：模拟车静默（断电，不发 ICMP），无伪造 -> 期望 lost（对照）。
阶段 C（5 s）：第三个套接字每 0.5 s 向本机发送端口发伪造包 -> 观察是否翻回 online。
阶段 D：复位后重做 A，再静默同时伪造（不经过 B）-> 观察 NO_ANSWER 是否永不触发。
"""
import socket, sys, threading, time, copy
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav.config import load_config
from ruralav.vehicle.link import VehicleLink

LOG = r"D:/codex_paper/自动驾驶项目/07_整理记录/代码审核_v0.32.6_20261204/复现/R2-1/logs"


def run(spoof_from_start: bool):
    car = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    car.bind(("127.0.0.1", 0)); car.settimeout(.1)
    port = car.getsockname()[1]
    state = {"reply": True, "stop": False, "rx": 0}

    def car_loop():
        while not state["stop"]:
            try:
                data, addr = car.recvfrom(4096)
            except (socket.timeout, OSError):
                continue
            state["rx"] += 1
            if state["reply"]:
                car.sendto(b"STA OK\r\n", addr)
    threading.Thread(target=car_loop, daemon=True).start()

    cfg = copy.deepcopy(load_config())
    t = cfg["vehicle"]["transport"]
    t.update(kind="udp", host="127.0.0.1", port=port, dry_run=False)
    link = VehicleLink(cfg, log_dir=LOG)
    link.connect()
    spoof = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    spoofing = {"on": False}

    def spoof_loop():
        while not state["stop"]:
            s = link.transport.sock
            if spoofing["on"] and s is not None:
                try:
                    spoof.sendto(b"SPOOFED STATUS OK", ("127.0.0.1", s.getsockname()[1]))
                except OSError:
                    pass
            time.sleep(.5)
    threading.Thread(target=spoof_loop, daemon=True).start()

    def watch(label, seconds):
        seen = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            snap = link.snapshot()
            item = (snap["connection"], snap["error"][:30], snap["last_reply"][:20])
            if not seen or seen[-1] != item:
                seen.append(item)
            time.sleep(.1)
        print(f"[{label}] 状态序列: {seen}")

    watch("A 车辆正常回传", 3)
    print("本机发送端口:", link.transport.sock.getsockname())
    state["reply"] = False
    if spoof_from_start:
        spoofing["on"] = True
        watch("D 车辆静默 + 伪造包（8 s）", 8)
    else:
        watch("B 车辆静默，无伪造（对照）", 5)
        spoofing["on"] = True
        watch("C 车辆仍静默，开始伪造", 5)
    print("模拟车共收到数据报:", state["rx"], " sent:", link.snapshot()["sent"])
    state["stop"] = True
    link.close(timeout_s=1.)
    car.close(); spoof.close()


print("=== 运行 1：静默后伪造（恢复翻转） ===")
run(False)
print("=== 运行 2：静默同时伪造（中断不被发现） ===")
run(True)
