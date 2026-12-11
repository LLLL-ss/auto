"""联调用的模拟车辆：按协议接收 AT 指令，显示车辆状态，并核对指令是否违反协议。

接入方式，可同时使用：
  python tools/sim_vehicle.py --relay 127.0.0.1:8080      以车辆身份用 TCP 注册到 yunweb 中继（AutoID:255），
                                                           接收中继转发的指令；网页 autoindex.html 也能控制它
  python tools/sim_vehicle.py --udp 8002                   像车载电脑一样在 UDP 端口直接接收指令
  python tools/sim_vehicle.py --udp 8002 --relay-udp 127.0.0.1:8080
                                                           另用 UDP 向中继注册；中继把指令发到本机 8002 端口
                                                           （yunweb.ini 须设 UDPPORT=8002）
  python tools/sim_vehicle.py --tcp 8002                   在 TCP 端口直接接收指令

只有 AT+STA 有回传，格式由本模拟器自定：STA G=挡位 Y=油门 X=刹车 T=转向 V=示意车速。
按 Ctrl+C 结束并给出协议核对结果；--duration 秒 到时自动结束。
"""
import argparse
import csv
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ruralav.vehicle import protocol  # noqa: E402
from ruralav.vehicle.simulator import SimulatedVehicle  # noqa: E402


class Station:
    """各接入方式共用一辆模拟车；指令逐行处理并记录。"""

    def __init__(self, log_path=None, quiet=False, every_status=False):
        self.vehicle, self.lock, self.quiet = SimulatedVehicle(), threading.Lock(), quiet
        self.every_status = every_status
        self.status_shown, self.status_hidden = None, 0      # 上一次显示的 AT+STA：(来源, 不含车速的状态)
        self.stop = threading.Event()
        self.writer = self.file = None
        if log_path:
            self.file = open(log_path, "w", encoding="utf-8-sig", newline="", buffering=1)
            self.writer = csv.writer(self.file)
            self.writer.writerow(("wall_time", "source", "command", "meaning", "state", "problem"))

    def say(self, text):
        if not self.quiet:
            print(f"{datetime.now():%H:%M:%S.%f}"[:-3] + "  " + text, flush=True)

    def handle(self, line, source):
        text = line.strip()
        if not text:
            return None
        with self.lock:
            before = len(self.vehicle.violations), len(self.vehicle.warnings)
            reply = self.vehicle.handle(text, time.monotonic())
            problems = self.vehicle.violations[before[0]:] + self.vehicle.warnings[before[1]:]
            command = protocol.parse(text)
            meaning = command.label if command else "无法识别"
            state = self.vehicle.status()
            # 控制端每秒查询一次状态来检查链路：状态没有变化的 AT+STA 不逐条显示（记录文件里照常逐条写）。
            shown = (source, state.rsplit(" V=", 1)[0])
            if command is protocol.STATUS and not problems and not self.every_status and shown == self.status_shown:
                self.status_hidden += 1
            else:
                more = f"（此前另有 {self.status_hidden} 条状态相同的 AT+STA 未显示）" if self.status_hidden else ""
                self.status_shown, self.status_hidden = shown if command is protocol.STATUS else None, 0
                self.say(f"{source:5s} {text:10s} {meaning:14s} | {state}{more}"
                         + "".join(f"\n{'':14s}! {p}" for p in problems))
            if self.writer:
                self.writer.writerow((datetime.now().isoformat(timespec="milliseconds"), source, text, meaning,
                                      state, "；".join(problems)))
        return reply

    def close(self):
        if self.file:
            self.file.close()


def lines_from(buffer: bytearray):
    """协议以 0x0D 结束，中继转发时是 0x0D 0x0A；两种都按一行处理。"""
    while True:
        cut = next((i for i, byte in enumerate(buffer) if byte in (13, 10)), -1)
        if cut < 0:
            return
        line = bytes(buffer[:cut]).decode("ascii", "replace")
        del buffer[:cut + 1]
        yield line


def serve_relay(station, host, port, auto_id):
    reported = False
    while not station.stop.is_set():
        try:
            with socket.create_connection((host, port), timeout=3) as sock:
                reported = False
                sock.sendall(f"AutoID:{auto_id}".encode("ascii"))
                sock.settimeout(.5)
                buffer, registered = bytearray(), False
                while not station.stop.is_set():
                    try:
                        data = sock.recv(4096)
                    except socket.timeout:
                        continue
                    if not data:
                        station.say(f"中继 {host}:{port} 断开了连接，重新注册")
                        break
                    buffer += data
                    for line in lines_from(buffer):
                        if line.strip() == "Connected":
                            registered = True
                            station.say(f"已在中继 {host}:{port} 注册为 AutoID:{auto_id}，等待指令")
                            continue
                        reply = station.handle(line, "relay")
                        if reply:
                            sock.sendall(reply.encode("ascii") + b"\r\n")
                    if not registered and buffer:
                        station.say(f"中继答复：{bytes(buffer)!r}")
        except OSError as exc:
            if not reported:
                station.say(f"连接中继 {host}:{port} 失败：{exc}；每 2 秒重试，连上后提示")
                reported = True
        station.stop.wait(2.)


def serve_udp(station, port, announce=None, auto_id="255"):
    """announce=(主机, 端口)：用 UDP 向中继注册。中继随后把指令发到本机的固定端口，
    即 yunweb.ini 里的 UDPPORT，须与这里监听的端口相同。"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("0.0.0.0", port))
        except OSError as exc:
            station.say(f"UDP {port} 端口无法监听（{exc}）；该接入方式未启用")
            return
        sock.settimeout(.5)
        station.say(f"UDP {port} 端口等待指令")
        announced = None
        relay_ip = None
        if announce:
            try:
                relay_ip = socket.gethostbyname(announce[0])
            except OSError:
                relay_ip = announce[0]
        while not station.stop.is_set():
            if announce and (announced is None or time.monotonic() - announced >= 30.):
                try:
                    sock.sendto(f"AutoID:{auto_id}".encode("ascii"), announce)
                    if announced is None:
                        station.say(f"已用 UDP 向中继 {announce[0]}:{announce[1]} 注册为 AutoID:{auto_id}"
                                    f"（中继的 UDPPORT 须为 {port}）")
                except OSError as exc:
                    station.say(f"向中继注册失败：{exc}")
                announced = time.monotonic()
            try:
                data, peer = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                continue
            # 直连的控制端在发指令的端口等回传；中继用临时端口发指令，却只在自己的监听端口收回传。
            # 同一台机器上两者地址相同、分不开，所以来自中继所在地址的指令两处都回。
            back = [peer] + ([announce] if announce and peer[0] == relay_ip else [])
            for line in data.decode("ascii", "replace").replace("\n", "\r").split("\r"):
                reply = station.handle(line, "udp")
                for address in back if reply else ():
                    sock.sendto(reply.encode("ascii") + b"\r\n", address)


def serve_tcp_client(station, sock):
    with sock:
        sock.settimeout(.5)
        buffer = bytearray()
        while not station.stop.is_set():
            try:
                data = sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            if not data:
                return
            buffer += data
            for line in lines_from(buffer):
                reply = station.handle(line, "tcp")
                if reply:
                    try:
                        sock.sendall(reply.encode("ascii") + b"\r\n")
                    except OSError:
                        return          # 控制端在收到回传之前断开了：这个连接到此为止，其他连接照常


def serve_tcp(station, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        try:
            server.bind(("0.0.0.0", port))
        except OSError as exc:
            station.say(f"TCP {port} 端口无法监听（{exc}）；该接入方式未启用")
            return
        server.listen(4)
        server.settimeout(.5)
        station.say(f"TCP {port} 端口等待连接")
        while not station.stop.is_set():
            try:
                client, _ = server.accept()
            except socket.timeout:
                continue
            threading.Thread(target=serve_tcp_client, args=(station, client), daemon=True).start()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--relay", metavar="主机:端口", help="注册到 yunweb 中继，例如 127.0.0.1:8080")
    p.add_argument("--auto-id", default="255", help="在中继注册的车辆编号（缺省 255）")
    p.add_argument("--udp", type=int, metavar="端口", help="在该 UDP 端口直接接收指令，例如 8002")
    p.add_argument("--relay-udp", metavar="主机:端口",
                   help="配合 --udp：用 UDP 向 yunweb 中继注册；中继的 yunweb.ini 须设 UDPPORT=上面的端口")
    p.add_argument("--tcp", type=int, metavar="端口", help="在该 TCP 端口直接接收指令，例如 8002")
    p.add_argument("--log", help="把收到的指令写入该 CSV（必须是新文件）")
    p.add_argument("--duration", type=float, help="运行这么多秒后自动结束")
    p.add_argument("--quiet", action="store_true", help="不逐条显示，只在结束时给出核对结果")
    p.add_argument("--every-status", action="store_true",
                   help="逐条显示每一个 AT+STA（缺省：状态没有变化的定时查询不重复显示）")
    a = p.parse_args(argv)
    if not (a.relay or a.udp or a.tcp):
        p.error("至少指定 --relay、--udp、--tcp 之一")
    if a.relay_udp and not a.udp:
        p.error("--relay-udp 需要同时用 --udp 指定接收指令的端口")
    if a.log and Path(a.log).exists():
        p.error(f"记录文件已存在：{a.log}")

    def endpoint(text):
        host, _, port = text.rpartition(":")
        return host or "127.0.0.1", int(port)

    station = Station(a.log, a.quiet, a.every_status)
    jobs = []
    if a.relay:
        jobs.append((serve_relay, (station, *endpoint(a.relay), a.auto_id)))
    if a.udp:
        jobs.append((serve_udp, (station, a.udp, endpoint(a.relay_udp) if a.relay_udp else None, a.auto_id)))
    if a.tcp:
        jobs.append((serve_tcp, (station, a.tcp)))
    threads = [threading.Thread(target=fn, args=args, daemon=True) for fn, args in jobs]
    for thread in threads:
        thread.start()
    try:
        deadline = None if a.duration is None else time.monotonic() + a.duration
        while deadline is None or time.monotonic() < deadline:
            time.sleep(.1)
    except KeyboardInterrupt:
        pass
    station.stop.set()
    for thread in threads:
        thread.join(timeout=3)
    vehicle = station.vehicle
    print(f"共收到 {len(vehicle.received)} 条指令；协议核对：{len(vehicle.violations)} 项违规，"
          f"{len(vehicle.warnings)} 项提醒。最终状态：{vehicle.status()}")
    for line in vehicle.violations + vehicle.warnings:
        print("  " + line)
    station.close()
    return 1 if vehicle.violations else 0


if __name__ == "__main__":
    sys.exit(main())
