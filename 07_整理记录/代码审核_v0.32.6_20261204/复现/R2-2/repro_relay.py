"""R2-2 复现：假中继返回超大 Content-Length / 慢速滴字节，看 HttpRelayTransport 的行为。"""
import socket
import sys
import threading
import time

sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav.vehicle.transport import HttpRelayTransport  # noqa: E402
from ruralav.vehicle import protocol  # noqa: E402


def serve(mode, ready):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    ready.append(srv.getsockname()[1])
    srv.settimeout(20)
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        conn.recv(4096)
        try:
            if mode == "huge":
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999\r\n\r\nOK")
                time.sleep(0.5)
            elif mode in ("drip", "drip_len"):
                head = b"HTTP/1.1 200 OK\r\n" + (b"Content-Length: 100\r\n" if mode == "drip_len" else b"") + b"\r\n"
                conn.sendall(head)
                t0 = time.monotonic()
                while time.monotonic() - t0 < 6.0:
                    conn.sendall(b"x")
                    time.sleep(0.9)
        except OSError:
            pass
        conn.close()


def run(mode, call):
    ready = []
    threading.Thread(target=serve, args=(mode, ready), daemon=True).start()
    while not ready:
        time.sleep(0.01)
    t = HttpRelayTransport({"host": "127.0.0.1", "port": ready[0], "auto_id": 255, "timeout_s": 1.0})
    t0 = time.monotonic()
    try:
        r = call(t)
        out = f"returned {r!r}"
    except BaseException as exc:  # noqa: BLE001
        out = f"RAISED {type(exc).__name__}: {exc}"
    print(f"[{mode}] {call.__name__}: {out}  elapsed={time.monotonic() - t0:.2f}s (timeout_s=1.0)")


def send_estop(t):
    return t.send(protocol.EMERGENCY_STOP)


def read_reply(t):
    return t.read_reply()


print(sys.version)
run("huge", send_estop)
run("huge", read_reply)
run("drip", send_estop)
run("drip_len", send_estop)
