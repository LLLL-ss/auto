import socket, sys, threading, time
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav.vehicle import protocol
from ruralav.vehicle.transport import HttpRelayTransport

def serve(srv, mode):
    while True:
        c, _ = srv.accept()
        c.recv(4096)
        if mode == 'huge':
            c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999\r\n\r\nOK")
            c.close()
        else:
            c.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
            try:
                for _ in range(6):
                    time.sleep(0.6); c.sendall(b"x")
            finally:
                c.close()

for mode in ('huge', 'drip'):
    srv = socket.socket(); srv.bind(('127.0.0.1', 0)); srv.listen(4)
    threading.Thread(target=serve, args=(srv, mode), daemon=True).start()
    t = HttpRelayTransport({'host': '127.0.0.1', 'port': srv.getsockname()[1], 'timeout_s': 1.0})
    for name, fn in (('send', lambda: t.send(protocol.EMERGENCY_STOP)), ('read_reply', t.read_reply)):
        t0 = time.monotonic()
        try:
            r = fn(); print(mode, name, 'returned', repr(r)[:80], f'{time.monotonic()-t0:.2f}s')
        except BaseException as e:
            print(mode, name, 'RAISED', type(e).__name__, f'{time.monotonic()-t0:.2f}s')
