import socket, sys, threading, time
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav.vehicle.transport import UdpTransport, HttpRelayTransport
from ruralav.vehicle import protocol
# 1) UDP: reply from a third party is accepted
rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0))
t = UdpTransport({"host": "127.0.0.1", "port": rx.getsockname()[1]})
print("send", t.send(protocol.STATUS_POLL))
print("local addr", t.sock.getsockname())
evil = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
evil.sendto(b"SPOOFED STATUS OK", ("127.0.0.1", t.sock.getsockname()[1]))
time.sleep(.1)
print("udp reply:", repr(t.read_reply()))
# 2) HTTP relay: huge Content-Length
srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(5)
def serve():
    while True:
        c, _ = srv.accept(); c.recv(4096)
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999\r\n\r\nOK"); time.sleep(.3); c.close()
threading.Thread(target=serve, daemon=True).start()
h = HttpRelayTransport({"host": "127.0.0.1", "port": srv.getsockname()[1]})
for name, fn in (("read_reply", h.read_reply), ("send", lambda: h.send(protocol.STATUS_POLL))):
    try:
        print(name, repr(fn()))
    except BaseException as e:
        print(name, "RAISED", type(e).__name__, str(e)[:80])
