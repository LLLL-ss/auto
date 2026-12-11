"""R2-3 复现：对端持续发送时 TcpTransport.read_reply 是否停不下来。只用 127.0.0.1。"""
import socket, subprocess, sys, time, threading
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")

SENDER = r'''
import socket, sys, time
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
mode, dur = sys.argv[2], float(sys.argv[3])
blob = (b"LOG echo STA G=N Y=190 X=254\r\n" * 4000)
line = b"LOG echo STA G=N Y=190 X=254\r\n"
end = time.time() + dur
try:
    while time.time() < end:
        if mode == "flood":
            s.sendall(blob)
        else:
            s.sendall(line); time.sleep(0.001)
except OSError:
    pass
s.close()
'''

def run(mode, dur):
    from ruralav.vehicle.transport import TcpTransport
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    # 被测端作为“客户端”连到对端；这里让对端进程作为服务端更贴近真实：改为对端监听
    srv.close()
    lst = socket.socket(); lst.bind(("127.0.0.1", 0)); lst.listen(1); port = lst.getsockname()[1]
    t = TcpTransport({"host": "127.0.0.1", "port": port, "timeout_s": 1.0})
    # 先建连接（等同 send 里的 create_connection）
    t.sock = socket.create_connection(("127.0.0.1", port), timeout=1.0)
    peer, _ = lst.accept()
    lst.close()
    # 对端：子进程拿不到这个套接字，改用线程外的子进程做独立对端连接不便；用 socket.share 不可移植，
    # 所以对端发送放在一个独立子进程里，通过本地转发：子进程连到一个新监听口，再由 peer 原样转发会受 GIL 影响。
    # 简化：对端发送直接在本进程的线程里做（受 GIL 限制，偏保守：真实独立进程只会更快）。
    blob = (b"LOG echo STA G=N Y=190 X=254\r\n" * 4000)
    line = b"LOG echo STA G=N Y=190 X=254\r\n"
    stop = time.time() + dur
    def feed():
        try:
            while time.time() < stop:
                if mode == "flood":
                    peer.sendall(blob)
                else:
                    peer.sendall(line); time.sleep(0.001)
        except OSError:
            pass
    th = threading.Thread(target=feed, daemon=True); th.start()
    time.sleep(0.3)
    t0 = time.time(); text = t.read_reply(); el = time.time() - t0
    print(f"[{mode}] 对端发送 {dur:.0f}s；read_reply 用时 {el:.3f}s，读到 {len(text)} 字符")
    th.join(); peer.close(); t.close()

def run_proc(dur):
    """对端为独立进程（不受本进程 GIL 限制），持续 flood。"""
    from ruralav.vehicle.transport import TcpTransport
    lst = socket.socket(); lst.bind(("127.0.0.1", 0)); lst.listen(1); port = lst.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-I", "-c", SENDER, str(port), "flood", str(dur)])
    conn, _ = lst.accept(); lst.close()
    t = TcpTransport({"host": "127.0.0.1", "port": port}); t.sock = conn
    time.sleep(0.3)
    t0 = time.time(); text = t.read_reply(); el = time.time() - t0
    print(f"[flood/独立进程] 对端发送 {dur:.0f}s；read_reply 用时 {el:.3f}s，读到 {len(text)} 字符")
    p.wait(); t.close()

if __name__ == "__main__":
    run("trickle", 2)
    run("flood", 3)
    run_proc(4)
