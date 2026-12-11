"""启动：python run.py [--sim] [--config config.ini] [--com COM5] [--no-browser]

车载电脑是 Windows 10 企业版：Python 3.8 及以上都能跑，不需要联网装任何包（pyserial 已随附在 vendor/）。
"""
from __future__ import annotations

import argparse
import logging
import socket
import sys
import threading
import time
import webbrowser

from . import __version__, settings
from .core import VehicleServer
from .net import NetServer
from .web import Api, WebServer


def local_addresses() -> list:
    found = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in found:
                found.append(ip)
    except OSError:
        pass

    def rank(ip):
        # 车上局域网通常是 192.168.x；198.18.x 是代理 / VPN 的虚拟网卡，169.254.x 是没拿到地址的网卡，放最后
        if ip.startswith("192.168."):
            return 0
        if ip.startswith("10.") or any(ip.startswith(f"172.{n}.") for n in range(16, 32)):
            return 1
        if ip.startswith(("198.18.", "198.19.", "169.254.")):
            return 3
        return 2
    return sorted(found, key=rank)


def _disable_quick_edit() -> None:
    """Win10 控制台默认开着“快速编辑模式”：在窗口里点一下就进入选择状态，往控制台写字的线程全部卡住，
    串口收发、看门狗都会跟着停（标题栏出现“选择”）。这里把它关掉；拿不到控制台（重定向、无窗口）时什么都不做。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)            # STD_INPUT_HANDLE
        mode = wintypes.DWORD()
        if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            # ENABLE_EXTENDED_FLAGS(0x80) 必须带上，否则清 ENABLE_QUICK_EDIT_MODE(0x40) 不生效
            kernel32.SetConsoleMode(handle, (mode.value | 0x80) & ~0x40)
    except Exception:          # noqa: BLE001
        pass


def _console_close_handler(callback) -> None:
    """Windows：点控制台窗口的 ×、注销、关机时也先停车（Ctrl+C 由 KeyboardInterrupt 处理）。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def handler(event):
            # 1 = Ctrl+Break（不处理的话进程直接被结束，不停车）；2/5/6 = 关窗口 / 注销 / 关机：系统只给约 5 秒，
            # 这里同步停车，返回后系统结束进程。Ctrl+C（0）交给 Python 的 KeyboardInterrupt。
            if event in (1, 2, 5, 6):
                callback()
                return True
            return False
        _console_close_handler.ref = handler_type(handler)      # 保持引用，免得被回收
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_close_handler.ref, True)
    except Exception:          # noqa: BLE001  拿不到就只靠 Ctrl+C
        pass


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="车载服务端：接收上位机 AT 指令，检查后转发到车辆串口")
    p.add_argument("--config", help="配置文件，缺省为 config.ini")
    p.add_argument("--sim", action="store_true", help="模拟车辆：不接串口，用于联调和演练")
    p.add_argument("--com", help="串口，如 COM5（覆盖配置）")
    p.add_argument("--baud", type=int, help="波特率（覆盖配置）")
    p.add_argument("--web-port", type=int, help="网页端口（覆盖配置，缺省 8090）")
    p.add_argument("--port", type=int, help="UDP/TCP 指令端口（覆盖配置，缺省 8002）")
    p.add_argument("--no-browser", action="store_true", help="启动后不自动打开网页")
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)      # 输出到管道 / 日志时也逐行写出
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    _disable_quick_edit()
    try:
        cfg = settings.load(a.config)
    except ValueError as exc:
        print(f"配置错误：{exc}")
        return 2
    if a.sim:
        cfg["serial"]["simulate"] = True
    if a.com:
        cfg["serial"]["port"] = a.com
    if a.baud:
        cfg["serial"]["baud"] = a.baud
    if a.port:
        cfg["network"]["udp_port"] = cfg["network"]["tcp_port"] = a.port
    if a.web_port:
        cfg["network"]["web_port"] = a.web_port

    core = VehicleServer(cfg)
    core.start()
    net = NetServer(core, cfg["network"]["host"], cfg["network"]["udp_port"], cfg["network"]["tcp_port"])
    net.start()
    api = Api(core, cfg, net)
    api.addresses = local_addresses()
    try:
        web = WebServer(api, cfg["network"]["host"], cfg["network"]["web_port"])
    except OSError as exc:
        print(f"网页端口 {cfg['network']['web_port']} 打不开：{exc}（另一个服务端是否还开着？）")
        net.close()
        core.shutdown()
        return 1
    web.start()
    url = f"http://127.0.0.1:{web.port}/"

    done = threading.Event()

    def stop():
        if done.is_set():
            return
        done.set()
        print("\n正在停车并退出…")
        net.close()
        core.shutdown()
        web.close()
    _console_close_handler(stop)

    serial_text = "模拟车辆（不接串口）" if cfg["serial"]["simulate"] else f"{cfg['serial']['port']} @ {cfg['serial']['baud']}"
    print("=" * 64)
    print(f"  车载服务端 v{__version__}")
    print(f"  串口      ：{serial_text}")
    print(f"  上位机指令：UDP {net.udp_port} / TCP {net.tcp_port}"
          + (f"   本机地址 {'、'.join(api.addresses)}" if api.addresses else ""))
    print(f"  控制台网页：{url}" + (f"（手机/其他电脑：http://{api.addresses[0]}:{web.port}/）" if api.addresses else ""))
    print("  关闭本窗口或按 Ctrl+C 退出：退出前会先停车并挂空挡")
    print("=" * 64)
    for e in getattr(net, "errors", []):
        print(f"  ！{e}")
    if cfg["network"]["open_browser"] and not a.no_browser:
        threading.Timer(.8, lambda: webbrowser.open(url)).start()
    try:
        while not done.is_set():
            time.sleep(.3)
    except KeyboardInterrupt:
        pass
    stop()
    return 0
