"""A Windows console callback and the application loop can finish concurrently."""
from threading import Event, Thread
from types import SimpleNamespace as NS

from vserver import app, carla_adapter


def test_console_exit_waits_for_simulator_recording_to_flush(monkeypatch):
    registered, flushing, release, flushed = (Event() for _ in range(4))
    handlers, result = [], []

    def register(handler):
        handlers.append(handler)
        registered.set()

    def finish_recording():
        flushing.set()
        release.wait(5)
        flushed.set()

    def service(*args, **kwargs):
        return NS(start=lambda: None, close=lambda: None, shutdown=lambda: None,
                  tcp=True, tcp_port=28002, udp_port=28002, port=28090)

    monkeypatch.setattr(app, '_console_close_handler', register)
    monkeypatch.setattr(app, '_disable_quick_edit', lambda: None)
    monkeypatch.setattr(carla_adapter, 'CarlaSerialDevice', lambda **kw: NS(shutdown=finish_recording))
    for name in ('VehicleServer', 'NetServer', 'WebServer', 'Api'):
        monkeypatch.setattr(app, name, service)

    def run():
        result.append((app.main(['--carla', '--no-browser']), flushed.is_set()))

    main = Thread(target=run, daemon=True)
    main.start()
    assert registered.wait(3)
    console = Thread(target=handlers[0], daemon=True)
    console.start()
    try:
        assert flushing.wait(3)
        main.join(.7)
    finally:
        release.set()
        console.join(3)
        main.join(3)
    assert result == [(0, True)]
