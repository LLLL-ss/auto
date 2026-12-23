"""用客户端真实 HTTP 接口联调，文件只落到 pytest 临时接收目录。"""
import hashlib
import http.client
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from vserver import desktop
from vserver.web import Api, WebServer

transport = pytest.importorskip("ruralav.vehicle.transport")


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    dest = tmp_path / "接收"
    dest.mkdir()
    monkeypatch.setattr(desktop, "receive_directory", lambda: dest)
    events = []
    core = SimpleNamespace(event=lambda *args: events.append(args))
    api = Api(core, {"log": {"dir": str(tmp_path)}})
    server = WebServer(api, "127.0.0.1", 0)
    server.start()
    client = transport.ServerControlApi({"host": "127.0.0.1", "control_api_port": server.port})
    try:
        yield client, api, dest, events
    finally:
        server.close()


def test_folder_round_trip_and_duplicate(receiver, tmp_path):
    client, api, dest, events = receiver
    source = tmp_path / "测试 数据.1"
    (source / "多层" / "空目录").mkdir(parents=True)
    (source / "空文件").touch()
    (source / "多层" / "二进制.bin").write_bytes(bytes(range(256)) * 3000)
    (source / ".配置").write_bytes(b"\x00\n\xff")
    for path in [source, *source.rglob("*")]:
        os.utime(path, (1600000000, 1600000000))
    progress = []
    reply = client.upload_path(source, progress=lambda n, total: progress.append(n / total))
    assert len(progress) >= 4 and progress == sorted(progress) and progress[-1] == 1
    assert reply["entries"] == 6 and reply["bytes"] == 768003
    target = dest / source.name
    assert list(dest.iterdir()) == [target] and Path(reply["path"]) == target
    assert {p.relative_to(source) for p in source.rglob("*")} == {
        p.relative_to(target) for p in target.rglob("*")}
    for path in [source, *source.rglob("*")]:
        copy = target / path.relative_to(source)
        assert path.stat().st_mtime_ns == copy.stat().st_mtime_ns
        if path.is_file():
            assert copy.read_bytes() == path.read_bytes()
        else:
            assert copy.is_dir()
    (source / ".配置").write_bytes(b"new")
    second = client.upload_path(source)
    assert Path(second["path"]) == dest / "测试 数据.1 (1)"
    assert (Path(second["path"]) / ".配置").read_bytes() == b"new"
    assert (target / ".配置").read_bytes() == b"\x00\n\xff"
    assert [event[1] for event in events] == ["文件接收", "文件接收"]


def test_single_file_empty_root_without_code(receiver, tmp_path):
    client, api, dest, events = receiver
    source = tmp_path / "标定.txt"
    source.write_bytes(b"calibration")
    client.upload_path(source)
    client.upload_path(source)
    assert (dest / "标定 (1).txt").read_bytes() == source.read_bytes()
    empty = tmp_path / "空文件夹"
    empty.mkdir()
    client.upload_path(empty)
    assert (dest / empty.name).is_dir() and not list((dest / empty.name).iterdir())


def test_rejected_uploads_leave_no_partial_files(receiver):
    client, api, dest, events = receiver

    def post(data, length=None):
        conn = http.client.HTTPConnection(client.host, client.port, timeout=3)
        headers = {}
        if length is not None:
            headers["Content-Length"] = str(length)
        try:
            conn.request("POST", "/api/files/upload", data, headers)
            response = conn.getresponse()
            assert response.will_close and not json.loads(response.read())["ok"]
            return response.status
        finally:
            conn.close()

    payload = b'[["test",3,0]]\nabc'
    assert post(b"", length=desktop.MAX_BODY_BYTES + 1) == 413
    assert post(payload) == 400
    assert post(payload + bytes(32)) == 400
    for manifest in ([["../outside", 0, 0]], [["root", -1, 0], ["other", 0, 0]],
                     [["root", -1, 0], ["root/a", 0, 0], ["root/A", 0, 0]], [["NUL.txt", 0, 0]]):
        data = json.dumps(manifest).encode() + b"\n"
        assert post(data + hashlib.sha256(data).digest()) == 400
    assert not list(dest.iterdir()) and not events
    assert not (dest.parent / "outside").exists()


def test_server_logs_and_selected_file_download_without_sender_copy(receiver, tmp_path, monkeypatch):
    from vserver import web

    client, api, dest, events = receiver
    log = tmp_path / "vserver_20261216_140901.csv"
    log.write_bytes(b"vehicle log")
    source = tmp_path / "标定 文件#1.bin"
    source.write_bytes(bytes(range(256)) * 2000)
    monkeypatch.setattr(web, "choose_file", lambda: source)
    assert client.list_server_files() == [{"name": log.name, "size": 11, "source": "log"}]
    conn = http.client.HTTPConnection(client.host, client.port, timeout=3)
    conn.request("POST", "/api/files/select", b"", {"X-Local-Dialog": "1"})
    assert json.loads(conn.getresponse().read())["name"] == source.name
    conn.close()
    assert client.list_server_files()[0]["name"] == source.name
    folder = tmp_path / "client" / "server_received"
    assert client.download_server_file(log.name, folder).read_bytes() == log.read_bytes()
    assert client.download_server_file(log.name, folder).name == "vserver_20261216_140901 (1).csv"
    assert client.download_server_file(source.name, folder, source="shared").read_bytes() == source.read_bytes()
    assert not list(dest.iterdir()) and set(tmp_path.iterdir()) == {log, source, dest, folder.parent}
    assert api.select_file(True)[0] == 200
    with pytest.raises(RuntimeError, match="404"):
        client.download_server_file(source.name, folder, source="shared")
    with pytest.raises(ValueError):
        client.download_server_file("../bad.csv", folder)
    for name in ["conf.ini", "vserver_20261216_140901.csv:alt.csv", "../" + log.name]:
        assert api.log_file(name) is None
