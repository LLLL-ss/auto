"""Authenticated update protocol using the real HTTP listener and a simulated serial device."""
import http.client
import json
from pathlib import Path
import shutil
import time

import pytest

from patch_host import Updates, digest, encoded, mac, parse_package, read_files, restore, switch
from ruralav.vehicle.server_update import ServerUpdater, package, sha
from vserver import desktop, settings
from vserver.core import VehicleServer
from vserver.net import NetServer
from vserver.web import Api, WebServer

KEY = bytes(range(32))


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop, 'receive_directory', lambda: tmp_path / 'inbox')
    active = tmp_path / 'vserver'
    shutil.copytree(Path(__file__).resolve().parents[1] / 'vserver', active, ignore=shutil.ignore_patterns('__pycache__'))
    cfg = settings.load(tmp_path / 'config.ini')
    cfg['log']['dir'] = str(tmp_path / 'logs')
    cfg['serial']['simulate'] = True
    cfg['network']['allow_upper_machine'] = True
    core = VehicleServer(cfg)
    net = NetServer(core, '127.0.0.1', 0, 0)
    api = Api(core, cfg, net)
    web = WebServer(api, '127.0.0.1', 0)
    updates = Updates(tmp_path, KEY)
    updates.attach(core, net, 'test')
    api.updates = updates
    core.start()
    net.start()
    web.start()
    try:
        until = time.monotonic() + 4
        while time.monotonic() < until and not core.parked_for_update():
            time.sleep(.02)
        assert not updates.blocked()
        updates.port = web.port
        updates.api = api
        yield updates
    finally:
        web.close()
        net.close()
        core.shutdown(park=False)


def post(u, body, signature):
    h = http.client.HTTPConnection('127.0.0.1', u.port, timeout=4)
    try:
        h.request('POST', '/api/update/apply', body, {'X-Update-Signature': signature})
        r = h.getresponse()
        return r.status, json.loads(r.read())
    finally:
        h.close()


def signed(u, body):
    return mac(KEY, 'apply', u.challenge, u.build, digest(body))


def change(u, name='static/index.html'):
    files = dict(u.files)
    files[name] += '\n'
    return encoded(files)


def test_signature_replay_expiry_and_unpaired(running, tmp_path):
    u = running
    body = change(u)
    signature = signed(u, body)
    assert post(u, b'{}', '')[0] == 403
    assert post(u, body + b' ', signature)[0] == 403
    u.issued -= 61
    assert post(u, body, signature)[0] == 403
    keyfile = tmp_path / 'bad.key'
    keyfile.write_bytes(b'!' * 32)
    with pytest.raises(RuntimeError, match='身份校验'):
        ServerUpdater('127.0.0.1', u.port, key_file=keyfile).status()
    signature = signed(u, body)
    assert post(u, body, signature)[0] == 200
    assert post(u, body, signature)[0] == 403
    assert not u.restart.is_set() and u.build == digest(body)
    assert encoded(read_files(u.active)) == body
    assert post(u, body, signed(u, body))[1]['mode'] == 'unchanged'
    u.api.updates = None
    assert post(u, b'{}', signature)[0] == 403


def test_client_verifies_server_and_hot_page(running, tmp_path):
    u = running
    key = tmp_path / 'user.key'
    key.write_bytes(KEY)
    source = tmp_path / 'source'
    shutil.copytree(u.active, source / 'vserver')
    (source / 'config.ini').write_text('must stay local')
    client = ServerUpdater('127.0.0.1', u.port, key_file=key, server=source)
    assert client.status()['build'] == sha(package(source))
    assert '已是' in client.push()
    (source / 'vserver/static/index.html').write_bytes(b'<html>test</html>')
    assert '已验证' in client.push()
    assert (u.active / 'static/index.html').read_bytes() == b'<html>test</html>'
    assert not (tmp_path / 'config.ini').exists()
    assert u.core.control == 'network' and not u.restart.is_set()


@pytest.mark.parametrize('bad', ['../run.py', 'config.ini', 'static/../update.key', '/evil.py', 'COM1.py',
                                 'static/x.py', 'CORE.py', 'static/x.html:1', 'core.py', ''])
def test_reject_invalid_manifest_and_syntax(bad):
    files = read_files(Path(__file__).resolve().parents[1] / 'vserver')
    if bad:
        files[bad] = 'if :' if bad == 'core.py' else 'pass'
    else:
        del files['web.py']
    with pytest.raises((ValueError, SyntaxError)):
        parse_package(encoded(files))


def test_update_denials_and_race(running, monkeypatch):
    u = running
    body = change(u, 'core.py')
    for key, value in [('human_takeover', True), ('gear', 'D'), ('motion', 'rolling'), ('steer', 10),
                       ('peer_seen', u.core.clock()), ('inflight', object()), ('_estop', '本机')]:
        with monkeypatch.context() as m, u.core._lock:
            m.setattr(u.core, key, value)
            assert u.apply(body, signed(u, body))[0] == 409, key
    with monkeypatch.context() as m:
        m.setattr(u.core.serial, 'connected', False)
        assert u.apply(body, signed(u, body))[0] == 409
    with u.api.receiver.busy:
        assert post(u, body, signed(u, body))[0] == 409
    with u.lock:
        assert u.apply(body, signed(u, body))[0] == 409
    import patch_host
    atomic = patch_host.atomic

    def new_control(path, data):
        atomic(path, data)
        u.core.peer_seen = u.core.clock()

    monkeypatch.setattr(patch_host, 'atomic', new_control)
    assert post(u, body, signed(u, body))[0] == 409
    assert not u.restart.is_set() and not u.core.maintenance
    assert u.files == read_files(u.active)


def test_maintenance_blocks_drive_and_settings_keeps_emergency(running):
    u = running
    body = change(u, 'web.py')
    assert post(u, body, signed(u, body))[0] == 202
    assert u.restart.is_set() and u.core.maintenance
    assert read_files(u.active) == u.files and encoded(read_files(u.stage)) == body
    replies = []
    u.core.handle_line('AT+D249', 'tcp', replies.append)
    assert '更新中' in replies[0]
    for action in ['start', 'drive', 'takeover', 'handback', 'park']:
        assert u.api.remote({'action': action})[0] == 400
    assert u.api.send({'text': 'TL2'})[0] == 400
    assert u.api.options({'allow_upper_machine': False})[0] == 400
    assert u.api.remote({'action': 'brake', 'source': 'upper'})[1]['sent'] == ['AT+B1']
    assert u.core.control == 'network'


def test_failed_parking_does_not_authorize_restart(running, monkeypatch):
    core = running.core
    original = core.serial.write
    monkeypatch.setattr(core.serial, 'write', lambda text: 'write failed' if text == 'AT+TM' else original(text))
    core.shutdown()
    assert not core.exit_parked


def test_interrupted_switch_recovers_active_tree(tmp_path):
    work = tmp_path / '.updates'
    for name in ['vserver', '.updates/candidate']:
        folder = tmp_path / name
        folder.mkdir(parents=True)
        (folder / 'app.py').write_text(name)
    cfg = tmp_path / 'config.ini'
    cfg.write_bytes(b'protected')
    target = digest(encoded(read_files(work / 'candidate')))
    with pytest.raises(ValueError):
        switch(tmp_path, 'stale')
    switch(tmp_path, target)
    assert (tmp_path / 'vserver/app.py').read_text() == '.updates/candidate'
    assert restore(tmp_path)
    assert not restore(tmp_path)
    assert (tmp_path / 'vserver/app.py').read_text() == 'vserver'
    assert cfg.read_bytes() == b'protected'
