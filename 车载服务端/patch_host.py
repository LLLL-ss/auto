"""Stable update host. Only vserver/ is replaceable over the network."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path, PureWindowsPath

MAX_BYTES = 4 * 1024 * 1024
RESTART = 73
REQUIRED = {'__init__.py', 'app.py', 'core.py', 'web.py', 'rules.py', 'settings.py', 'serial_link.py',
            'desktop.py', 'net.py', 'static/index.html', 'static/diagnostics.html'}


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def mac(key, *parts):
    return hmac.new(key, '\n'.join(parts).encode('ascii'), hashlib.sha256).hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_files(folder):
    paths = list(folder.glob('*.py')) + list((folder / 'static').glob('*'))
    return {p.relative_to(folder).as_posix(): p.read_bytes().decode('utf-8') for p in paths
            if p.is_file() and p.suffix in ('.py', '.html', '.css', '.js', '.svg')}


def parse_package(data):
    files = json.loads(data.decode('utf-8'))
    if (not isinstance(files, dict) or not REQUIRED <= files.keys() or len(files) > 160
            or len({p.casefold() for p in files}) != len(files) or encoded(files) != data):
        raise ValueError('程序清单不完整、重复或编码不规范')
    for name, text in files.items():
        if (not re.fullmatch(r'(?:[a-zA-Z_]\w*\.py|static/[a-zA-Z0-9_-]+\.(?:html|css|js|svg))', name, re.ASCII)
                or PureWindowsPath(name).is_reserved() or not isinstance(text, str) or not text.strip()):
            raise ValueError('补丁包含不支持的路径或空文件')
        if name.endswith('.py'):
            compile(text.encode('utf-8'), name, 'exec', dont_inherit=True)
    return files


def atomic(path, data):
    tmp = path.with_name(path.name + '.new')
    with tmp.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


class Updates:
    def __init__(self, root, key, *, trial=False, local=False, result=''):
        if len(key) != 32:
            raise ValueError('更新密钥长度错误')
        self.key = key
        self.active = root / 'vserver'
        self.work = root / '.updates'
        self.work.mkdir(exist_ok=True)
        self.pending = self.work / 'pending'
        self.stage = self.work / 'candidate'
        self.lock = threading.Lock()
        self.restart = threading.Event()
        self.trial, self.local, self.result = trial, local, result
        self.files = read_files(self.active)
        self.build = digest(encoded(self.files))
        self.challenge = secrets.token_hex(32)
        self.issued = time.monotonic()

    def attach(self, core, net, version):
        self.core, self.net, self.version = core, net, version
        if self.local:
            core.control = 'local'
        core.maintenance = self.trial

    def blocked(self):
        core = self.core
        with core._lock:
            if core.maintenance or core._stop:
                return '服务正在切换版本'
            if core.carla or core.human_takeover:
                return '仿真引擎或人工接管期间不可更新'
            if self.net.clients or core.clock() - core.peer_seen < 3:
                return '请断开车辆连接并等待上位机静默 3 秒'
            if not core.serial.connected or not core.cfg['safety']['park_on_start'] or not core.cfg['safety']['park_on_exit']:
                return '需要串口在线并启用启动和退出停车保护'
            if not core.parked_for_update():
                return '请先停车挂空挡，等待制动和回正写入完成'
        return ''

    def status(self, nonce):
        if not re.fullmatch('[0-9a-f]{32}', nonce):
            return 400, dict(error='需要 32 位十六进制随机数')
        with self.lock:
            if time.monotonic() - self.issued > 45:
                self.challenge = secrets.token_hex(32)
                self.issued = time.monotonic()
            state = dict(protocol=1, version=self.version, build=self.build, challenge=self.challenge,
                         blocked=self.blocked(), result=self.result, simulated=self.core.simulated)
            return 200, dict(ok=True, state=state, proof=mac(self.key, 'status', nonce, digest(encoded(state))))

    def apply(self, data, signature):
        if not self.lock.acquire(False):
            return 409, dict(ok=False, error='更新任务执行中')
        try:
            target = digest(data)
            if (not re.fullmatch('[0-9a-f]{64}', signature) or time.monotonic() - self.issued > 60 or
                    not hmac.compare_digest(signature, mac(self.key, 'apply', self.challenge, self.build, target))):
                return 403, dict(ok=False, error='更新签名无效或已过期')
            self.challenge = secrets.token_hex(32)
            self.issued = time.monotonic()
            if self.core.maintenance:
                return 409, dict(ok=False, error='服务正在切换版本')
            if target == self.build:
                return 200, dict(ok=True, mode='unchanged', build=target)
            reason = self.blocked()
            if reason:
                return 409, dict(ok=False, error=reason)
            files = parse_package(data)
            if read_files(self.active) != self.files:
                return 409, dict(ok=False, error='程序文件在运行期间发生变化，请先核对车载目录')
            changes = [p for p in files.keys() | self.files.keys() if files.get(p) != self.files.get(p)]
            if len(changes) == 1 and changes[0].startswith('static/') and changes[0] in files:
                path = self.active / changes[0]
                if path.parent.resolve() != self.active.resolve() / 'static' or path.is_symlink():
                    raise ValueError('静态目录无效')
                with self.core._lock:
                    reason = self.blocked()
                    if reason:
                        return 409, dict(ok=False, error=reason)
                    atomic(path, files[changes[0]].encode('utf-8'))
                    self.files, self.build, self.result = files, target, 'live'
                self.core.event('INFO', '更新', '', '已在线更新 ' + changes[0])
                return 200, dict(ok=True, mode='live', build=target)
            if self.stage.exists():
                shutil.rmtree(self.stage)
            (self.stage / 'static').mkdir(parents=True)
            for name, text in files.items():
                atomic(self.stage / name, text.encode('utf-8'))
            if read_files(self.stage) != files:
                raise ValueError('落盘校验失败')
            with self.core._lock:
                reason = self.blocked()
                if reason:
                    return 409, dict(ok=False, error=reason)
                self.local = self.core.control == 'local'
                self.core.maintenance = True
                self.result = 'switching'
                self.target = target
                self.restart.set()
            self.core.event('INFO', '更新', '', '准备切换版本 ' + target[:12])
            return 202, dict(ok=True, mode='restart', build=target)
        except (ValueError, SyntaxError, RecursionError, OverflowError) as exc:
            return 400, dict(ok=False, error='补丁校验失败：' + str(exc)[:200])
        except OSError:
            return 500, dict(ok=False, error='写入失败，请检查车载磁盘空间与权限')
        finally:
            self.lock.release()

    def confirm_startup(self, web):
        # The parent keeps the previous directory until this worker can serve
        # authenticated status, both AT sockets are bound and parking completed.
        import http.client
        host = self.core.cfg['network']['host']
        if host in ('', '0.0.0.0'):
            host = '127.0.0.1'
        conn = http.client.HTTPConnection(host, web.port, timeout=2)
        try:
            nonce = secrets.token_hex(16)
            conn.request('GET', '/api/update/status?nonce=' + nonce)
            answer = json.loads(conn.getresponse().read(8192))
            proof = mac(self.key, 'status', nonce, digest(encoded(answer['state'])))
            if not hmac.compare_digest(proof, answer['proof']) or answer['state']['build'] != self.build:
                return False
        finally:
            conn.close()
        until = time.monotonic() + 10
        while time.monotonic() < until:
            if self.net.errors or self.core.counters['serial_errors']:
                return False
            if self.core.parked_for_update():
                atomic(self.work / 'ready', self.build.encode('ascii'))
                ack_deadline = time.monotonic() + 4
                while self.pending.exists() and time.monotonic() < ack_deadline:
                    time.sleep(.05)
                if self.pending.exists():
                    return False
                with self.core._lock:
                    self.trial = self.core.maintenance = False
                    self.result = 'updated'
                return True
            time.sleep(.05)
        return False


def restore(root):
    """Recover a switch interrupted before the parent accepted the trial."""
    work, active = root / '.updates', root / 'vserver'
    previous, pending = work / 'previous', work / 'pending'
    if not pending.exists():
        return False
    if previous.exists():
        if active.exists():
            active.rename(work / 'failed')
        previous.rename(active)
    if not active.is_dir():
        raise OSError('无法恢复服务端，请核对 .updates/previous')
    pending.unlink()
    return True


def switch(root, target):
    work, active = root / '.updates', root / 'vserver'
    stage, previous = work / 'candidate', work / 'previous'
    if digest(encoded(read_files(stage))) != target:
        raise ValueError('待切换内容发生变化')
    for folder in (previous, work / 'failed'):
        if folder.is_dir():
            shutil.rmtree(folder)
    (work / 'ready').unlink(missing_ok=True)
    atomic(work / 'pending', target.encode('ascii'))
    active.rename(previous)
    stage.rename(active)


def supervise(root, argv):
    work = root / '.updates'
    work.mkdir(exist_ok=True)
    lock = (work / 'instance.lock').open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('此目录的车载服务端已经启动')
        return 2
    result = 'rollback' if restore(root) else ''
    (work / 'request').unlink(missing_ok=True)
    trial = False
    local = bool(result)
    while True:
        env = dict(os.environ, RURAL_WORKER='1', RURAL_TRIAL=str(int(trial)),
                   RURAL_LOCAL=str(int(local)), RURAL_UPDATE_RESULT=result)
        args = [sys.executable, '-B', '-u', str(root / 'run.py'), *argv]
        if (result or trial) and '--no-browser' not in args:
            args.append('--no-browser')
        try:
            process = subprocess.Popen(args, env=env)
        except OSError:
            if not trial:
                raise
            restore(root)
            result, trial = 'rollback', False
            continue
        try:
            if trial:
                deadline = time.monotonic() + 22
                ready = work / 'ready'
                while process.poll() is None and time.monotonic() < deadline:
                    if ready.exists() and ready.read_bytes() == (work / 'pending').read_bytes():
                        (work / 'pending').unlink()
                        trial = False
                        break
                    time.sleep(.05)
                if trial:
                    if process.poll() is None:
                        process.kill()
                    process.wait()
                    restore(root)
                    print('新版启动检查失败，已回退到上一版')
                    result, trial = 'rollback', False
                    continue
            code = process.wait()
        except KeyboardInterrupt:
            # The worker shares this console and performs the parking sequence.
            process.wait()
            if trial:
                restore(root)
            return 0
        if code != RESTART:
            return code
        request = json.loads((work / 'request').read_bytes())
        (work / 'request').unlink()
        local = request['local']
        try:
            switch(root, request['build'])
        except (ValueError, OSError) as exc:
            restore(root)
            print('版本切换失败，继续使用原程序', exc)
            result = 'rollback'
        else:
            trial, result = True, 'checking'


def launch(root, argv):
    keyfile = root / 'update.key'
    if os.environ.get('RURAL_WORKER') == '1' and not keyfile.exists():
        raise RuntimeError('更新密钥不可用')
    if not keyfile.exists() or '--carla' in argv or '--help' in argv or '-h' in argv:
        from vserver.app import main
        return main(argv)
    if os.environ.get('RURAL_WORKER') != '1':
        return supervise(root, argv)
    from vserver.app import main
    updates = Updates(root, keyfile.read_bytes(), trial=os.environ.get('RURAL_TRIAL') == '1',
                      local=os.environ.get('RURAL_LOCAL') == '1', result=os.environ.get('RURAL_UPDATE_RESULT', ''))
    code = main(argv, updates=updates)
    if code == RESTART and updates.restart.is_set():
        atomic(updates.work / 'request', encoded(dict(local=updates.local, build=updates.target)))
    return code
