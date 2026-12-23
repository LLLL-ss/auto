"""推送当前项目的车载服务端。仅从本地代码目录打包，密钥不进入补丁。"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import os
import secrets
import time
import zipfile
from pathlib import Path

SERVER = Path(__file__).resolve().parents[4] / '车载服务端'
KEY_FILE = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'RuralAV' / 'vehicle-update.key'


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sign(key, *parts):
    return hmac.new(key, '\n'.join(parts).encode('ascii'), hashlib.sha256).hexdigest()


def package(server):
    folder = server / 'vserver'
    if not (folder / 'app.py').is_file():
        raise ValueError('未找到本地车载服务端源码，请从完整的自动驾驶项目启动客户端')
    files = {}
    for path in [*folder.glob('*.py'), *(folder / 'static').glob('*')]:
        if not path.is_file() or path.suffix not in ('.py', '.html', '.css', '.js', '.svg'):
            continue
        if path.resolve() != folder.resolve() / path.relative_to(folder):
            raise ValueError('不支持链接文件')
        data = path.read_bytes()
        if path.suffix == '.py':
            compile(data, str(path), 'exec', dont_inherit=True)
        files[path.relative_to(folder).as_posix()] = data.decode('utf-8')
    body = encoded(files)
    if len(body) > 4 * 1024 * 1024:
        raise ValueError('补丁超过 4 MiB')
    return body


def read_key(path):
    if not path.is_file():
        raise RuntimeError('本机尚未配对，请先生成并安装首次配对包')
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError('更新密钥损坏，请重新配对')
    return key


def bootstrap(destination, server=SERVER, key_file=KEY_FILE):
    """For a trusted offline transfer to one existing installation only."""
    files = json.loads(package(server))
    key_file.parent.mkdir(parents=True, exist_ok=True)
    if not key_file.exists():
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_BINARY', 0)
        with os.fdopen(os.open(key_file, flags, 0o600), 'wb') as stream:
            stream.write(secrets.token_bytes(32))
    key = read_key(key_file)
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr('vserver/' + name, text.encode('utf-8'))
        for name in ('run.py', 'patch_host.py', '启动车载服务端.cmd', '车载服务端API说明书.md'):
            z.write(server / name, name)
        z.writestr('update.key', key)
        z.writestr('首次安装.txt', ('本包包含本机的更新授权，请仅通过可信介质传递，切勿公开或上传。\n'
                                 '车辆停稳并退出旧服务端，备份原目录。将本包内容解压到已有的车载服务端目录，'
                                 '合并同名目录并替换程序文件。保留 config.ini 和 vendor。运行启动车载服务端.cmd。\n'
                                 '以后在客户端车辆接入窗口点更新服务端。不要移动或分享 update.key。').encode('utf-8-sig'))
    return destination


class ServerUpdater:
    def __init__(self, host, port=8090, *, key_file=KEY_FILE, server=SERVER):
        if not host:
            raise ValueError('请填写车载服务端接口主机')
        self.host, self.port, self.server = host, int(port), server
        self.key = read_key(key_file)

    def _call(self, path, body=None, headers=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=12 if body else 3)
        try:
            conn.request('POST' if body else 'GET', '/api/update/' + path, body, headers or {})
            response = conn.getresponse()
            raw = response.read(8193)
            if response.status == 404:
                raise RuntimeError('旧版服务端尚不支持更新，请先安装首次配对包')
            if len(raw) > 8192:
                raise RuntimeError('车载端更新回报过长')
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise RuntimeError('车载端更新回报无效')
            if response.status not in (200, 202) or data.get('ok') is not True:
                raise RuntimeError(data.get('error', '服务端拒绝更新'))
            return data
        finally:
            conn.close()

    def status(self):
        nonce = secrets.token_hex(16)
        reply = self._call('status?nonce=' + nonce)
        state = reply.get('state')
        proof = sign(self.key, 'status', nonce, sha(encoded(state)))
        if not hmac.compare_digest(proof, str(reply.get('proof', ''))):
            raise RuntimeError('车载端身份校验失败，请核对配对密钥与目标地址')
        if state.get('protocol') != 1:
            raise RuntimeError('车载端更新协议不兼容')
        return state

    def push(self, progress=lambda text: None):
        progress('正在校验本地程序和车载端身份…')
        body = package(self.server)
        target = sha(body)
        state = self.status()
        if state['result'] in ('checking', 'switching'):
            raise RuntimeError('车载端正在切换版本，请稍后重试')
        if state['build'] == target:
            return '车载端已是当前版本 ' + state['version'] + ' · ' + target[:12]
        if '静默' in state['blocked']:
            progress('等待车辆接口停止通信…')
            for _ in range(8):
                time.sleep(.45)
                state = self.status()
                if '静默' not in state['blocked']:
                    break
        if state['blocked']:
            raise RuntimeError(state['blocked'])
        progress('正在推送补丁并检查停车状态…')
        signature = sign(self.key, 'apply', state['challenge'], state['build'], target)
        try:
            self._call('apply', body, {'X-Update-Signature': signature, 'Content-Type': 'application/json'})
        except (OSError, http.client.HTTPException):
            # POST 可能已送达，不重复提交，使用独立签名查询核实最终状态。
            pass
        progress('等待车载服务端返回新版运行状态…')
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            time.sleep(.4)
            try:
                now = self.status()
            except (OSError, http.client.HTTPException):
                continue
            if now['result'] in ('checking', 'switching'):
                continue
            if now['build'] == target:
                return '已验证车载端版本 ' + now['version'] + ' · ' + target[:12]
            if now['result'] == 'rollback' and now['build'] == state['build']:
                raise RuntimeError('新版启动或切换失败，车载端已回滚到原版本 ' + now['version'])
        raise RuntimeError('未确认新版生效，请核对车载端运行状态，暂勿启动车辆')


def main():
    parser = argparse.ArgumentParser(description='车载服务端配对和推送工具')
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument('--bootstrap', type=Path, help='生成首次配对 ZIP，需要妥善保管')
    choices.add_argument('--status', action='store_true', help='只读核对版本与停车条件')
    choices.add_argument('--push-parked', action='store_true', help='已现场确认停稳并固定车辆，推送当前程序')
    parser.add_argument('--host')
    parser.add_argument('--port', type=int, default=8090)
    args = parser.parse_args()
    try:
        if args.bootstrap:
            print('请保密并离线安装', bootstrap(args.bootstrap))
            return
        client = ServerUpdater(args.host, args.port)
        if args.status:
            state = client.status()
            del state['challenge']
            print(json.dumps(state, ensure_ascii=False, indent=2))
        else:
            print(client.push(print))
    except (ValueError, RuntimeError, OSError, SyntaxError, http.client.HTTPException) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
