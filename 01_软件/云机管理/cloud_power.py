"""Windows controller for the single RuralAV development environment."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, suppress
import ctypes
from dataclasses import dataclass, field
import datetime as dt
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

import win32api
import win32com.client.dynamic as com

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent / '_vendor'))
from playwright.sync_api import sync_playwright


URL = 'https://ynai.cloudhubportal.com/BasicLayout/taskList'
TARGET = 'carla-segformer-ascend'
# Match the verified image and creation time together without publishing their values.
INSTANCE_PIN = '94ba0f9fee5c09828321dc49d385f983874e574ae977ce0999c00168b6eb2d1a'
RESOURCE = '910B2-64G vCPU：42 内存：460GiB'
OFF = '已关机'
BUSY = {'运行中', '排队中', '部署中', '开机中', '启动中'}
STOPPING = {'关机中', '停止中', '正在关机'}


class Unsafe(RuntimeError):
    """Messages contain only local constants, never page contents."""


class LoginRequired(Unsafe):
    """The dedicated browser has returned to the sign-in form."""


def require(ok, msg):
    if not ok:
        raise Unsafe(msg)


def page_ok(url):
    u = urlsplit(url)
    return (u.scheme, u.netloc, u.path.rstrip('/')) == (
        'https', 'ynai.cloudhubportal.com', '/BasicLayout/taskList')


def norm(s):
    return ' '.join(s.split())


@dataclass(frozen=True)
class View:
    status: str
    start: bool
    stop: bool
    last_off: str
    identity: tuple[str, str] = field(repr=False)

    @property
    def off(self):
        return self.status == OFF and self.start and not self.stop


def confirm_text(message, op):
    """Allow an explicit, single power action, never a generic or bundled consent."""
    s = re.sub(r'\s+', '', message)
    forbidden = r'删除|销毁|退订|释放|创建|强制|重启|重置|批量|全部|支付|下单|续费|购买|充值|授权|格式化|迁移|协议|清空|变更|覆盖|其他|其它|所有|多个|另一个|一键'
    if op == '启动':
        yes, no = r'启动|开机', r'停止|关机'
    elif op == '停止':
        yes, no = r'停止|关机|取消排队', r'启动|开机'
    else:
        return False
    identifiers = re.findall(r'[a-zA-Z0-9_-]*[a-zA-Z_][a-zA-Z0-9_-]*', s)
    return bool(all(v == TARGET for v in identifiers) and len(s) < 360 and re.search(yes, s)
                and not re.search(forbidden + '|' + no, s)
                and (TARGET in s or re.search(r'确定|确认|是否|当前|该开发环境|本实例', s)))


class Portal:
    def __init__(self, profile: Path, visible=False):
        self.profile, self.visible = profile, visible
        self.ctx = self.driver = self.page = None

    def open(self):
        if self.page and not self.page.is_closed():
            return
        self.close()
        self.driver = sync_playwright().start()
        # Isolated user-managed Edge profile. Never touch the normal browser profile.
        self.ctx = self.driver.chromium.launch_persistent_context(
            str(self.profile), channel='msedge', headless=not self.visible,
            viewport={'width': 1800, 'height': 960}, locale='zh-CN', timezone_id='Asia/Shanghai',
            accept_downloads=False, timeout=16000)
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        self.page.set_default_timeout(3500)
        self.page.on('dialog', lambda dlg: dlg.dismiss())

    def close(self):
        try:
            if self.ctx:
                self.ctx.close()
        finally:
            if self.driver:
                self.driver.stop()
            self.ctx = self.driver = self.page = None

    def navigate(self):
        self.open()
        self.page.goto(URL, wait_until='domcontentloaded', timeout=18000)

    def target(self):
        p = self.page
        return p.get_by_role('row').filter(has=p.get_by_role('cell', name=TARGET, exact=True))

    def overlays(self):
        return self.page.locator('[role=dialog]:visible, [role=alertdialog]:visible, '
                                 '.el-popconfirm:visible')

    def inspect(self):
        p = self.page
        require(page_ok(p.url), '未进入官方开发环境列表，请先运行登录。')
        require(p.get_by_role('radio', name='云南', exact=True).is_checked(), '地区不是云南。')
        require(not self.overlays().count(), '出现未识别的弹窗，请人工检查。')
        row = self.target()
        require(row.count() == 1 and row.is_visible(), '找不到唯一匹配的指定实例。')
        cells = row.get_by_role('cell')
        vals = [norm(s) for s in cells.all_inner_texts()]
        require(len(vals) == 7 and vals[0] == TARGET and vals[2] == RESOURCE
                and hashlib.sha256('|'.join(vals[3:5]).encode('utf8')).hexdigest() == INSTANCE_PIN,
                '实例名称、规格、镜像、创建时间或表格结构不一致，已阻止操作。')
        require(vals[1] in BUSY | STOPPING | {OFF}, '平台状态未知，不能判定已关机。')
        start = row.get_by_role('button', name='启动', exact=True)
        stop = row.get_by_role('button', name='停止', exact=True)
        require(start.count() == stop.count() == 1 and start.is_visible() and stop.is_visible(),
                '指定行启停按钮不唯一或不可见。')
        return View(vals[1], start.is_enabled(), stop.is_enabled(), vals[5], (vals[3], vals[4]))

    def read(self):
        # Every observation is a new navigation. Never accept a pre-click row as proof.
        self.navigate()
        try:
            self.target().first.wait_for(state='visible', timeout=12000)
        except Exception:
            # Diagnose the visible form only. A redirect or a slow response alone
            # cannot tell us whether the session is still valid.
            login_form = False
            with suppress(Exception):
                login_form = (not page_ok(self.page.url)
                              and self.page.get_by_text(re.compile(r'登\s*录')).first.is_visible()
                              and self.page.locator('input:visible').count() >= 1)
            if login_form:
                raise LoginRequired('专用 Edge 已返回登录页，无法确认云机状态。'
                                    '若可能在计费，请先在平台核实并停止指定实例。'
                                    '再运行云机管理选 1 登录，选 2 复查。') from None
            raise Unsafe('找不到目标行，请检查网络、登录状态和开发环境列表。') from None
        return self.inspect()

    def action(self, op, allowed, *, last_off=None):
        current = self.inspect()
        if last_off is not None:
            require(current.last_off == last_off,
                    '最近关机时间已经变化，待核对本轮运行。')
        start = op == '启动'
        if start:
            require(current.off, '实例未处于可启动的已关机状态。')
        else:
            require(op == '停止' and current.status in BUSY and current.stop and not current.start,
                    '还不能点停止，等待平台允许。')
        p = self.page
        # Resolve identity and state again at dispatch, including after a table rerender.
        row = self.target()
        for label in (RESOURCE, *current.identity, current.status):
            row = row.filter(has=p.get_by_role('cell', name=label, exact=True))
        if last_off is not None:
            row = row.filter(has=p.get_by_role('cell', name=last_off, exact=True))
        button = row.get_by_role('button', name=op, exact=True)
        require(button.count() == 1 and button.is_enabled() and page_ok(p.url) and allowed(),
                '启停条件已改变，取消点击。')
        button.click(timeout=2200)
        # Some versions apply immediately. Others display an Element Plus confirmation.
        overlay = self.overlays()
        end = time.monotonic() + 3
        while time.monotonic() < end and not overlay.count():
            p.wait_for_timeout(150)
        require(page_ok(p.url), '操作后页面离开开发环境列表，需重新核实。')
        if not overlay.count():
            return
        require(overlay.count() == 1 and not overlay.locator('input,select,textarea').count(),
                '出现额外选择或多个弹窗，未确认。')
        require(confirm_text(overlay.inner_text(), op), '弹窗与指定启停动作不符，未确认。')
        positive = overlay.get_by_role('button', name=re.compile(
            r'^(?:确\s*定|确\s*认|是|(?:确认|确定)?' + op + r')$'))
        require(positive.count() == 1 and positive.is_enabled() and row.count() == 1
                and page_ok(p.url) and allowed(), '无法安全确认本次操作。')
        positive.click(timeout=2200)
        p.wait_for_timeout(500)


# Independent Windows stop task.


class Schedule:
    def __init__(self, script: Path):
        self.script = script.resolve(strict=True)
        self.exe = Path(sys.executable).with_name('pythonw.exe').resolve(strict=True)
        self.user = win32api.GetUserNameEx(2)  # NameSamCompatible
        self.engine = com.Dispatch('Schedule.Service')
        self.engine.Connect()
        self.root = self.engine.GetFolder(chr(92))

    @staticmethod
    def name(token):
        if not re.fullmatch('[0-9a-f]{32}', token):
            raise ValueError('Bad lease identifier')
        return 'RuralAV-CARLA-Stop-' + token

    def args(self, token):
        return subprocess.list2cmdline(['-E', '-s', '-B', str(self.script), '_watch', token])

    def install(self, token):
        name = self.name(token)
        task = self.engine.NewTask(0)
        task.RegistrationInfo.Description = 'RuralAV | carla-segformer-ascend | bounded shutdown'
        task.Principal.UserId = self.user
        task.Principal.LogonType = 3  # TASK_LOGON_INTERACTIVE_TOKEN
        task.Principal.RunLevel = 0
        settings = task.Settings
        settings.StartWhenAvailable = True
        settings.DisallowStartIfOnBatteries = False
        settings.StopIfGoingOnBatteries = False
        settings.RunOnlyIfNetworkAvailable = False
        settings.AllowDemandStart = True
        settings.Enabled = True
        settings.WakeToRun = True  # Best effort, subject to firmware and Windows power policy.
        settings.MultipleInstances = 2  # ignore a new trigger while still working
        # Keep the worker alive through the longest allowed lease and shutdown.
        # A crash is recovered by the independent one-minute trigger below.
        settings.ExecutionTimeLimit = 'PT70M'
        trigger = task.Triggers.Create(1)  # time, with a one minute recovery interval
        trigger.StartBoundary = (dt.datetime.now() + dt.timedelta(seconds=45)).isoformat(timespec='seconds')
        trigger.Enabled = True
        trigger.Repetition.Interval = 'PT1M'
        # Also recover on the first login following a crash, power loss or sign-out.
        login = task.Triggers.Create(9)  # TASK_TRIGGER_LOGON
        login.UserId = self.user
        login.Enabled = True
        action = task.Actions.Create(0)
        action.Path = str(self.exe)
        action.WorkingDirectory = str(self.script.parent)
        action.Arguments = self.args(token)
        # TASK_CREATE only. Do not replace an existing scheduled task.
        job = self.root.RegisterTaskDefinition(name, task, 2, self.user, None, 3)
        if not self.ready(token):
            raise RuntimeError('Scheduler validation failed')
        job.Run('')

    def owned(self, job, token):
        definition = job.Definition
        if definition.Actions.Count != 1:
            return False
        action = definition.Actions.Item(1)
        return (job.Name == self.name(token) and Path(action.Path) == self.exe and
                action.Arguments == self.args(token) and Path(action.WorkingDirectory) == self.script.parent)

    def ready(self, token, running=False):
        job = self.root.GetTask(self.name(token))
        if not job.Enabled or (running and job.State != 4) or not self.owned(job, token):
            return False
        triggers = job.Definition.Triggers
        return (triggers.Count == 2 and triggers.Item(1).Type == 1 and triggers.Item(1).Enabled
                and triggers.Item(1).Repetition.Interval == 'PT1M'
                and triggers.Item(2).Type == 9 and triggers.Item(2).Enabled
                and job.Definition.Settings.WakeToRun and job.Definition.Settings.StartWhenAvailable
                and not job.Definition.Settings.DisallowStartIfOnBatteries
                and not job.Definition.Settings.StopIfGoingOnBatteries
                and job.Definition.Principal.LogonType == 3)

    def remove(self, token):
        job = self.root.GetTask(self.name(token))
        if not self.owned(job, token):
            raise RuntimeError('Will not modify an unrelated task')
        self.root.DeleteTask(self.name(token), 0)


# Controller and per-user state.


ROOT = Path(os.environ['LOCALAPPDATA']) / 'RuralAV' / 'CloudPower'

GRACE = 90             # seconds to cover a delayed start after an uncertain click
CHECK_IN = 300         # no human/agent check-in -> request stop
MAX_MINUTES = 60
START_WAIT = 40
POLL = 4


def say(text):
    if sys.stdout:
        print(text, flush=True)


def clock(t):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))


def reason(exc):
    if isinstance(exc, Unsafe):
        return str(exc)
    return type(exc).__name__ + '，请检查专用 Edge 登录、网络及计划任务。'


def alert(text):
    # A timeout or dismissed warning cannot block a retry.
    import win32ts
    with suppress(Exception):
        win32ts.WTSSendMessage(0, -1, 'RuralAV 云机关机警告', text, 0x30, 75, False)


def note(text):
    with suppress(OSError):
        with (ROOT/'power.log').open('a', encoding='utf-8') as f:
            f.write(clock(time.time()) + '  ' + text + '\n')
    say(text)


@contextmanager
def lock(name, timeout=8):
    # Windows releases the lock even if the owning process is terminated.
    until = time.monotonic() + timeout
    with (ROOT / (name+'.lock')).open('a+b') as stream:
        stream.seek(0)
        while True:
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                require(time.monotonic() < until, '另一个操作尚未退出，请稍后重试。')
                time.sleep(.15)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def browser(visible=False, timeout=10):
    with lock('profile', timeout):
        p = Portal(ROOT/'edge', visible=visible)
        try:
            yield p
        finally:
            with suppress(Exception):
                p.close()


def read_state():
    path = ROOT/'state.json'
    if not path.exists():
        return {}
    s = json.loads(path.read_text(encoding='utf-8'))
    require(s['instance'] == TARGET, '本地记录不匹配。请立即通过平台核实关机。')
    Schedule.name(s['id'])
    return s


def save(s):
    # Write-ahead metadata. No browser data is exported to this file or to logs.
    tmp = ROOT/'state.next'
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(s, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ROOT/'state.json')


def new_state(phase):
    return dict(instance=TARGET, id=uuid4().hex, phase=phase, created=time.time(),
                seen=False, attempted=0, checked_off=False)


def active(s):
    return bool(s and s['phase'] not in ('done', 'aborted'))


def owned(s, token):
    return active(s) and s['id'] == token


def remaining(s):
    # A backwards wall-clock adjustment cannot add time.
    now = time.time()
    mono = time.monotonic()
    if now < (s['attempted'] or s['created']) or mono < s['mono']:
        return 0
    return max(0, min(s['until']-now, s['until_mono']-mono,
                      s['hard']-now, s['hard_mono']-mono))


def expires(s):
    return clock(time.time()+remaining(s))


def power_status():
    try:
        return win32api.GetSystemPowerStatus()
    except Exception:
        return {}  # An unavailable sensor must never disable the deadline.


def power_risk(s, power):
    if power.get('ACLineStatus') != 0:
        return ''
    if s.get('on_ac'):
        return '外接电源中断'
    level = power.get('BatteryLifePercent', 255)
    flags = power.get('BatteryFlag', 255)
    if 0 <= level <= 20 or (flags != 255 and flags & 6):
        return '电池电量偏低'
    return ''


def ready_to_start(token):
    with lock('state'):
        s = read_state()
        return (owned(s, token) and s['phase'] == 'sent' and remaining(s) > 8 and
                time.time()-s['attempted'] < START_WAIT - 5 and
                not power_risk(s, power_status()) and Schedule(ENTRY).ready(token, running=True))


def start_timer(s, minutes, *, backup=False):
    power = power_status()
    require(not power_risk(s, power), '电池电量偏低，请先接通电源。未开机。')
    now, mono = time.time(), time.monotonic()
    duration = minutes*60
    short = duration if backup else min(duration, CHECK_IN)
    s.update(phase='backup' if backup else 'sent', attempted=0 if backup else now,
             mono=mono, on_ac=power.get('ACLineStatus') == 1,
             hard=now+duration,
             hard_mono=mono+duration, until=now+short, until_mono=mono+short)


def keep():
    with lock('state'):
        s = read_state()
        require(s.get('phase') == 'live' and remaining(s) > 0,
                '没有可续用的限时任务，已到期的任务不能恢复。')
        require(not power_risk(s, power_status()), '电源状态异常，无法续用，请确认停机。')
        require(Schedule(ENTRY).ready(s['id'], running=True), '关机任务不在运行，请立即核实并关机。')
        s['until'] = min(time.time()+CHECK_IN, s['hard'])
        s['until_mono'] = min(time.monotonic()+CHECK_IN, s['hard_mono'])
        save(s)
        note('已确认仍在使用。下次请求关机时间 ' + expires(s) + '，最晚 ' + clock(s['hard']))


def remove_job(token):
    try:
        Schedule(ENTRY).remove(token)
    except Exception:
        # If a previous process has already removed it this is a no-op. A remaining
        # trigger can only see a finished or stale generation and retire itself.
        pass


def cancel_start(token):
    with lock('state'):
        s = read_state()
        if not owned(s, token):
            return
        if s['phase'] in ('arming', 'ready'):
            s['phase'] = 'aborted'
        else:
            s['phase'] = 'stopping'
        save(s)
    if s['phase'] == 'aborted':
        remove_job(token)
        note('启动已取消，没有发出启动请求。')
    else:
        note('启动结果未确认。已要求后台立即关机，请在平台核对。')


def prepare():
    """Run the stop-only worker before granting a possible foreground start."""
    with lock('state'):
        old = read_state()
        # Crash before registering the task leaves no process to retire this record.
        # Only reclaim a never-armed launch. A sent start must always be checked.
        if (old.get('phase') in ('arming', 'ready') and not old.get('attempted')
                and time.time()-old['created'] >= 135):
            old['phase'] = 'aborted'
            save(old)
            remove_job(old['id'])
        require(not active(old), '已有未结束任务，拒绝重复开机或重置时限。')
        require((ROOT/'edge').is_dir(), '请先在菜单中选 1 登录专用 Edge，再核对目标。')
        s = new_state('arming')
        token = s['id']
        save(s)
    try:
        note('正在让独立的计划任务核对指定云机。验证通过前不会开机。')
        scheduler = Schedule(ENTRY)
        scheduler.install(token)
        until = time.monotonic()+65
        while True:
            with lock('state'):
                s = read_state()
            require(owned(s, token), s.get('problem', '开机已取消或后台预检失败。'))
            require(s['phase'] != 'stopping', '已收到停止要求，放弃开机。')
            if s['phase'] == 'ready':
                require(scheduler.ready(token, running=True), '后台关机任务没有运行。')
                return token, scheduler
            require(time.monotonic() < until, '后台任务未按时回应。')
            time.sleep(.35)
    except BaseException:
        cancel_start(token)
        raise


def check():
    token, _ = prepare()
    try:
        with lock('state'):
            s = read_state()
            require(owned(s, token) and s['phase'] == 'ready', '预检期间任务发生变化。')
            s['phase'] = 'aborted'
            save(s)
        remove_job(token)
        say('只读检查通过。后台已找到 ' + TARGET + ' 并确认已关机。未点击启停按钮。')
    except BaseException:
        cancel_start(token)
        raise


def shutdown_time(value):
    try:
        return dt.datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
    except (ValueError, TypeError):
        raise Unsafe('无法核对平台最近关机时间，请人工检查。') from None


def backup(minutes):
    """Arm a fixed deadline on a separately logged-in Windows machine, without starting."""
    require(1 <= minutes <= MAX_MINUTES, '备用倒计时范围为 1 至 60 分钟。')
    token, scheduler = prepare()
    try:
        with lock('state'):
            s = read_state()
            require(owned(s, token) and s['phase'] == 'ready' and
                    0 <= time.time()-s['verified'] < 60 and scheduler.ready(token, running=True),
                    '备用关机任务未就绪，请勿开机。')
            shutdown_time(s['baseline'])
            start_timer(s, minutes, backup=True)
            save(s)
    except BaseException:
        cancel_start(token)
        raise
    note('备用关机任务已就绪。仅核对并停止 ' + TARGET + '，截止时间 ' + clock(s['hard']) + '。')
    say('本机不会开机。请保持本机独立供电、联网和登录。主机续用不会推迟此截止时间。')


def start(minutes):
    require(1 <= minutes <= MAX_MINUTES, '时长只接受 1 到 60 的整数分钟。')
    token, scheduler = prepare()
    try:
        with browser() as p:
            view = p.read()
            require(view.off, '指定实例不处于已关机状态，未接管。')
            with lock('state'):
                s = read_state()
                require(owned(s, token) and s['phase'] == 'ready' and
                        0 <= time.time()-s['verified'] < 60 and scheduler.ready(token, running=True),
                        '关机保护失效，拒绝开机。')
                shutdown_time(s['baseline'])
                require(view.last_off == s['baseline'], '预检之后运行记录有变化，取消开机。')
                # Persist the deadline before *any* click. Only the foreground command
                # can ever send a start, and it never retries a failed/ambiguous start.
                start_timer(s, minutes)
                save(s)
            note('关机保护已就绪。无续用时将在 ' + expires(s) + ' 请求停止。')
            p.action('启动', lambda: ready_to_start(token), last_off=s['baseline'])
            while ready_to_start(token):
                time.sleep(1.5)
                v = p.read()
                if v.status in BUSY:
                    with lock('state'):
                        s = read_state()
                        require(owned(s, token) and s['phase'] == 'sent' and remaining(s) > 0,
                                '启动期间收到停止请求或已到期。')
                        s.update(seen=True, phase='live')
                        save(s)
                    note(TARGET + ' 平台状态 ' + v.status + '。计时已含排队和部署。')
                    say('到 ' + expires(s) + ' 自动请求停止，最多续用到 ' + clock(s['hard']) + '。')
                    say('用完请在菜单中选 6 立即关机。保持 Windows 登录、联网和电脑唤醒。')
                    return
                require(v.off, '开机未获确认。')
        raise Unsafe('未观察到启动后的状态变化，不会第二次点击启动。')
    except BaseException:
        cancel_start(token)
        raise


def stopping(token):
    with lock('state'):
        s = read_state()
        return owned(s, token) and s['phase'] == 'stopping'


def confirm_off(token, view):
    if not view.off:
        return False
    with lock('state'):
        s = read_state()
        if not owned(s, token) or s['phase'] != 'stopping':
            return False
        if s['attempted'] and not s['seen'] and time.time()-s['attempted'] < GRACE:
            return False
        s.update(phase='done', checked_off=True, finished=time.time())
        save(s)
    note(TARGET + ' 连续两次刷新均为已关机，停止按钮已禁用。')
    remove_job(token)
    return True


def stop_round(token):
    # Hold the profile lock across both navigations and the optional one-row action.
    # A second process (manual or scheduled) revalidates the generation under that lock.
    with browser(timeout=12) as p:
        if not stopping(token):
            return False
        view = p.read()
        if view.off:
            time.sleep(2)
            return confirm_off(token, p.read())
        require(view.status in STOPPING | BUSY, '状态与按钮矛盾，无法确认停止。')
        with lock('state'):
            s = read_state()
            if not owned(s, token) or s['phase'] != 'stopping':
                return False
            baseline = s.get('baseline')
            if baseline is not None and view.status in BUSY and view.last_off != baseline:
                require(shutdown_time(view.last_off) > shutdown_time(baseline),
                        '最近关机时间异常，未执行自动关机。')
                # A shutdown followed by another start belongs to a different run.
                s.update(phase='aborted', problem='上轮已结束，当前运行不属于本次保护。')
                save(s)
                note(s['problem'])
                remove_job(token)
                alert(TARGET + ' 已再次启动，旧任务不会停止新一轮。请检查平台。')
                return False
            s['seen'] = True
            save(s)
        if view.status in BUSY and view.stop and not view.start:
            note('状态为' + view.status + '，请求停止指定云机。')
            p.action('停止', lambda: stopping(token), last_off=baseline)
        else:
            note('状态为' + view.status + '，停止尚不可用，等待刷新。')
        time.sleep(2)
        value = p.read()
        if value.off:
            time.sleep(2)
            return confirm_off(token, p.read())
        return False


def stop():
    with lock('state'):
        s = read_state()
        existing = active(s)
        if existing:
            s['phase'] = 'stopping'
            save(s)
    if not existing:
        # Never leave a latent request for a later, unrelated session after login fails.
        with browser() as p:
            first = p.read()
            if first.off and p.read().off:
                note(TARGET + ' 已关机，未点击任何启停按钮。')
                return
            with lock('state'):
                s = read_state()
                if not active(s):
                    s = new_state('stopping')
                    s['seen'] = True
                    s['baseline'] = first.last_off
                else:
                    s['phase'] = 'stopping'
                save(s)
    token = s['id']
    # The user may be recovering an orphaned lease after a machine or scheduler failure.
    try:
        scheduler = Schedule(ENTRY)
        try:
            ready = scheduler.ready(token)
        except Exception:
            ready = False
        if not ready:
            scheduler.install(token)
    except Exception:
        say('关机计划未确认可用，将直接尝试停机。请保持本窗口打开。')
    note('已记录立即停止要求，等待平台确认。')
    until = time.monotonic()+85
    while time.monotonic() < until:
        try:
            if stop_round(token):
                return
        except Exception as e:
            note('尚未确认关机。' + reason(e))
        with lock('state'):
            current = read_state()
        require(current['id'] == token, '期间出现新任务，请重新核对平台。')
        require(current['phase'] != 'aborted', current.get('problem', '本次关机未确认。'))
        if current['phase'] == 'done' and current['checked_off']:
            say('后台已确认 ' + TARGET + ' 已关机。')
            return
        time.sleep(POLL)
    raise Unsafe('仍未确认关机，可能继续计费。立即到平台查看并停止指定实例。')


def preflight(token):
    try:
        with browser() as p:
            view = p.read()
            require(view.off, '启动要求平台为已关机且停止键禁用。')
    except Exception as e:
        error = reason(e)
    else:
        error = None
    with lock('state'):
        s = read_state()
        if owned(s, token) and s['phase'] == 'arming':
            if error:
                s.update(phase='aborted', problem=error)
                note('后台预检失败。' + error)
            else:
                s.update(phase='ready', verified=time.time(), baseline=view.last_off)
            save(s)


def watch(token):
    # This is the only scheduled entry point. It has no code path to launch an instance.
    Schedule.name(token)
    kernel = ctypes.windll.kernel32
    kernel.SetThreadExecutionState(0x80000001)  # inhibit idle sleep only while this thread lives
    try:
        first_pass = True
        login_warned = False
        warn_at = time.monotonic()+30
        while True:
            with lock('state'):
                s = read_state()
                if not owned(s, token):
                    remove_job(token)
                    return
                phase = s['phase']
                if phase in ('arming','ready') and not 0 <= time.time()-s['created'] < 135:
                    s.update(phase='aborted', problem='启动程序已退出或准备超时。')
                    save(s)
                    continue
                if phase == 'backup' and remaining(s) <= 0:
                    s['phase'] = phase = 'stopping'
                    s['stop_reason'] = '备用关机时间已到'
                    save(s)
                    note('备用关机时间已到，核实本轮运行并请求停止。')
                if phase in ('sent','live'):
                    # Only the original preflight worker may wait out a lease. On
                    # restart we cannot assume the user, network or clock survived.
                    power = power_status()
                    issue = power_risk(s, power)
                    if first_pass:
                        issue = '后台恢复运行，发现上次尚未关机'
                    elif remaining(s) <= 0:
                        issue = issue or '使用时间已到'
                    elif phase == 'sent' and time.monotonic()-s['mono'] >= START_WAIT:
                        issue = issue or '启动过程被中断'
                    if issue:
                        s['phase'] = phase = 'stopping'
                        s['stop_reason'] = issue
                        save(s)
                        note(issue + '，立即请求关机。')
                    elif not s.get('on_ac') and power.get('ACLineStatus') == 1:
                        s['on_ac'] = True
                        save(s)
                first_pass = False
                if phase != 'stopping':
                    warn_at = time.monotonic()+30
            if phase == 'arming':
                preflight(token)
                continue
            if phase == 'stopping':
                login_needed = False
                try:
                    if stop_round(token):
                        return
                except Exception as e:
                    login_needed = isinstance(e, LoginRequired)
                    note('自动停止仍未确认。' + reason(e))
                if (time.monotonic() >= warn_at or (login_needed and not login_warned)) and stopping(token):
                    detail = '专用 Edge 已返回登录页，请立即在平台手动核实并停止指定实例。' if login_needed else '请立即检查平台。'
                    alert(TARGET + ' 未确认已关机，可能还在计费！' + detail + URL)
                    login_warned = login_warned or login_needed
                    warn_at = time.monotonic()+180
                time.sleep(POLL)
            else:
                time.sleep(1)
    finally:
        kernel.SetThreadExecutionState(0x80000000)


def login():
    with lock('state'):
        s = read_state()
        require(not active(s) or s['phase'] == 'stopping',
                '限时使用期间请勿占用关机浏览器。需要重新登录时请先执行 stop 并核对平台。')
    say('请在专用 Edge 窗口手动登录，进入开发环境列表。看到目标后窗口会自动关闭。')
    say('登录时请勿点击任何启停按钮。若云机仍在计费，请优先在常用浏览器手动停止它。')
    with browser(visible=True) as p:
        p.navigate()
        # Do not let an abandoned login window block a stop attempt indefinitely.
        try:
            p.target().first.wait_for(state='visible', timeout=90000)
        except Exception:
            raise Unsafe('90 秒内未看到指定实例，请重新运行 login。') from None
        p.inspect()
    with browser() as p:
        v = p.read()
    say('专用 Edge 重开后仍可读取目标。' + TARGET + ' 当前为' + v.status + '。未启停。')


def status():
    with lock('state'):
        s = read_state()
    if active(s):
        if s['phase'] == 'backup':
            say('本机作为备用机，固定关机时间 ' + expires(s) + '。本机不能开机或续用。')
        elif s['phase'] in ('sent','live'):
            say('预计发出停止请求 ' + expires(s) + '，最多续用到 ' + clock(s['hard']))
        elif s['phase'] == 'stopping':
            say('已请求关机，目前等待平台确认。')
        else:
            say('后台正在准备关机保护。')
        try:
            ok = Schedule(ENTRY).ready(s['id'], running=True)
        except Exception:
            ok = False
        if not ok:
            say('警告，关机计划未就绪，请立即核实并手动停止。')
    else:
        say('当前没有本脚本的有效限时任务。')
    require((ROOT/'edge').is_dir(), '专用浏览器还未登录，请在菜单中选 1。')
    with browser() as p:
        v = p.read()
    require(v.status != OFF or v.off, '关机状态与按钮不一致，不能判定停止。')
    say(TARGET + ' 平台状态为' + v.status + '。')
    if not v.off and not active(s):
        say('警告，该实例没有限时保护，请尽快选 6 立即关机。')


def prompt_start():
    say('仅启动云南的 ' + TARGET + '。按量计费，实际扣费以平台为准。')
    say('5 分钟未续用、外接电源中断或电池电量偏低时会请求停止。请保持本机开机、联网并登录 Windows。')
    value = input('最多使用多少分钟（1 到 60，默认 5，输入 0 退出）？ ').strip() or '5'
    if value == '0':
        return
    require(value.isascii() and value.isdecimal() and len(value) <= 2 and 1 <= int(value) <= MAX_MINUTES,
            '时长无效，没有开机。')
    minutes = int(value)
    say(f'按整套每小时 9.40 元、按分钟折算，{minutes} 分钟约 {9.4*minutes/60:.2f} 元。')
    say('此为估算。停机延迟、计费粒度和其他费用可能使实际金额更高。')
    if input('确认要启动计费实例请输入 START，其他输入取消。 ').strip() == 'START':
        start(minutes)
    else:
        say('已取消，未开机。')


def prompt_backup():
    say('仅在另一台独立供电、联网的 Windows 电脑上使用。须先登录，目标须已关机。')
    say('从备用任务就绪起倒计时，到期只尝试停止 ' + TARGET + ' 的下一次运行。')
    value = input('固定倒计时分钟数（1 至 60，回车取消） > ').strip()
    if not value:
        return
    require(value.isascii() and value.isdecimal() and len(value) <= 2 and 1 <= int(value) <= MAX_MINUTES,
            '时长无效，未设置备用任务。')
    if input('主机续用不能延长此期限。输入 GUARD 确认，其他输入取消 > ').strip() == 'GUARD':
        backup(int(value))
    else:
        say('未设置备用任务。')


def menu(command=None):
    items = {
        '1': ('login', '登录平台', login),
        '2': ('check', '只读检查', check),
        '3': ('start', '限时开机', prompt_start),
        '4': ('status', '查看状态', status),
        '5': ('keep', '续用 5 分钟', keep),
        '6': ('stop', '立即关机', stop),
        '7': ('backup', '备用机定时关机', prompt_backup),
    }
    if command:
        for name, _, action in items.values():
            if name == command:
                action()
                return
        raise Unsafe('未知操作。请双击云机管理.cmd 选择操作。')

    say(f'云南昇腾云机  |  {TARGET}')
    say('开机需输入 START。5 分钟未续用会请求关机，退出菜单不会立即停机。')
    say('请保持电脑开机、联网并登录 Windows。用完选 6，确认平台显示已关机。')
    if not (ROOT/'edge').is_dir():
        say('首次使用请先选 1 登录，再选 2 做只读检查。')
    while True:
        say('')
        say('    '.join(f'[{key}] {items[key][1]}' for key in '123'))
        say('    '.join(f'[{key}] {items[key][1]}' for key in '456'))
        say('[7] 备用机定时关机（只在另一台电脑上设置）')
        try:
            key = input('[0] 退出菜单    请选择操作并回车 > ').strip()
        except (EOFError, KeyboardInterrupt):
            return
        if key == '0':
            return
        if key not in items:
            say('请输入 0 到 7。')
            continue
        try:
            items[key][2]()
        except (Exception, KeyboardInterrupt) as exc:
            note('操作未完成。' + reason(exc))
            if key in '356':
                say('如未确认已关机，请立即到平台核实并停止目标实例。' + URL)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '_watch':
        ROOT.mkdir(parents=True, exist_ok=True)
        watch(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=TARGET + ' 专用启停工具。默认只读。', allow_abbrev=False)
    subs = parser.add_subparsers(dest='cmd')
    actions = {'login': login, 'status': status, 'check': check, 'keep': keep, 'stop': stop,
               'prompt-start': prompt_start}
    for cmd in actions:
        subs.add_parser(cmd)
    sub = subs.add_parser('menu', help='打开交互菜单，开机需输入 START。')
    sub.add_argument('command', nargs='?', choices=['login', 'check', 'start', 'status', 'keep', 'stop', 'backup'])
    sub = subs.add_parser('start', help='自动化专用，直接启动计费实例。')
    sub.add_argument('minutes', nargs='?', type=int, default=5)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.cmd == 'menu':
        menu(args.command)
    elif args.cmd == 'start':
        start(args.minutes)
    else:
        actions[args.cmd or 'status']()


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        note('操作未完成。' + reason(exc))
        if len(sys.argv) > 1 and sys.argv[1] in ('_watch','start','stop','prompt-start','menu'):
            say('请核对平台实际状态。' + URL)
        sys.exit(1)
