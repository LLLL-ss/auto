"""启动 CARLA 0.9.16 动态交通，自动打开识别客户端。请在车辆面板手动开启自动输出。"""
from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
import webbrowser

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / '01_软件' / 'rural_av_sim'))
import start_simulation as sim
from traffic.ambient import AmbientTraffic, add_traffic_counts, require_counts
from traffic.scene_process import TrafficProcess
from ruralav.carla_session import DEFAULT_MAP, SESSION_ENV, TOWN, MapSession, available_towns, client_profile


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    add_traffic_counts(result)
    result.add_argument('--fps', type=int, metavar='5–30', help='仿真目标帧率，默认 30。显式设置时相机也按此频率采样')
    result.add_argument('--camera-fps', type=int, metavar='0|5–30',
                        help='单独设置相机采样频率，0 表示每个仿真步采样。省略帧率参数时，实时画面视觉和无导航跟线默认 30，路线导航默认 0')
    result.add_argument('--camera-supersample', type=int, choices=(1, 2),
                        help='相机每边渲染倍率，1 为原生，2 为 1280×960 采样。默认 2，Town03 默认 1。均输出 640×480')
    result.add_argument('--seed', type=int, default=42, help='后台交通随机种子，默认 42')
    modes = result.add_mutually_exclusive_group()
    modes.add_argument('--route', action='store_true', help='保留路线导航入口，加载地图路线，车辆仍由相机视觉控制')
    modes.add_argument('--live-vision', action='store_true', help='使用与实时摄像头共用的视觉选路、转向和停车规则')
    modes.add_argument('--local-lane', action='store_true', help='无导航跟线兼容入口，等同于 --live-vision')
    result.add_argument('--no-client', dest='with_client', action='store_false', help='仅启动仿真车端和背景交通')
    result.add_argument('--with-client', action='store_true', help='同时启动识别客户端')
    result.set_defaults(with_client=True)
    result.add_argument('--map', '--carla-map', dest='carla_map', default=DEFAULT_MAP,
                        help='初始地图，如 Town07，默认 Town10HD_Opt。启动后可在软件中切换')
    result.add_argument('--carla-spawn-index', type=int, help='自车生成点，Town10HD_Opt 默认 83，其余自动选择')
    result.add_argument('--offscreen', action='store_true', help='隐藏 CARLA 游戏窗口')
    result.add_argument('--no-browser', action='store_true', help='不自动打开车端网页')
    result.add_argument('--capture', action='store_true', help='保存原始仿真画面及车辆遥测')
    result.add_argument('--timeout', type=float, default=180., help=argparse.SUPPRESS)
    return result


def parse_args(argv=None):
    args = parser().parse_args(argv)
    # The legacy lane option is an alias for camera vision.
    args.local_lane = args.local_lane or args.live_vision
    args.live_vision = args.live_vision or args.local_lane
    # Explicit --fps retains the legacy camera interval, including --fps 30.
    args.auto_camera_fps = args.camera_fps is None and args.fps is None
    if args.camera_fps is None:
        args.camera_fps = args.fps if args.fps is not None else (30 if args.live_vision else 0)
    if args.fps is None:
        args.fps = 30
    if not 5 <= args.fps <= 30:
        parser().error('--fps 应在 5 到 30 之间')
    if args.camera_fps != 0 and not 5 <= args.camera_fps <= 30:
        parser().error('--camera-fps 应为 0 或 5 到 30 之间的整数')
    if args.vehicles < 0 or args.walkers < 0:
        parser().error('--vehicles 和 --walkers 必须为非负整数')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser().error('--timeout 必须大于 0')
    if not TOWN.fullmatch(args.carla_map):
        parser().error('地图名应为 Town07、Town10HD_Opt 等本机城镇名')
    if args.carla_spawn_index is not None and args.carla_spawn_index < 0:
        parser().error('请选择有效的非负出生点编号')
    return args


def validate_state(state, *, local_lane):
    """Reject a service with the wrong camera/mode before spawning traffic."""
    if state.get('mode') != 'CARLA' or not state.get('backend_ok'):
        raise RuntimeError(f'Local CARLA camera service is not ready: {state}')
    if state.get('local_lane') is not local_lane:
        raise RuntimeError('CARLA service mode does not match this launcher')
    navigation = not local_lane
    if state.get('route_enabled') is not navigation:
        raise RuntimeError('CARLA navigation mode does not match this launcher')
    if (state.get('route_error') or state.get('watchdog_fired') or state.get('watchdog_count')
            or state.get('collision_count') or state.get('collision_latched') or state.get('gear') != 'N'):
        raise RuntimeError(f'CARLA service reports an unsafe startup state: {state}')
    if not local_lane and not state.get('route_available'):
        raise RuntimeError(f'CARLA route planner is unavailable: {state}')


def listener_owners(ports):
    """Find local IPv4 listener PIDs without connecting to other sessions."""
    table = ctypes.WinDLL('iphlpapi').GetExtendedTcpTable
    table.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
                      ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    table.restype = ctypes.c_uint32
    size = ctypes.c_uint32(4096)
    for _ in range(4):
        buf = ctypes.create_string_buffer(size.value)
        status = table(buf, ctypes.byref(size), 0, socket.AF_INET, 3, 0)  # TCP_TABLE_OWNER_PID_LISTENER
        if status != 122:  # ERROR_INSUFFICIENT_BUFFER
            break
    if status:
        raise ctypes.WinError(status)
    owners = {}
    for index in range(struct.unpack_from('<I', buf)[0]):
        _, addr, port, _, _, pid = struct.unpack_from('<6I', buf, 4 + 24 * index)
        port = socket.ntohs(port & 65535)
        if addr in (0, 0x0100007f) and port in ports:
            owners.setdefault(port, set()).add(pid)
    return owners


class ProcessJob:
    """Windows kernel job so closing this host cannot orphan its simulator."""
    def __init__(self):
        self.handle = None
        if os.name != 'nt':
            return
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self._kernel = kernel
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel.CloseHandle.restype = ctypes.c_int
        kernel.QueryInformationJobObject.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                                     ctypes.c_uint32, ctypes.c_void_p)
        kernel.QueryInformationJobObject.restype = ctypes.c_int
        handle = kernel.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())

        class Basic(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong),
                        ('PerJobUserTimeLimit', ctypes.c_longlong),
                        ('LimitFlags', ctypes.c_uint32), ('MinimumWorkingSetSize', ctypes.c_size_t),
                        ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', ctypes.c_uint32),
                        ('Affinity', ctypes.c_size_t), ('PriorityClass', ctypes.c_uint32),
                        ('SchedulingClass', ctypes.c_uint32)]

        class Counters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in
                        ('ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
                         'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]

        class Extended(ctypes.Structure):
            _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', Counters),
                        ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                        ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel.SetInformationJobObject.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                                   ctypes.c_uint32)
        kernel.SetInformationJobObject.restype = ctypes.c_int
        if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error()
            kernel.CloseHandle(handle)
            raise ctypes.WinError(error)
        kernel.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        kernel.AssignProcessToJobObject.restype = ctypes.c_int
        self.handle = handle

    def attach(self, process):
        if self.handle is not None:
            self.attach_handle(process._handle)

    def attach_handle(self, handle):
        if self.handle is not None and not self._kernel.AssignProcessToJobObject(self.handle, handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def owns_ports(self, *ports):
        # Windows venv launchers delegate to a child interpreter. Verify job
        # membership instead of requiring the port owner to be the launcher PID.
        owners = listener_owners(ports)
        buf = ctypes.create_string_buffer(8192)
        if not self._kernel.QueryInformationJobObject(self.handle, 3, buf, len(buf), None):
            raise ctypes.WinError(ctypes.get_last_error())
        count = struct.unpack_from('<I', buf, 4)[0]
        members = set(struct.unpack_from(f'@{count}P', buf, 8))
        for port, pids in owners.items():
            if not pids <= members:
                raise RuntimeError(f'端口 {port} 已被另一进程接管，结束本次启动。')
        return all(port in owners for port in ports)

    def close(self):
        if self.handle is not None:
            self._kernel.CloseHandle(self.handle)
            self.handle = None


class Runtime:
    """OS and CARLA boundary kept injectable for tests without running CARLA."""
    def __init__(self, root=None, *, clock=time.monotonic, sleep=time.sleep, output=print):
        self.root = Path(root).expanduser().resolve() if root else sim.carla_root()
        self.clock, self.sleep, self.output = clock, sleep, output
        self.job = None
        self.traffic = None

    def preflight(self):
        runtime = self.root / 'runtime'
        engine = next(runtime.rglob('CarlaUE4-Win64-Shipping.exe'), None)
        api = self.root / 'PythonAPI' / 'site-packages'
        server = PROJECT / '车载服务端' / 'run.py'
        if struct.calcsize('P') != 8 or Path(sys.executable).resolve() != (self.root / 'venv/Scripts/python.exe').resolve():
            raise RuntimeError(f'请从 CARLA 专用 Python 启动此入口：{self.root / "venv/Scripts/python.exe"}')
        if engine is None or not api.is_dir() or not server.is_file():
            raise RuntimeError(f'CARLA 运行时或本机车载服务端缺失：{self.root}')
        occupied = list(listener_owners([sim.RPC_PORT, sim.RPC_PORT + 1, sim.RPC_PORT + 2, 8000,
                                         sim.STREAM_PORT, sim.COMMAND_PORT, 28090]))
        if occupied:
            raise RuntimeError(f'本机 CARLA 端口已占用：{occupied}。请先关闭其他仿真服务。')
        return engine

    def _spawn(self, command, *, cwd, env, hidden=False):
        startup = None
        if hidden and os.name == 'nt':
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
        flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        process = subprocess.Popen(command, cwd=cwd, env=env, startupinfo=startup, creationflags=flags)
        try:
            self.job.attach(process)
        except BaseException:
            sim.stop_process(process)
            raise
        return process

    def start_engine(self, executable, args, env):
        # The Windows 0.9.16 Low shader set crashes during Town03 map load.
        quality = 'Epic' if args.carla_map == 'Town03' else 'Low'
        command = [str(executable), '/Game/Carla/Maps/' + args.carla_map, '-d3d12', '-windowed', f'-quality-level={quality}',
                   '-ResX=320', '-ResY=240', f'-fps={args.fps}', f'-ExecCmds=t.MaxFPS {args.fps}', '-nosound',
                   '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1600',
                   f'-ini:Engine:[SystemSettings]:t.MaxFPS={args.fps}']
        abslog = env.get('RURALAV_CARLA_ABSLOG', '').strip()
        if abslog:
            log_path = Path(abslog).expanduser().resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            command.append(f'-ABSLOG={log_path}')
        return self._spawn(command, cwd=executable.parent, env=env, hidden=args.offscreen)

    def start_server(self, args, env):
        command = [sys.executable, 'run.py', '--carla', '--carla-rpc-port', str(sim.RPC_PORT),
                   '--carla-map', args.carla_map]
        index = args.carla_spawn_index
        if index is None and args.carla_map == DEFAULT_MAP:
            index = 83
        if index is not None:
            command.extend(['--carla-spawn-index', str(index)])
        if args.local_lane:
            command.append('--carla-local-lane')
        if args.capture:
            directory = sim.CAPTURE_ROOT / 'rgb' / time.strftime('traffic-%Y%m%d_%H%M%S')
            command.extend(['--carla-capture-dir', str(directory)])
            self.output(f'仿真录像目录为 {directory}')
        command += ['--carla-stream-port', str(sim.STREAM_PORT), '--port', str(sim.COMMAND_PORT),
                    '--web-port', '28090', '--no-browser']
        # Re-evaluate on a map switch. Town03 already requires Epic shaders.
        scale = args.camera_supersample or (1 if args.carla_map == 'Town03' else 2)
        server_env = {**env, 'RURALAV_CAMERA_FPS': str(args.camera_fps),
                      'RURALAV_CARLA_SUPERSAMPLE': str(scale)}
        return self._spawn(command, cwd=PROJECT / '车载服务端', env=server_env)

    def stream(self):
        if not self.job.owns_ports(sim.STREAM_PORT, sim.COMMAND_PORT, 28090):
            return False, ''
        try:
            health = self._get('/healthz')
            return bool(health.get('ok') and health.get('frames', 0) > 0), health
        except (OSError, ValueError, http.client.HTTPException):
            return False, ''

    def _get(self, path):
        connection = http.client.HTTPConnection('127.0.0.1', sim.STREAM_PORT, timeout=2.)
        try:
            connection.request('GET', path)
            response = connection.getresponse()
            if response.status != 200:
                raise OSError(f'CARLA state endpoint returned HTTP {response.status}')
            return json.loads(response.read().decode('utf-8'))
        finally:
            connection.close()

    def state(self):
        return self._get('/state')

    def connect_carla(self):
        sys.path.insert(0, str(self.root / 'PythonAPI' / 'site-packages'))
        import carla

        client = carla.Client('127.0.0.1', sim.RPC_PORT)
        client.set_timeout(5.)
        return client, client.get_world()

    def start_traffic(self, client, world, state, args):
        map_name = world.get_map().name.rsplit('/', 1)[-1]
        if map_name != args.carla_map or state.get('map_name') != map_name:
            raise RuntimeError(f'请求 {args.carla_map}，当前 CARLA 地图为 {map_name}，相机地图为 {state.get("map_name")}')
        actors = world.get_actors().filter('vehicle.*')
        ego = [actor for actor in actors if actor.attributes.get('role_name') == 'ruralav_ego']
        if len(ego) != 1:
            raise RuntimeError(f'预期找到唯一的本次仿真自车，实际找到 {len(ego)} 辆。')
        if state.get('ego_id') is not None and int(state['ego_id']) != ego[0].id:
            raise RuntimeError('本机服务报告的自车与 CARLA 中的自车不一致。')
        import carla
        traffic = AmbientTraffic(client, world, ego[0], vehicles=args.vehicles,
                                 walkers=args.walkers, seed=args.seed, api=carla)
        initial = traffic.start()
        return traffic, initial

    def open_traffic(self, state, args):
        if args.vehicles:
            # A missing TM may be created by AmbientTraffic. An existing one must
            # belong to this job, via the adapter's ego.set_autopilot(False).
            self.job.owns_ports(8000)
        return TrafficProcess.open(self.job, _create_traffic, self.root, state, args)

    def start_client(self, args, env):
        client_dir = PROJECT / '01_软件' / 'rural_av_sim'
        script = client_dir / 'main.py'
        python = sim.find_client_python()
        config = HERE / client_profile(args.local_lane, args.live_vision)
        command = [str(python), str(script), 'live', f'http://127.0.0.1:{sim.STREAM_PORT}/video',
                   *([] if args.live_vision else ['--speed', '10']), '--no-record',
                   '--connect-vehicle', '--autoplay', '--config', str(config)]
        return self._spawn(command, cwd=client_dir, env=env)

    def open_dashboard(self):
        try:
            webbrowser.open_new_tab('http://127.0.0.1:28090/')
        except OSError as error:
            self.output(f'无法自动打开车端状态页：{error}')

    def stop(self, process, *, graceful=False):
        sim.stop_process(process, graceful=graceful)


def _create_traffic(root, state, args):
    runtime = Runtime(root=root)
    client, world = runtime.connect_carla()
    maps = client.get_available_maps()
    traffic, initial = runtime.start_traffic(client, world, state, args)
    return traffic, initial, maps


class ClientClosed(Exception):
    """The operator closed the GUI while CARLA was changing maps."""


class Session:
    """Own one simulator, local server, client and the actors created by AmbientTraffic."""
    def __init__(self, args, runtime):
        self.args, self.runtime = args, runtime
        self.processes = []
        self.maps = []
        self.initial = {}

    def _record(self, event, **data):
        """Optional observer used by the manual-output smoke test."""
        observer = getattr(self.runtime, 'record', None)
        if observer:
            observer(event, **data)

    def _launch(self, name, launch):
        process = launch()
        self.processes.append((name, process))
        self._record('launch', name=name, pid=getattr(process, 'pid', None))
        return process

    def _wait(self, predicate, timeout, description):
        deadline = self.runtime.clock() + timeout
        while self.runtime.clock() < deadline:
            if not self._alive():
                raise ClientClosed
            result = predicate()
            if result and result[0]:
                return result[1]
            self.runtime.sleep(.5)
        raise TimeoutError(f'{description} did not become ready within {timeout:g} seconds')

    def _alive(self):
        for name, process in self.processes:
            if process.poll() is not None:
                if name == '识别客户端' and process.returncode == 0:
                    return False
                raise RuntimeError(f'{name} exited with code {process.returncode}')
        return True

    def _wait_parked(self):
        # The first camera frame may arrive while the newly spawned ego settles.
        first = None

        def parked():
            nonlocal first
            state = self.runtime.state()
            validate_state(state, local_lane=self.args.local_lane)
            frame = state['frame_sequence']
            if not 0. <= state['speed_kmh'] < .1:
                first = None
            elif first is not None and frame > first:
                return True, state
            else:
                first = frame
            return False, None

        return self._wait(parked, 10., 'CARLA 自车空挡静止')

    def _start_scene(self, env, *, switching=False):
        runtime = self.runtime
        executable = runtime.preflight() if switching else self.executable
        self._launch('CARLA', lambda: runtime.start_engine(executable, self.args, env))
        self._wait(lambda: (runtime.job.owns_ports(sim.RPC_PORT), None), self.args.timeout, 'CARLA RPC')
        self._launch('车载服务端', lambda: runtime.start_server(self.args, env))
        self._wait(runtime.stream, 90., '本次 CARLA 相机流')
        state = self._wait_parked()
        self._record('ready', state=state)
        runtime.traffic, initial, maps = runtime.open_traffic(state, self.args)
        self.maps = available_towns(maps)
        if self.args.carla_map not in self.maps:
            raise RuntimeError(f'本机没有安装地图 {self.args.carla_map}')
        self._record('traffic', sample=initial)
        runtime.output(f"{self.args.carla_map} 背景交通已生成 {initial['vehicles']}/{self.args.vehicles} 辆车，"
                       f"{initial['walkers']}/{self.args.walkers} 名行人。")
        for warning in initial['warnings']:
            runtime.output(warning)
        # Preserve the default launcher acceptance check. Countryside maps may have
        # no suitable sidewalks at all. A shortfall there should not block playback.
        if not switching and self.args.carla_map == DEFAULT_MAP:
            require_counts(initial, self.args.vehicles, self.args.walkers)
        if not runtime.job.owns_ports(sim.RPC_PORT, sim.STREAM_PORT, sim.COMMAND_PORT, 28090):
            raise RuntimeError('本机仿真服务已退出。')
        self.initial = initial

    def _clear_traffic(self):
        runtime = self.runtime
        if runtime.traffic is None:
            return
        try:
            unresolved = runtime.traffic.close_and_verify()
            self._record('removed', unresolved=unresolved)
            if unresolved:
                runtime.output(f'仍未清理的背景 actor ID：{unresolved}')
        except Exception as error:
            runtime.output(f'背景交通清理报错，继续关闭本地仿真：{error}')
        finally:
            runtime.traffic = None

    def _stop(self, name, process):
        self.runtime.stop(process, graceful=(name == '车载服务端'))
        self._record('stopped', name=name, code=process.returncode)

    def _stop_scene(self):
        self._clear_traffic()
        # CARLA 0.9.16 on Windows can crash after repeated load_world calls with
        # populated traffic. Rebuild the owned backend and retain the GUI process.
        for entry in reversed(self.processes.copy()):
            if entry[0] in ('车载服务端', 'CARLA'):
                self._stop(*entry)
                self.processes.remove(entry)

    def _publish(self, request_id='', *, error='', progress=''):
        self.channel.publish(id=request_id, ready=not progress, error=error, progress=progress,
                             maps=self.maps, map_name=self.args.carla_map, local_lane=self.args.local_lane,
                             live_vision=self.args.live_vision,
                             vehicles=self.initial['vehicles'], walkers=self.initial['walkers'])

    def _switch(self, request, env):
        request_id = request['id']
        name, lane = request.get('map_name'), request.get('local_lane')
        vision = request.get('live_vision', False)
        if name not in self.maps or type(lane) is not bool or type(vision) is not bool or (vision and not lane):
            self._publish(request_id, error='本机没有此地图或模式无效，继续使用原场景。')
            return
        previous = self.args
        self._publish(request_id, progress='正在清理原场景的车辆和行人…')
        self._stop_scene()
        self.args = argparse.Namespace(**vars(previous))
        self.args.carla_map, self.args.local_lane, self.args.live_vision = name, lane, vision
        if self.args.auto_camera_fps:
            self.args.camera_fps = 30 if vision else 0
        if name != previous.carla_map:
            self.args.carla_spawn_index = None
        self._publish(request_id, progress=f'正在加载 {name}，等待相机首帧和背景交通…')
        try:
            self._start_scene(env, switching=True)
        except ClientClosed:
            raise
        except Exception as exc:
            self.runtime.output(f'切换失败，恢复原场景：{exc}')
            self._publish(request_id, progress=f'加载失败，正在恢复 {previous.carla_map}…')
            self._stop_scene()
            self.args = previous
            self._start_scene(env, switching=True)
            self._publish(request_id, error=f'{name} 加载失败，已恢复原场景。{exc}')
        else:
            self._publish(request_id)

    def run(self):
        with tempfile.TemporaryDirectory(prefix='ruralav-carla-') as folder:
            self.channel = MapSession(folder)
            return self._run()

    def _run(self):
        runtime = self.runtime
        try:
            self.executable = runtime.preflight()
            runtime.job = ProcessJob()
            env = os.environ.copy()
            env.update(RURALAV_CARLA_ROOT=str(runtime.root), PYTHONIOENCODING='utf-8',
                       PYTHONDONTWRITEBYTECODE='1')
            runtime.output('正在启动本机 CARLA 0.9.16，请等待相机首帧。')
            self._start_scene(env)
            if not self.args.no_browser:
                runtime.open_dashboard()
            if self.args.with_client:
                self._publish()
                client_env = {**env, SESSION_ENV: str(self.channel.folder)}
                self._launch('识别客户端', lambda: runtime.start_client(self.args, client_env))
                runtime.output('正在启动识别客户端。请在车辆面板中手动点击“开启自动输出”。')
            else:
                runtime.output('仿真车端和背景交通已就绪。可单独启动识别客户端。')
            runtime.output('关闭识别客户端、CARLA 窗口，或按 Ctrl+C 停止；退出前会清理本入口创建的背景车辆和行人。')
            last_frame = self.initial['frame']
            last_sample = last_summary = runtime.clock()
            while self._alive():
                request = self.channel.take_request() if self.args.with_client else None
                if request:
                    self._switch(request, env)
                    last_frame = self.initial['frame']
                    last_sample = last_summary = runtime.clock()
                    continue
                report = runtime.traffic.next_sample()
                now = runtime.clock()
                if now - last_sample >= .25:
                    self._record('traffic', sample=report)
                    if report['frame'] != last_frame and now - last_summary >= 15.:
                        runtime.output(f"行驶车辆 {report['moving_vehicles']}/{report['vehicles']}，"
                                       f"行走人数 {report['moving_walkers']}/{report['walkers']}。")
                        last_summary = now
                        last_frame = report['frame']
                    last_sample = now
            return 0
        except (KeyboardInterrupt, ClientClosed):
            runtime.output('正在停止本地 CARLA 仿真。')
            return 0
        finally:
            self._clear_traffic()
            for name, process in reversed(self.processes):
                try:
                    self._stop(name, process)
                except Exception as error:
                    runtime.output(f'停止{name}失败：{error}')
            if runtime.job is not None:
                try:
                    runtime.job.close()
                except Exception as error:
                    runtime.output(f'关闭本地进程作业失败：{error}')


def main(argv=None, *, runtime=None):
    args = parse_args(argv)
    if runtime is None and os.environ.get('RURALAV_ENTRY_SMOKE'):
        from traffic.smoke_start import SmokeRuntime
        runtime = SmokeRuntime(args)
    runtime = runtime or Runtime()
    try:
        return Session(args, runtime).run()
    except Exception as error:
        print(f'动态交通启动失败：{error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
