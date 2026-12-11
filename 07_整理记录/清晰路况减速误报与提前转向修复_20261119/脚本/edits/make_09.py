"""Writes 09_frontend_motion.json: visual motion is measured ahead in the front-end process."""
import json
from pathlib import Path

front = []
front.append(dict(
    old='''wiper observation, tracked obstacles, road probability and the two semantic
context maps read from the same forward pass.
"""
''',
    new='''wiper observation, tracked obstacles, road probability and the two semantic
context maps read from the same forward pass.

Visual motion (optical flow) can be measured here as well. It reads the image,
the detector's boxes, the wiper mask and its own history, plus one value the
rest of the pipeline changes: the camera pitch. The parent supplies the pitch
for each frame as soon as it is final, so the measurement is the one the parent
would make itself, made while the parent finishes the previous frame.
"""
'''))
front.append(dict(
    old='''        surface = segmenter.surface_context()
    return prob, person, surface, (time.perf_counter()-started)*1e3
''',
    new='''        surface = segmenter.surface_context()
    return prob, person, surface, (time.perf_counter()-started)*1e3


def front_motion(tracker, img, t, obstacles, occlusion_mask=None):
    """Visual motion from the previous frame to this one, and the time the measurement took (ms)."""
    started = time.perf_counter()
    result = (tracker.update(img, t, obstacles, occlusion_mask=occlusion_mask)
              if occlusion_mask is not None else tracker.update(img, t, obstacles))
    return result, (time.perf_counter()-started)*1e3


def measure_ahead(conn, tracker, img, t, obstacles, occlusion):
    """Front-end side of the look-ahead: wait for this frame's camera pitch, then measure the motion.

    The parent sends ("pitch", value) once it has finished the horizon update of the frame before this
    one. None means the parent is discarding this frame: nothing is measured, and the tracker keeps the
    history it had (the reset that follows clears it).
    """
    from .perception.traffic_light import split_lights
    reply = conn.recv()
    if reply[0] == "stop":
        raise EOFError("front end stopped while waiting for the camera pitch")
    if reply[0] != "pitch":
        raise RuntimeError(f"front end expected the camera pitch, received {reply[0]!r}")
    if reply[1] is None:
        return None
    tracker.cam.pitch = reply[1]
    # Light housings are not obstacles: the pipeline removes them before measuring motion.
    return front_motion(tracker, img, t, split_lights(obstacles)[0], occlusion)
'''))
front.append(dict(
    old='''        frame = np.ndarray((height, width, 3), np.uint8, buffer=shm.buf)
        conn.send(("ready", None))
''',
    new='''        frame = np.ndarray((height, width, 3), np.uint8, buffer=shm.buf)
        motion = None               # built when the parent sends its camera: FrontEndProcess.start_motion
        conn.send(("ready", None))
'''))
front.append(dict(
    old='''                if hazards:
                    hazards.reset()
                conn.send(("reset", None))
                continue
''',
    new='''                if hazards:
                    hazards.reset()
                if motion is not None:
                    motion.reset()
                conn.send(("reset", None))
                continue
            if kind == "motion":
                from .perception.motion import VisualMotionTracker
                motion = VisualMotionTracker(message[1], message[2])
                conn.send(("motion", None))
                continue
'''))
front.append(dict(
    old='''            segmented = front_segment(segmenter, img, obstacles, person_enabled, surface_enabled)
            conn.send(("frame", ((occlusion, observation.coverage, observation.confidence, observation.active,
                                  observation.note), obstacles, wiper_ms, detect_ms, segmented)))
''',
    new='''            segmented = front_segment(segmenter, img, obstacles, person_enabled, surface_enabled)
            measured = measure_ahead(conn, motion, img, t, obstacles, occlusion) if motion is not None else None
            conn.send(("frame", ((occlusion, observation.coverage, observation.confidence, observation.active,
                                  observation.note), obstacles, wiper_ms, detect_ms, segmented, measured)))
'''))
front.append(dict(
    old='''        self.owner, self.value, self.done = owner, None, False

    def result(self):
        if not self.done:
            self.value, self.done = self.owner._receive("frame"), True
        return self.value
''',
    new='''        self.owner, self.value, self.done = owner, None, False
        self.pitch = None
        self.pitch_sent = not owner.motion

    def provide(self, pitch):
        """Supply the camera pitch for this frame's motion measurement, once. None skips the measurement."""
        if not self.pitch_sent:
            self.pitch_sent = True
            self.pitch = None if pitch is None else float(pitch)
            self.owner._send(("pitch", self.pitch))

    def result(self):
        if not self.done:
            self.provide(None)      # nobody supplied the pitch: the frame is being discarded
            self.value, self.done = self.owner._receive("frame"), True
        return self.value
'''))
front.append(dict(
    old='''        self.ready = False
        self.pending = None
''',
    new='''        self.ready = False
        self.motion = False
        self.pending = None
'''))
front.append(dict(
    old='''        (occlusion, coverage, confidence, active, note), obstacles, wiper_ms, detect_ms, segmented = payload
        observation = self._observation(occlusion if occlusion is not None else self._empty_mask,
                                        coverage, confidence, active, note)
        return (observation, occlusion, obstacles, wiper_ms, detect_ms), segmented

''',
    new='''        (occlusion, coverage, confidence, active, note), obstacles, wiper_ms, detect_ms, segmented, measured = payload
        observation = self._observation(occlusion if occlusion is not None else self._empty_mask,
                                        coverage, confidence, active, note)
        return (observation, occlusion, obstacles, wiper_ms, detect_ms), segmented, measured

    def _send(self, message):
        try:
            self.conn.send(message)
        except (OSError, ValueError) as exc:
            raise FrontEndError(f"前端进程连接中断：{exc}") from exc

    def start_motion(self, cfg, camera):
        """Measure visual motion in this process as well, with a copy of the parent's camera.

        Call before the first frame. From then on each frame needs its camera
        pitch before its result can be read: see _Job.provide.
        """
        self.wait_ready()
        if self.pending is not None and not self.pending.done:
            raise FrontEndError("上一帧尚未取回")
        self._send(("motion", cfg, camera))
        self._receive("motion")
        self.motion = True

'''))

pipe = []
pipe.append(dict(
    old='''from .frontend_process import FrontEndError, FrontEndProcess, front_detect, front_segment
''',
    new='''from .frontend_process import FrontEndError, FrontEndProcess, front_detect, front_motion, front_segment
'''))
pipe.append(dict(
    old='''def _timed_motion(tracker, image, timestamp, obstacles, occlusion_mask=None):
    started = time.perf_counter()
    result = (tracker.update(image, timestamp, obstacles, occlusion_mask=occlusion_mask)
              if occlusion_mask is not None else tracker.update(image, timestamp, obstacles))
    return result, (time.perf_counter() - started) * 1e3
''',
    new='''# One function, whether the measurement runs on this process's motion thread or in the front-end process.
_timed_motion = front_motion
'''))
pipe.append(dict(
    old='''                 np.degrees(self.cam.pitch), np.degrees(self.cam.yaw))
''',
    new='''                 np.degrees(self.cam.pitch), np.degrees(self.cam.yaw))
        if self._remote is not None and self.motion_tracker and self.cfg.get("frontend_motion", True):
            # Optical flow joins the image-only work the front-end process does ahead: see _provide_pitch.
            try:
                self._remote.start_motion(self.cfg, self.cam)
            except FrontEndError as exc:
                self._remote_failed(exc)
'''))
pipe.append(dict(
    old='''"parallel_current_frame_motion": self.cfg.get("parallel_motion", True),
''',
    new='''"parallel_current_frame_motion": self.cfg.get("parallel_motion", True),
            "motion_measured_ahead_in_front_process": bool(getattr(getattr(self, "_remote", None), "motion", False)),
'''))
pipe.append(dict(
    old='''        remote, self._remote = self._remote, None
        self._front_jobs = {}
        if remote is not None:
            remote.close()
        self.wiper.reset()
''',
    new='''        remote, self._remote = self._remote, None
        self._front_jobs = {}
        if remote is not None:
            remote.close()
            if getattr(remote, "motion", False) and getattr(self, "motion_tracker", None):
                self.motion_tracker.reset()      # the motion history was kept by the front-end process
        self.wiper.reset()
'''))
pipe.append(dict(
    old='''                self._remote_failed(exc)
        self._front_next = None

''',
    new='''                self._remote_failed(exc)
        self._front_next = None

    def _provide_pitch(self) -> None:
        """Give the front-end process the camera pitch for the frame it is working on ahead.

        A motion measurement made in this process reads the pitch at the start
        of its frame, which is the pitch left by the previous frame's horizon
        update. That update has just run and nothing else changes the pitch
        before the next frame, except a reset, which discards the work started
        ahead. So the value is final here, and the front-end process can measure
        the next frame's motion while this frame is still being finished.
        """
        for job in list(self._front_jobs.values()):
            try:
                job.provide(self.cam.pitch)
            except FrontEndError as exc:
                self._remote_failed(exc)
                break

'''))
pipe.append(dict(
    old='''        if getattr(self, "_remote", None) is not None:
            try:
                front = (job if job is not None else self._remote.submit(img, t)).result()
            except FrontEndError as exc:
                self._remote_failed(exc)
        if front is None:
            wiper, occlusion, obstacles, wiper_ms, detect_ms = self._front_detect(img, t)
        else:
            (wiper, occlusion, obstacles, wiper_ms, detect_ms), segmented = front
''',
    new='''        motion_ahead = None
        if getattr(self, "_remote", None) is not None:
            try:
                if job is None:
                    job = self._remote.submit(img, t)
                # A frame started ahead already has its pitch: see _provide_pitch.
                job.provide(self.cam.pitch)
                if job.pitch is not None and job.pitch != self.cam.pitch:
                    log.error("前端进程测量运动时使用的俯仰角与当前值不一致：%r / %r", job.pitch, self.cam.pitch)
                front = job.result()
            except FrontEndError as exc:
                self._remote_failed(exc)
        if front is None:
            wiper, occlusion, obstacles, wiper_ms, detect_ms = self._front_detect(img, t)
        else:
            (wiper, occlusion, obstacles, wiper_ms, detect_ms), segmented, motion_ahead = front
'''))
pipe.append(dict(
    old='''                         if motion_tracker and self.cfg.get("parallel_motion", True) else None)
''',
    new='''                         if motion_tracker and motion_ahead is None and self.cfg.get("parallel_motion", True)
                         else None)
'''))
pipe.append(dict(
    old='''        motion_start = time.perf_counter()
        if motion_future is not None:
            motion, motion_ms = motion_future.result()
''',
    new='''        motion_start = time.perf_counter()
        tm["motion_ahead"] = int(motion_ahead is not None)
        if motion_ahead is not None:
            motion, motion_ms = motion_ahead
        elif motion_future is not None:
            motion, motion_ms = motion_future.result()
'''))
pipe.append(dict(
    old='''        if not wiper.active:
            self._adapt_horizon(scan, t)
        self.last_t = t
''',
    new='''        if not wiper.active:
            self._adapt_horizon(scan, t)
        self._provide_pitch()
        self.last_t = t
'''))

config_py = [dict(
    old='''        raise ConfigError("parallel_motion 必须为布尔值")
''',
    new='''        raise ConfigError("parallel_motion 必须为布尔值")
    if not isinstance(cfg.get("frontend_motion", True), bool):
        raise ConfigError("frontend_motion 必须为布尔值")
''')]

yaml = [dict(
    old='''；逐帧结果与单进程相同，false = 单进程
''',
    new='''；逐帧结果与单进程相同，false = 单进程
frontend_motion: true     # 独立前端进程同时提前测量下一帧的光流（所用俯仰角由主进程逐帧给出，结果与主进程内测量相同）；false = 光流在主进程内测量（原行为）
''')]

spec = [dict(file="ruralav/frontend_process.py", edits=front), dict(file="ruralav/pipeline.py", edits=pipe),
        dict(file="ruralav/config.py", edits=config_py), dict(file="configs/default.yaml", edits=yaml)]
target = Path(__file__).with_name("09_frontend_motion.json")
target.write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(target.name, sum(len(job["edits"]) for job in spec), "edits")
