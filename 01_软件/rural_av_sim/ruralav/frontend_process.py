"""Image-only front end (wiper mask, obstacle detection/tracking, road segmentation) in its own process.

Everything after segmentation is Python/NumPy code that holds the interpreter
lock, so a second thread in the same process gains little. A separate process
runs the next frame's detector and segmentation truly in parallel with the
current frame's geometry and planning. The computation is the same code on the
same pixels in the same frame order, so results are identical to running it in
the main process; only where it runs changes.

The parent writes each frame into shared memory and receives, per frame:
wiper observation, tracked obstacles, road probability and the two semantic
context maps read from the same forward pass.

Visual motion (optical flow) can be measured here as well. It reads the image,
the detector's boxes, the wiper mask and its own history, plus one value the
rest of the pipeline changes: the camera pitch. The parent supplies the pitch
for each frame as soon as it is final, so the measurement is the one the parent
would make itself, made while the parent finishes the previous frame.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory

import numpy as np

from .perception.person_review import human_candidate

log = logging.getLogger(__name__)
_DETECTION_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-tracking")


def _observe_wiper(wiper, img, t):
    started = time.perf_counter()
    observation = wiper.update(img, t)
    return observation, (time.perf_counter()-started)*1e3


def _warmed_detector(detector):
    return getattr(getattr(detector, "inference", None), "graph", None) is not None


def _overlap_rows(detector, img, cpu_work, *args):
    """Keep CUDA and NMS on their owning thread. Join CPU state updates even on failure."""
    pending = _DETECTION_POOL.submit(cpu_work, *args)
    try:
        rows = detector.infer_rows(img)
    finally:
        completed = pending.result()
    return rows, completed


def front_detect(wiper, detector, img, t, hazards=None):
    """Only independent work within one camera exposure may overlap."""
    started = time.perf_counter()
    hazard_rows = None
    if _warmed_detector(detector):
        rows, (observation, wiper_ms) = _overlap_rows(detector, img, _observe_wiper, wiper, img, t)
        occlusion = observation.mask if observation.active else None
        if _warmed_detector(hazards):
            hazard_rows, obstacles = _overlap_rows(hazards, img, detector.track_rows, img, t, rows, occlusion)
        else:
            obstacles = detector.track_rows(img, t, rows, occlusion)
    else:
        observation, wiper_ms = _observe_wiper(wiper, img, t)
        occlusion = observation.mask if observation.active else None
        obstacles = (detector.detect(img, t, occlusion_mask=occlusion) if occlusion is not None
                     else detector.detect(img, t)) if detector else []
    if hazards is not None:       # fallen rocks / large debris: a second model the general detector cannot replace
        extras = (hazards.detect(img, t, obstacles, occlusion) if hazard_rows is None else
                  hazards.track_rows(img, t, hazard_rows, obstacles, occlusion))
        obstacles = obstacles + extras
    preview = getattr(hazards, 'approaching_candidates', None)
    candidates = preview(t) if preview is not None and occlusion is None else ()
    return observation, occlusion, obstacles, wiper_ms, (time.perf_counter()-started)*1e3, candidates


def front_segment(segmenter, img, obstacles, person_enabled, surface_enabled):
    """Road probability and the semantic channels later stages read from the same forward pass."""
    started = time.perf_counter()
    if hasattr(segmenter, "predict_contexts"):
        prob, person, surface = segmenter.predict_contexts(
            img, person=person_enabled and any(map(human_candidate, obstacles)), surface=surface_enabled)
        return prob, person, surface, (time.perf_counter()-started)*1e3
    prob = segmenter.predict(img)
    person = surface = None
    if person_enabled and hasattr(segmenter, "person_context") and any(map(human_candidate, obstacles)):
        person = segmenter.person_context()
    if surface_enabled and hasattr(segmenter, "surface_context"):
        surface = segmenter.surface_context()
    return prob, person, surface, (time.perf_counter()-started)*1e3


def front_motion(tracker, img, t, obstacles, occlusion_mask=None, prepared=None):
    """Visual motion from the previous frame to this one, and the time the measurement took (ms)."""
    started = time.perf_counter()
    options = {}
    if occlusion_mask is not None:
        options["occlusion_mask"] = occlusion_mask
    if prepared is not None:
        options["prepared"] = prepared
    result = tracker.update(img, t, obstacles, **options)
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


def _serve(conn, cfg, device, width, height, shm_name, resource_dir, person_enabled, surface_enabled):
    """Child process main loop."""
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    if resource_dir:
        os.environ["RURALAV_RESOURCE_DIR"] = resource_dir
    shm = None
    try:
        import sys
        for name in ("stdout", "stderr"):       # windowless parent (pythonw): give libraries a stream
            if getattr(sys, name) is None:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
        import torch

        from .config import configure_opencv
        from .perception.obstacles import ObstacleDetector
        from .perception.segmentation import build_segmenter
        from .perception.wiper import WiperOcclusion

        threads = int(cfg.get("torch_threads", 0) or 0)
        if threads > 0:
            torch.set_num_threads(threads)
        wiper = WiperOcclusion(cfg, width, height)
        segmenter = build_segmenter(cfg, device, width, height)
        detector = ObstacleDetector(cfg, device) if cfg["obstacles"]["enabled"] else None
        from .perception.hazards import build_hazard_detector
        hazards = build_hazard_detector(cfg, device)
        configure_opencv(cfg)
        shm = shared_memory.SharedMemory(name=shm_name)
        frame = np.ndarray((height, width, 3), np.uint8, buffer=shm.buf)
        motion = None               # built when the parent sends its camera: FrontEndProcess.start_motion
        conn.send(("ready", None))
        while True:
            message = conn.recv()
            kind = message[0]
            if kind == "stop":
                break
            if kind == "reset":
                wiper.reset()
                if detector:
                    detector.reset()
                if hazards:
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
            _, t = message
            img = frame.copy()          # the parent may overwrite the buffer for the next frame
            observation, occlusion, obstacles, wiper_ms, detect_ms, candidates = front_detect(
                wiper, detector, img, t, hazards)
            segmented = front_segment(segmenter, img, obstacles, person_enabled, surface_enabled)
            measured = measure_ahead(conn, motion, img, t, obstacles, occlusion) if motion is not None else None
            conn.send(("frame", ((occlusion, observation.coverage, observation.confidence, observation.active,
                                  observation.note), obstacles, wiper_ms, detect_ms, segmented, measured, candidates)))
    except (EOFError, KeyboardInterrupt):
        pass
    except BaseException as exc:      # report, then let the parent fall back
        try:
            import traceback
            conn.send(("error", f"{exc!r}\n{traceback.format_exc()}"))
        except Exception:
            pass
    finally:
        if shm is not None:
            shm.close()
        conn.close()


class FrontEndError(RuntimeError):
    pass


class _Job:
    def __init__(self, owner):
        self.owner, self.value, self.done = owner, None, False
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


class FrontEndProcess:
    """Parent-side handle. One frame may be outstanding at a time; frames are answered in order."""

    def __init__(self, cfg, device, width, height, person_enabled, surface_enabled, start_timeout_s=180.):
        from .perception.wiper import WiperObservation

        self._observation = WiperObservation
        self.width, self.height = int(width), int(height)
        self._empty_mask = np.zeros((self.height, self.width), np.uint8)
        self.shm = shared_memory.SharedMemory(create=True, size=self.width*self.height*3)
        self.frame = np.ndarray((self.height, self.width, 3), np.uint8, buffer=self.shm.buf)
        context = mp.get_context("spawn")
        self.conn, child = context.Pipe()
        self.process = context.Process(
            target=_serve, name="ruralav-front-end", daemon=True,
            args=(child, cfg, device, self.width, self.height, self.shm.name,
                  os.environ.get("RURALAV_RESOURCE_DIR", ""), bool(person_enabled), bool(surface_enabled)))
        self.process.start()
        child.close()
        self.start_timeout = float(start_timeout_s)
        self.ready = False
        self.motion = False
        self.pending = None

    def wait_ready(self):
        if not self.ready:
            self._receive("ready", self.start_timeout)
            self.ready = True

    def _receive(self, expected, timeout=60.):
        deadline = time.monotonic()+timeout
        try:
            # On Windows poll() itself raises BrokenPipeError once the process is gone.
            while not self.conn.poll(.2):
                if not self.process.is_alive():
                    raise FrontEndError("前端进程已退出")
                if time.monotonic() > deadline:
                    raise FrontEndError("前端进程无响应")
            kind, payload = self.conn.recv()
        except (EOFError, OSError) as exc:
            raise FrontEndError(f"前端进程连接中断：{exc}") from exc
        if kind == "error":
            raise FrontEndError(payload)
        if kind != expected:
            raise FrontEndError(f"前端进程应答顺序异常：{kind}")
        if kind != "frame":
            return payload
        wiper, obstacles, wiper_ms, detect_ms, segmented, measured, candidates = payload
        occlusion, coverage, confidence, active, note = wiper
        observation = self._observation(occlusion if occlusion is not None else self._empty_mask,
                                        coverage, confidence, active, note)
        return (observation, occlusion, obstacles, wiper_ms, detect_ms, candidates), segmented, measured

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

    def submit(self, img, t):
        """Start a frame; call result() on the returned job before submitting the next."""
        self.wait_ready()
        if self.pending is not None and not self.pending.done:
            raise FrontEndError("上一帧尚未取回")
        np.copyto(self.frame, img)
        self._send(("frame", float(t)))
        self.pending = _Job(self)
        return self.pending

    def reset(self):
        self.wait_ready()
        if self.pending is not None and not self.pending.done:
            self.pending.result()
        self.pending = None
        self._send(("reset",))
        self._receive("reset")

    def close(self):
        try:
            if self.process.is_alive():
                try:
                    self.conn.send(("stop",))
                except (OSError, ValueError):
                    pass
                self.process.join(2.)
                if self.process.is_alive():
                    self.process.terminate()
        finally:
            for action in (self.conn.close, self.shm.close, self.shm.unlink):
                try:
                    action()
                except Exception:
                    pass
