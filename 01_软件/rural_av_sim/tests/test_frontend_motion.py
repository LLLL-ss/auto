"""Visual motion measured ahead in the front-end process is the measurement the pipeline would make itself."""
import dataclasses
import math
import pickle
import types

import numpy as np
import pytest

from ruralav import frontend_process
from ruralav.config import ConfigError, load_config, validate_motion
from ruralav.frontend_process import FrontEndError, FrontEndProcess, front_motion, measure_ahead
from ruralav.perception.motion import VisualMotionTracker
from ruralav.perception.traffic_light import LIGHT_CLASS
from ruralav.pipeline import Pipeline
from ruralav.types import Obstacle
from test_motion_occlusion_mask import scene


def through_the_pipe(value):
    return pickle.loads(pickle.dumps(value))


def same(a, b):
    for field in dataclasses.fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=field.name)
        elif isinstance(x, float) and math.isnan(x):
            assert isinstance(y, float) and math.isnan(y), field.name
        else:
            assert x == y, field.name


class Pipe:
    def __init__(self, replies=()):
        self.sent, self.replies = [], list(replies)

    def send(self, message):
        self.sent.append(message)

    def poll(self, timeout=0.):
        return bool(self.replies)

    def recv(self):
        return self.replies.pop(0)


def frame_reply(measured=None):
    return "frame", ((None, 0., 0., False, ""), [], 1., 2., ("road", None, None, 3.), measured, ((1, 2, 3, 4),))


def handle(replies=(), motion=True):
    from ruralav.perception.wiper import WiperObservation

    front = FrontEndProcess.__new__(FrontEndProcess)
    front.conn = Pipe(replies)
    front.process = types.SimpleNamespace(is_alive=lambda: True)
    front.ready, front.motion, front.pending = True, motion, None
    front.frame = np.zeros((2, 4, 3), np.uint8)
    front._empty_mask = np.zeros((2, 4), np.uint8)
    front._observation = WiperObservation
    return front


def test_a_tracker_on_a_copy_of_the_camera_given_each_frames_pitch_measures_the_same_motion():
    cam, render = scene()
    cfg = load_config()
    local = VisualMotionTracker(cfg, cam)
    remote = VisualMotionTracker(*through_the_pipe((cfg, cam)))
    stale = VisualMotionTracker(*through_the_pipe((cfg, cam)))
    assert remote.cam is not cam
    start = cam.pitch
    valid = differs = 0
    for k in range(12):
        img, mask = render(k, .004, blade=k % 4 == 3)
        occlusion = mask if k % 4 == 3 else None
        if k:
            cam.pitch = start+.04*math.sin(k)          # the pipeline's horizon update after the frame before
        expected, _ = front_motion(local, img, k/16., [], occlusion)
        conn = Pipe([through_the_pipe(("pitch", cam.pitch))])
        got, elapsed_ms = through_the_pipe(measure_ahead(conn, remote, img.copy(), k/16., [], occlusion))
        same(expected, got)
        assert elapsed_ms >= 0.
        valid += expected.valid
        old, _ = front_motion(stale, img, k/16., [], occlusion)
        differs += old.valid != expected.valid or (expected.valid and old.raw_yaw_rate_deg_s != expected.raw_yaw_rate_deg_s)
    assert valid >= 8
    # The pitch is part of the measurement: a copy that never receives it measures something else.
    assert differs >= 1


def test_light_housings_are_removed_before_measuring_as_in_the_pipeline():
    seen = []
    tracker = types.SimpleNamespace(cam=types.SimpleNamespace(pitch=0.),
                                    update=lambda img, t, obstacles, **kw: seen.append((obstacles, kw)) or "motion")
    car = Obstacle(track_id=1, cls="car", score=.9, box=(1., 2., 3., 4.))
    light = Obstacle(track_id=2, cls=LIGHT_CLASS, score=.9, box=(5., 6., 7., 8.))
    result, _ = measure_ahead(Pipe([("pitch", .25)]), tracker, None, 1., [car, light], None)
    assert result == "motion" and tracker.cam.pitch == .25
    assert seen == [([car], {})]
    mask = np.ones((2, 2), np.uint8)
    measure_ahead(Pipe([("pitch", .5)]), tracker, None, 2., [light], mask)
    assert seen[1][0] == [] and seen[1][1]["occlusion_mask"] is mask


def test_a_discarded_frame_is_not_measured_and_a_stop_ends_the_wait():
    def fail(*args, **kw):
        raise AssertionError("measured")

    tracker = types.SimpleNamespace(cam=types.SimpleNamespace(pitch=.1), update=fail)
    assert measure_ahead(Pipe([("pitch", None)]), tracker, None, 1., [], None) is None
    assert tracker.cam.pitch == .1
    with pytest.raises(EOFError):
        measure_ahead(Pipe([("stop",)]), tracker, None, 1., [], None)
    with pytest.raises(RuntimeError):
        measure_ahead(Pipe([("frame", 2.)]), tracker, None, 1., [], None)


def test_each_frame_is_given_its_pitch_exactly_once():
    measured = ("motion", 4.)
    front = handle([frame_reply(measured)])
    job = front.submit(np.ones((2, 4, 3), np.uint8), .5)
    job.provide(.125)
    job.provide(.75)                                  # the value is final when first supplied
    (observation, occlusion, obstacles, wiper_ms, detect_ms, candidates), segmented, got = job.result()
    assert candidates == ((1, 2, 3, 4),)
    assert front.conn.sent == [("frame", .5), ("pitch", .125)]
    assert job.pitch == .125 and got == measured and segmented[0] == "road"
    assert occlusion is None and not observation.active and (wiper_ms, detect_ms) == (1., 2.)
    assert job.result()[2] == measured and len(front.conn.sent) == 2


def test_a_frame_read_back_without_a_pitch_is_discarded_unmeasured():
    front = handle([frame_reply(None), ("reset", None)])
    front.submit(np.ones((2, 4, 3), np.uint8), .5)
    front.reset()                                     # a seek while a frame was started ahead
    assert front.conn.sent == [("frame", .5), ("pitch", None), ("reset",)]
    assert front.pending is None


def test_without_motion_in_the_front_end_no_pitch_is_exchanged():
    front = handle([frame_reply(None)], motion=False)
    job = front.submit(np.ones((2, 4, 3), np.uint8), .5)
    job.provide(.125)
    assert job.result()[2] is None
    assert front.conn.sent == [("frame", .5)] and job.pitch is None


def test_starting_motion_sends_the_configuration_and_the_camera():
    front = handle([("motion", None)], motion=False)
    front.start_motion({"motion_tracking": {}}, "camera")
    assert front.motion and front.conn.sent == [("motion", {"motion_tracking": {}}, "camera")]
    job = front.submit(np.ones((2, 4, 3), np.uint8), .5)
    assert not job.pitch_sent


def test_a_broken_connection_is_reported_as_a_front_end_error():
    front = handle()

    def broken(message):
        raise OSError("pipe closed")

    job = front.submit(np.ones((2, 4, 3), np.uint8), .5)
    front.conn.send = broken
    with pytest.raises(FrontEndError):
        job.provide(.1)


def test_a_front_end_that_is_gone_is_reported_wherever_the_parent_talks_to_it():
    """Observed on Windows once the process has exited: send() and poll() raise BrokenPipeError."""
    def gone(*_):
        raise BrokenPipeError(232, "The pipe is being closed")

    image = np.ones((2, 4, 3), np.uint8)
    front = handle()
    front.conn.send = gone
    with pytest.raises(FrontEndError):
        front.submit(image, .5)                       # died while idle, noticed with the next frame
    assert front.pending is None
    with pytest.raises(FrontEndError):
        front.reset()                                 # ... or with a seek
    front = handle()
    job = front.submit(image, .5)
    front.conn.poll = gone                            # died after the frame was handed over
    with pytest.raises(FrontEndError):
        job.result()


def test_the_pipeline_supplies_the_pitch_left_by_the_horizon_update():
    supplied = []
    pipe = Pipeline.__new__(Pipeline)
    pipe.cam = types.SimpleNamespace(pitch=.0625)
    pipe._front_jobs = {8: types.SimpleNamespace(provide=supplied.append)}
    pipe._provide_pitch()
    assert supplied == [.0625]
    pipe._front_jobs = {}
    pipe._provide_pitch()                             # nothing started ahead: nothing to do
    assert supplied == [.0625]


def test_a_front_end_failure_while_supplying_the_pitch_falls_back_to_one_process():
    def broken(pitch):
        raise FrontEndError("gone")

    closed, resets = [], []
    part = lambda name: types.SimpleNamespace(reset=lambda: resets.append(name))
    pipe = Pipeline.__new__(Pipeline)
    pipe.cam = types.SimpleNamespace(pitch=.0625)
    pipe._remote = types.SimpleNamespace(motion=True, close=lambda: closed.append(True))
    pipe._front_jobs = {8: types.SimpleNamespace(provide=broken)}
    pipe.wiper, pipe.detector, pipe.hazards, pipe.motion_tracker = part("wiper"), part("detector"), None, part("motion")
    pipe._provide_pitch()
    assert pipe._remote is None and pipe._front_jobs == {} and closed == [True]
    # The motion history lived in the front-end process: the local tracker starts again as after a seek.
    assert resets == ["motion", "wiper", "detector"]


def test_the_switch_must_be_a_boolean():
    cfg = load_config()
    assert cfg["frontend_motion"] is True
    validate_motion(cfg)
    cfg["frontend_motion"] = "yes"
    with pytest.raises(ConfigError):
        validate_motion(cfg)
