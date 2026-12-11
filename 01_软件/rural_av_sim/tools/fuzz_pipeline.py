"""Robustness check of everything behind the neural networks: geometry, tracking, planning, advice, vehicle
target, export rows and drawing, on synthetic scenes the recordings do not contain.

  python tools/fuzz_pipeline.py [--seeds 200] [--first 0] [--frames 48] [--keep-going]

The networks are replaced by stand-ins that return what a scene prescribes: a road probability map (straight,
bent, drifting, one verge out of view, narrow, empty, full, noise, flickering, fragments, a fork), obstacle
boxes (none, ahead and growing, cut by the image edge, many, tiny, huge, partly outside, degenerate, rocks,
people, traffic lights), a depth map with holes, sidewalk and person channels, and images that move so that
optical flow has something to measure. Frame numbers jump now and then, as after a seek. Everything else is the
real code, called through Pipeline.process() exactly as playback and export call it.

A failure is an exception, or a result that breaks one of the invariants checked in `check()`. Each scene is
fully determined by its seed: `--first N --seeds 1` repeats it.
"""
from __future__ import annotations

import argparse
import contextlib
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ruralav import pipeline as pipeline_module  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.perception import hazards as hazards_module  # noqa: E402
from ruralav.planning.advisory import SEVERITY  # noqa: E402
from ruralav.types import Obstacle  # noqa: E402

W, H = 1280, 720
VIDEOS = ("云E29415_1.mp4", "云E29729_2.mp4", "云E29729_1.mp4")
ROADS = ("straight", "bend_left", "bend_right", "drifting", "left_verge_out", "right_verge_out", "narrow", "empty",
         "full", "noise", "flicker", "top_only", "bottom_only", "fork", "speckle", "wide")
OBJECTS = ("none", "ahead", "cut_by_edge", "many", "tiny", "huge", "outside", "degenerate", "rocks", "people",
           "lights", "mixed", "untracked")
# With --extreme: boxes no detector should return, but a tracker's filter can (a not-a-number or infinite corner).
EXTREME_OBJECTS = ("nonfinite", "nonfinite_rocks", "nonfinite_lights")


class Scene:
    """What the stand-in networks return for the frame being processed."""

    def __init__(self):
        self.prob = self.refined = self.special = self.surface = self.person = self.depth = None
        self.obstacles, self.hazards = [], []


class Segmenter:
    def __init__(self, scene, work_size, name, source):
        self.scene, self.work_size, self.label, self.source = scene, work_size, f"stand-in {name}", source

    def predict(self, img):
        return getattr(self.scene, self.source).copy()

    def submit(self, img):
        return getattr(self.scene, self.source).copy(), None if self.scene.surface is None else self.scene.surface.copy()

    @staticmethod
    def collect(handle):
        return handle

    def person_context(self):
        return None if self.scene.person is None else self.scene.person.copy()

    def surface_context(self):
        return None if self.scene.surface is None else self.scene.surface.copy()


class Detector:
    def __init__(self, scene):
        self.scene = scene

    def detect(self, img, t, occlusion_mask=None):
        return [Obstacle(o.track_id, o.cls, o.score, o.box, ttc_s=o.ttc_s) for o in self.scene.obstacles]

    def reset(self):
        pass

    def describe(self):
        return {"stand-in": True}


class Hazards(Detector):
    def detect(self, img, t, others=(), occlusion_mask=None):
        return [Obstacle(o.track_id, o.cls, o.score, o.box) for o in self.scene.hazards]


class Depth:
    last_error = ""

    def __init__(self, scene):
        self.scene = scene

    def submit(self, img, fx):
        if self.scene.depth is None:
            raise RuntimeError("stand-in: no depth for this frame")
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.scene.depth.copy()

    def predict(self, img, fx):
        return self.submit(img, fx).numpy()

    def describe(self):
        return {"available": True, "stand-in": True}


@contextlib.contextmanager
def stand_ins(scene, refiner: bool, specialist: bool, depth: bool, hazards: bool, vanishing_point):
    from ruralav.perception.segmentation import work_size_for

    with contextlib.ExitStack() as stack:
        patch = lambda target, name, value: stack.enter_context(mock.patch.object(target, name, value))  # noqa: E731
        patch(pipeline_module, "resolve_device", lambda cfg: "cpu")
        patch(pipeline_module, "build_segmenter", lambda cfg, device, w, h: (
            Segmenter(scene, work_size_for(cfg, w, h), "segmenter", "prob")))
        patch(pipeline_module, "build_refiner", lambda cfg, device, w, h: (
            Segmenter(scene, work_size_for(cfg, w, h), "refiner", "refined") if refiner else None))
        patch(pipeline_module, "build_turn_specialist", lambda cfg, device, w, h: (
            Segmenter(scene, work_size_for(cfg, w, h), "turn specialist", "special") if specialist else None))
        patch(pipeline_module, "ObstacleDetector", lambda cfg, device: Detector(scene))
        patch(pipeline_module, "build_metric_depth", lambda cfg, device: Depth(scene) if depth else None)
        patch(pipeline_module, "load_or_estimate", lambda *args, **kwargs: vanishing_point)
        patch(hazards_module, "build_hazard_detector", lambda cfg, device: Hazards(scene) if hazards else None)
        yield


def road_map(kind: str, rng, k: int, n: int, size, horizon: float, state: dict) -> np.ndarray:
    """Road probability at the working resolution. `horizon` is the row of the horizon as a share of the height."""
    w, h = size
    prob = np.zeros((h, w), np.float32)
    rows = np.arange(h, dtype=np.float32)
    depth = np.clip((rows-horizon*h)/max(h-horizon*h, 1.), 0., 1.)           # 0 at the horizon, 1 at the bottom
    centre0, half0 = state.setdefault("centre", rng.uniform(.4, .6)), state.setdefault("half", rng.uniform(.25, .45))
    bend = {"bend_left": -1., "bend_right": 1.}.get(kind, 0.)*state.setdefault("bend", rng.uniform(.15, .6))
    shift = .25*math.sin(2*math.pi*k/max(n, 1)) if kind == "drifting" else 0.
    centre = (centre0+shift+bend*(1-depth)**2)*w
    half = half0*w*(.04+.96*depth)
    if kind in ("left_verge_out", "right_verge_out"):
        centre += (-1 if kind == "left_verge_out" else 1)*.35*w*depth
    if kind == "narrow":
        half *= .12
    if kind == "wide":
        half *= 3.
    cols = np.arange(w, dtype=np.float32)[None, :]
    inside = (np.abs(cols-centre[:, None]) <= half[:, None]) & (depth[:, None] > 0)
    if kind == "fork":
        other = centre+(.9*half0*w)*(1-depth)*2
        inside |= (np.abs(cols-other[:, None]) <= .5*half[:, None]) & (depth[:, None] > 0)
    if kind == "empty" or (kind == "flicker" and k % 3 == 0):
        inside[:] = False
    elif kind == "full":
        inside[:] = True
    elif kind == "noise":
        return rng.random((h, w), dtype=np.float32)
    elif kind == "top_only":
        inside[int((horizon+.25*(1-horizon))*h):] = False
    elif kind == "bottom_only":
        inside[:int((horizon+.8*(1-horizon))*h)] = False
    prob[inside] = 1.
    if kind == "speckle":
        flip = rng.random((h, w)) < .08
        prob[flip] = 1-prob[flip]
    soft = cv2.GaussianBlur(prob, (0, 0), state.setdefault("blur", rng.uniform(.6, 3.)))
    return np.clip(soft+rng.normal(0., state.setdefault("grain", rng.choice([0., .03, .12])), (h, w)).astype(np.float32), 0., 1.)


def objects(kind: str, rng, k: int, n: int, state: dict):
    """(obstacles of the general detector, hazards of the second detector) for frame k."""
    grow = 1.+2.5*k/max(n, 1)
    box = lambda cx, by, bw, bh: (cx-bw/2, by-bh, cx+bw/2, by)                               # noqa: E731
    car = lambda i, cx, by, bw, bh, cls="car", ttc=math.inf: Obstacle(i, cls, .8, box(cx, by, bw, bh), ttc_s=ttc)  # noqa: E731
    out, rocks = [], []
    if kind in ("ahead", "mixed"):
        out.append(car(1, .5*W, min(.55*H+.12*H*grow, H-4), 90*grow, 70*grow,
                       ttc=float(rng.choice([math.inf, 3., .8]))))
    if kind in ("cut_by_edge", "mixed"):
        out.append(car(2, .5*W+state.setdefault("side", rng.uniform(-300, 300)), H-1, 420, 330, cls="truck"))
        out.append(car(3, 40, .8*H, 200, 160))
    if kind == "many":
        for i in range(30):
            out.append(car(10+i, 40+i*41, .5*H+7*(i % 9), 36+i % 7, 30+i % 5, cls=("car", "bus", "motorcycle")[i % 3]))
    if kind == "tiny":
        out += [car(40, .5*W, .5*H, 1.5, 1.), car(41, .52*W, .51*H, 3., 9.), car(42, .3*W, .6*H, 9., 2.)]
    if kind == "huge":
        out.append(Obstacle(50, "bus", .9, (0., 0., W-1., H-1.)))
    if kind == "outside":
        out += [Obstacle(60, "car", .7, (-80., 300., 60., 420.)), Obstacle(61, "car", .7, (W-40., 350., W+90., 500.)),
                Obstacle(62, "truck", .7, (300., H-60., 700., H+80.)), Obstacle(63, "car", .7, (500., -50., 640., 30.))]
    if kind == "degenerate":
        out += [Obstacle(70, "car", .7, (600., 400., 600., 400.)), Obstacle(71, "car", .7, (700., 450., 650., 420.)),
                Obstacle(72, "person", .6, (640., 300., 640., 500.)), Obstacle(73, "car", .7, (100., 500., 400., 500.))]
    if kind in ("rocks", "mixed"):
        rocks += [Obstacle(900001, "rock", .7, box(.5*W+30, .62*H+60*k/max(n, 1), 60+k, 40+k/2)),
                  Obstacle(900002, "debris", .6, box(.42*W, .9*H, 400, 120)),
                  Obstacle(900003, "object", .5, box(.7*W, .58*H, 14, 10))]
    if kind in ("people", "mixed"):
        out += [car(80, .45*W, .7*H, 40, 110, cls="person"), car(81, .56*W, .66*H, 60, 80, cls="motorcycle"),
                car(82, .56*W, .64*H, 34, 90, cls="person"), car(83, .2*W, .75*H, 80, 60, cls="dog")]
    if kind in ("lights", "mixed"):
        out += [Obstacle(None, "traffic light", .7, (600.+4*k, 60., 630.+4*k, 130.)),
                Obstacle(None, "traffic light", .5, (900., 90., 912., 118.))]
        out.append(car(90, .5*W, .6*H, 160, 120))
    if kind == "untracked":
        out += [Obstacle(None, "car", .9, box(.5*W, .8*H, 300, 220)), Obstacle(None, "person", .7, box(.3*W, .7*H, 30, 90))]
    if kind == "nonfinite":
        out += [Obstacle(95, "car", .7, (math.nan, 300., 500., 420.)), Obstacle(96, "truck", .7, (300., 350., math.inf, 500.)),
                Obstacle(97, "person", .6, (math.nan,)*4), car(98, .5*W, .7*H, 200, 150)]
    if kind == "nonfinite_rocks":
        rocks += [Obstacle(900004, "rock", .7, (500., math.nan, 620., 480.)), Obstacle(900005, "debris", .6, box(.5*W, .8*H, 200, 90))]
    if kind == "nonfinite_lights":
        out += [Obstacle(None, "traffic light", .7, (600., 60., math.nan, 130.)), car(99, .5*W, .6*H, 160, 120)]
    return out, rocks


def picture(base, rng, k: int, yaw_px: float, lights) -> np.ndarray:
    """A textured frame that moves between frames; lamp boxes get a coloured disc."""
    shift = np.float32([[1, 0, -200-yaw_px*k], [0, 1, -90-.6*k]])
    img = cv2.warpAffine(base, shift, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    for i, ob in enumerate(lights):
        if not all(math.isfinite(v) for v in ob.box):
            continue
        x1, y1, x2, y2 = (int(v) for v in ob.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (25, 25, 25), -1)
        colour = ((40, 40, 255), (40, 220, 255), (60, 255, 60))[(k//12+i) % 3]
        cv2.circle(img, ((x1+x2)//2, y1+(y2-y1)//6+((k//12+i) % 3)*(y2-y1)//3), max(2, (x2-x1)//3), colour, -1)
    return img


def check(result, pipe, vehicle_options, ratio: float) -> list[str]:
    """Invariants of one frame's result, beyond 'no exception'."""
    from ruralav.vehicle.mapping import target_from_result
    problems = []
    if result.advisory.state not in SEVERITY:
        problems.append(f"advisory state {result.advisory.state!r}")
    turn = result.vehicle_turn
    if turn.valid and not math.isfinite(turn.angle_deg):
        problems.append("a valid turn with a non-finite angle")
    if turn.valid and abs(turn.angle_deg) > 2160.:
        problems.append(f"turn angle {turn.angle_deg}")
    if not 0. <= turn.confidence <= 1.:
        problems.append(f"turn confidence {turn.confidence}")
    guidance = result.road_guidance
    if guidance is not None and guidance.valid:
        for name in ("polygon_px", "polygon_ground", "center_ground"):
            points = getattr(guidance, name)
            if points is None or not np.isfinite(np.asarray(points, float)).all():
                problems.append(f"valid guidance with missing or non-finite {name}")
    if result.corridor_px is not None and not np.isfinite(result.corridor_px).all():
        problems.append("non-finite corridor polygon")
    for ob in result.obstacles:
        if ob.zone not in ("far", "mid", "near", "truncated"):
            problems.append(f"obstacle zone {ob.zone!r}")
        if ob.distance_valid and ob.distance_m > 1e4:
            problems.append(f"obstacle distance {ob.distance_m}")
    target = target_from_result(result, vehicle_options, ratio)
    if target.mode not in ("cruise", "slow", "coast", "hold", "estop"):
        problems.append(f"vehicle mode {target.mode!r}")
    if target.steer_units is not None and not math.isfinite(target.steer_units):
        problems.append(f"vehicle steering units {target.steer_units}")
    return problems


def run_scene(seed: int, frames: int, sink, extreme: bool = False) -> list[str]:
    """Process one synthetic scene; returns its failures (empty when it is clean)."""
    rng = np.random.default_rng(seed)
    # A recording that is present brings its camera profile, speed readout and road-width history; without
    # the recordings only the default profile is exercised.
    recordings = [path for path in (ROOT.parents[1] / "02_原始数据" / "行车录像" / name for name in VIDEOS) if path.is_file()]
    video = [*recordings, "another_camera.mp4"][seed % (len(recordings)+1)]
    cfg = load_config()
    cfg["device"] = "cpu"
    cfg["obstacles"]["hazards"] = {**(cfg["obstacles"].get("hazards") or {}), "enabled": True, "cuda_only": False}
    scene = Scene()
    vanishing = [None, {"vp_u": W/2+rng.uniform(-60, 60), "vp_v": H*rng.uniform(.25, .5), "vp_u_ratio": .5,
                        "horizon_ratio": .4, "mad_u_px": 3., "mad_v_px": 2.}][int(rng.integers(2))]
    road_kinds = [ROADS[int(rng.integers(len(ROADS)))] for _ in range(1+int(rng.integers(3)))]
    object_kinds = [OBJECTS[int(rng.integers(len(OBJECTS)))] for _ in range(1+int(rng.integers(3)))]
    if extreme:
        object_kinds[int(rng.integers(len(object_kinds)))] = EXTREME_OBJECTS[seed % len(EXTREME_OBJECTS)]
    label = f"seed {seed}: {Path(video).name}; road {'→'.join(road_kinds)}; objects {'→'.join(object_kinds)}"
    failures = []
    with stand_ins(scene, refiner=bool(rng.integers(2)), specialist=bool(rng.integers(2)), depth=bool(rng.integers(2)),
                   hazards=True, vanishing_point=vanishing):
        from ruralav.export import FrameCSV, ObstacleCSV, PredictionCSV, ReferenceCSV, SteeringCSV
        from ruralav.viz.render import Renderer

        try:
            pipe = pipeline_module.Pipeline(cfg, video, W, H)
        except Exception:
            return [f"{label}\n  building the pipeline:\n{traceback.format_exc()}"]
        renderer = Renderer(pipe.cfg, pipe.cam)
        writers = [FrameCSV(sink / "frames.csv", int(pipe.cfg["export"]["centerline_points"])),
                   ObstacleCSV(sink / "obstacles.csv"), SteeringCSV(sink / "steering.csv"),
                   ReferenceCSV(sink / "reference.csv"), PredictionCSV(sink / "prediction.csv")]
        base = cv2.GaussianBlur(rng.integers(0, 255, (H+400, W+2200, 3), dtype=np.uint8), (0, 0), 2.)
        size = pipe.segmenter.work_size
        horizon = pipe.horizon_v/H
        yaw_px = float(rng.choice([0., 1.5, -2.5, 6.]))
        idx, fps, state = int(rng.integers(0, 5000)), 16., {}
        try:
            for k in range(frames):
                part = k*len(road_kinds)//frames
                road_kind = road_kinds[part]
                object_kind = object_kinds[k*len(object_kinds)//frames]
                scene.prob = road_map(road_kind, rng, k, frames, size, horizon, state)
                scene.refined = road_map(road_kind if rng.random() < .8 else "straight", rng, k, frames, size, horizon, state)
                scene.special = road_map(road_kind if rng.random() < .8 else "bend_left", rng, k, frames, size, horizon, state)
                scene.surface = (None if rng.random() < .3 else
                                 np.clip(rng.normal(.1, .2, (size[1], size[0])), 0., 1.).astype(np.float32))
                scene.person = None if rng.random() < .5 else rng.random((2, 180, 320), dtype=np.float32)
                scene.depth = None
                if rng.random() < .8:
                    scene.depth = np.full((H, W), rng.uniform(2., 60.), np.float32)
                    scene.depth[rng.random((H, W)) < .2] = np.nan
                scene.obstacles, scene.hazards = objects(object_kind, rng, k, frames, state)
                lamps = [ob for ob in scene.obstacles if ob.cls == "traffic light"]
                image = picture(base, rng, k, yaw_px, lamps)
                if rng.random() < .04:
                    idx += int(rng.choice([-40, 3, 200]))                 # a seek
                    idx = max(idx, 0)
                step = f"frame {k} (number {idx}, road {road_kind}, objects {object_kind})"
                try:
                    result = pipe.process(idx, idx/fps, image)
                except Exception:
                    failures.append(f"{label}\n  {step}: Pipeline.process\n{traceback.format_exc()}")
                    break
                for problem in check(result, pipe, cfg["vehicle"], float(cfg["steering_wheel"].get("steering_ratio") or 15.)):
                    failures.append(f"{label}\n  {step}: {problem}")
                try:
                    timing = {"decode": 1., **result.timing_ms}
                    writers[0].write(result, timing)
                    for writer in writers[1:]:
                        writer.write(result)
                    renderer.draw(image, result, None, 12.)
                    renderer.draw_bev(result, (300, 300))
                except Exception:
                    failures.append(f"{label}\n  {step}: export / drawing\n{traceback.format_exc()}")
                    break
                idx += 1
        finally:
            for writer in writers:
                writer.close()
            pipe.close()
    return failures


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--seeds", type=int, default=200)
    a.add_argument("--first", type=int, default=0)
    a.add_argument("--frames", type=int, default=48)
    a.add_argument("--keep-going", action="store_true", help="do not stop at the first failing scene")
    a.add_argument("--extreme", action="store_true", help="every scene also contains boxes with a not-a-number or infinite corner")
    args = a.parse_args()
    import logging
    logging.disable(logging.WARNING)
    started, failed, kinds = time.perf_counter(), 0, {}
    with tempfile.TemporaryDirectory() as folder:
        for seed in range(args.first, args.first+args.seeds):
            failures = run_scene(seed, args.frames, Path(folder), args.extreme)
            if failures:
                failed += 1
                last = [line for line in failures[0].splitlines() if line.strip()][-1]
                kinds[last] = kinds.get(last, 0)+1
                print(failures[0], flush=True)
                if not args.keep_going:
                    break
    print(f"{args.seeds} scenes from seed {args.first}, {args.frames} frames each: {failed} failed; "
          f"{time.perf_counter()-started:.0f} s")
    for text, count in sorted(kinds.items(), key=lambda item: -item[1]):
        print(f"  {count:4d} × {text}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
