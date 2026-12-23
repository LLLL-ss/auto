"""Independent observers for the Qt camera-only driving scenarios."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
import time

from acceptance import BASE, gui_error, gui_summary
from traffic.scoring import current_blocker
from run_acceptance import API, HERE, check_power, finish, launch, new_records, require_running, safe_state, state


@dataclass(frozen=True)
class Case:
    spawn: int
    minimum_m: float
    turn_deg: float = 0.


CASES = {'straight': Case(152, 55.), 'left': Case(83, 125., -70.), 'right': Case(61, 105., 70.),
         'lead': Case(152, 30.), 'left_outer': Case(131, 135., -70.), 'right_outer': Case(60, 104., 70.)}
JUNCTION_REASONS = {'停止线前停车，等待人工选向', '人行横道前停车，等待人工选向', '前方疑似侧路，停车等待人工选向',
                    '疑似左侧路口，前方路线未确认，请人工接管', '疑似右侧路口，前方路线未确认，请人工接管'}


def read_log(path):
    rows, offset = new_records(path, 0)
    if not rows or offset != path.stat().st_size:
        raise ValueError(f'Missing or truncated records in {path}')
    return rows


def box_iou(first, second):
    for box in (first, second):
        if not box or len(box) != 4 or any(value is None or not math.isfinite(value) for value in box):
            return 0.
        if box[0] >= box[2] or box[1] >= box[3]:
            return 0.
    width = max(0., min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0., min(first[3], second[3]) - max(first[1], second[1]))
    area = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (first, second))
    return width * height / (area - width * height)


def lead_braking(frames, samples, telemetry, stopped):
    """Match the actual triggering detection, fixture projection and applied brake at stop onset."""
    brake_starts = [current for previous, current in zip(telemetry, telemetry[1:])
                    if float(previous.get('brake', -1.)) == 0. and float(current.get('brake', 0.)) > 0.
                    and 0. < float(current['wall_time']) - float(previous['wall_time']) <= .3]
    for row in frames:
        index = row.get('blocker_index')
        obstacles = row.get('obstacles', [])
        if type(index) is not int or not 0 <= index < len(obstacles):
            continue
        obstacle = obstacles[index]
        if (not row.get('engaged') or not row.get('playing') or row.get('source') != 'steering_wheel_corridor'
                or (row.get('state'), row.get('mode')) not in (('WAIT', 'hold'), ('STOP', 'estop'))
                or not current_blocker(row, obstacle, 'car') or obstacle.get('cls') != 'car'
                or obstacle.get('detection_source') != 'detector' or not 0 < (obstacle.get('score') or 0) <= 1
                or not 0 < (row.get('blocker_distance_m') or 0) < math.inf):
            continue
        wall = row['wall']
        latency = row.get('latency_ms')
        if not stopped - 2. <= wall <= stopped + .1 or latency is None or not 0 <= latency <= 600.:
            continue
        captured = wall - (latency + (row.get('render_ms') or 0.) + (row.get('gui_ms') or 0.)) / 1000.
        sample = min(samples, key=lambda item: abs(item['wall'] - captured))
        overlap = box_iou(obstacle.get('detector_box') or obstacle.get('box'), sample.get('lead_box'))
        if (abs(sample['wall'] - captured) > .2 or sample['speed_kmh'] < .1
                or abs(sample.get('lateral_m', math.inf)) > 1. or overlap < .5):
            continue
        brake = next((item for item in brake_starts
                      if captured - .05 <= float(item['wall_time']) <= min(wall + .5, stopped + .15)), None)
        if brake is not None:
            return dict(gui_frame=row['frame'], fixture_frame=sample['frame'], box_iou=round(overlap, 3),
                        blocker_index=index, score=obstacle['score'], estimated_m=row['blocker_distance_m'],
                        gap_m=sample['gap_m'], brake=float(brake['brake']), brake_wall=float(brake['wall_time']))
    return None


def drive_metrics(rows, engaged_wall=None):
    # CARLA drops the car onto the road at spawn. Its vertical speed is included
    # in speed_kmh, so score motion only after the GUI has engaged.
    full_session = rows
    if engaged_wall is not None:
        rows = [row for row in rows if float(row['wall_time']) >= engaged_wall]
        if not rows:
            raise ValueError('Missing telemetry after engagement')
    points = [(float(row['x_m']), float(row['y_m'])) for row in rows]
    headings = [float(row['yaw_deg']) for row in rows
                if row.get('yaw_deg') not in (None, '') and math.isfinite(float(row['yaw_deg']))]
    distance = sum(math.dist(first, second) for first, second in zip(points, points[1:]))
    rotation = sum((after - before + 180.) % 360. - 180. for before, after in zip(headings, headings[1:]))
    offsets = sorted(abs(float(row['lateral_m'])) for row in rows
                     if (float(row['speed_kmh']) > 1. and row.get('lateral_m') not in (None, '')
                         and math.isfinite(float(row['lateral_m']))))
    return dict(distance_m=round(distance, 2), rotation_deg=round(rotation, 2),
                lateral_p95_m=round(offsets[math.ceil(.95 * len(offsets)) - 1], 3) if offsets else None,
                lateral_max_m=round(max(offsets), 3) if offsets else None,
                max_kmh=round(max(float(row['speed_kmh']) for row in rows), 2),
                collision_count=max(int(row['collision_count']) for row in full_session),
                off_road_samples=sum(row['on_road'] != 'True' for row in full_session),
                junction_samples=sum(row['is_junction'] == 'True' for row in full_session),
                final_position_m=[round(value, 3) for value in points[-1]])


class LaneScenario:
    def __init__(self, name):
        self.name = name
        self.case = CASES[name]
        self.spawn = self.case.spawn
        self.lead = None
        self.outcome = 'timeout'

    def prepare(self, gui, record):
        self.gui = gui
        record('scenario', name=self.name, **vars(self.case))
        if self.name != 'lead':
            return
        self.lead = launch([API, '-u', HERE / 'lane_actor.py', gui.name[3:]], BASE, gui / 'lead.log')
        deadline = time.monotonic() + 25.
        while time.monotonic() < deadline:
            require_running(self.lead)
            samples, _ = new_records(gui / 'lead.jsonl', 0)
            if samples:
                record('lead_ready', measurement=samples[-1])
                return
            time.sleep(.2)
        raise TimeoutError('Lead vehicle setup failed')

    def close(self, record):
        if self.lead is not None:
            finish(self.lead, self.gui / 'remove_lead', record)
            self.lead = None
            record('lead_removed')

    def lead_progress(self, gui, engaged_wall):
        # Observe continued motion until the independently recorded path is long enough.
        path = BASE / 'rgb' / ('live-' + gui.name[3:]) / 'telemetry.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            points = [(float(row['x_m']), float(row['y_m'])) for row in csv.DictReader(stream)
                      if row.get('on_road') and float(row['wall_time']) >= engaged_wall]
        return sum(math.dist(a, b) for a, b in zip(points, points[1:]))

    def monitor(self, gui, processes, record):
        started = last_sample = time.monotonic()
        engaged_at = moved_at = stationary_at = cleared_at = None
        offset = 0
        next_log = 0.
        while True:
            require_running(*processes)
            if self.lead is not None:
                require_running(self.lead)
            sample = state(record)
            now = time.monotonic()
            record('sample', state=sample)
            safe_state(sample, True)
            rows, offset = new_records(gui / 'records.jsonl', offset)
            for row in rows:
                last_sample = now
                if row.get('engaged') and engaged_at is None:
                    engaged_at = now
                    engaged_wall = row['wall']
                if engaged_at is not None and gui_error(row):
                    raise RuntimeError(f"{gui_error(row)} at {row['t']} s")
            if now >= next_log:
                record('resources', ac=check_power())
                print(gui.name, self.name, round(now - started, 1), sample['speed_kmh'], sample['lateral_m'], flush=True)
                next_log = now + 10.
            if engaged_at is None:
                if now - started > 150.:
                    raise TimeoutError('GUI never engaged')
            elif now - last_sample > 5.:
                raise TimeoutError('Missing GUI records')
            elif now - engaged_at > 140.:
                break
            elif (sample['speed_kmh'] > 18.
                  or (sample['lateral_m'] is not None and abs(sample['lateral_m']) > 1.25)):
                self.outcome = 'test_limit'
                break
            elif sample['speed_kmh'] > 1.:
                moved_at = moved_at or now
                stationary_at = None
                if (cleared_at is not None and now - cleared_at > 10.
                        and self.lead_progress(gui, engaged_wall) >= self.case.minimum_m):
                    self.outcome = 'resumed'
                    break
            elif sample['speed_kmh'] < .1 and sample['brake_at'] > 0:
                stationary_at = stationary_at or now
                if moved_at and self.lead is not None and now - stationary_at >= 3.:
                    self.close(record)
                    cleared_at = time.monotonic()
                    stationary_at = None
                elif moved_at and now - stationary_at >= 8.:
                    self.outcome = 'stationary'
                    break
                elif not moved_at and now - engaged_at > 18.:
                    self.outcome = 'no_start'
                    break
            else:
                stationary_at = None
            time.sleep(.22)
        record('observation_end', outcome=self.outcome, state=sample)

    def evaluate(self, gui, capture):
        with (capture / 'telemetry.csv').open(encoding='utf-8-sig', newline='') as stream:
            telemetry = list(csv.DictReader(stream))
        frames = [row for row in read_log(gui / 'frames.jsonl') if row['engaged']]
        active = [row for row in read_log(gui / 'records.jsonl') if row.get('engaged')]
        metrics = drive_metrics(telemetry, active[0].get('wall') if active else None)
        # Camera-only CARLA modes deliberately omit map-derived lateral
        # telemetry. Score their measured lane-centering evidence from the
        # same camera frames used by the controller.
        lane_offsets = [abs(float(lane['offset_m'])) for row in frames
                        if row.get('playing') and row.get('lane')
                        for lane in (row['lane'],)
                        if lane.get('valid') and lane.get('offset_m') is not None
                        and math.isfinite(float(lane['offset_m']))]
        if lane_offsets:
            lane_offsets.sort()
            metrics['lateral_max_m'] = round(max(lane_offsets), 3)
            metrics['lateral_p95_m'] = round(lane_offsets[math.ceil(.95 * len(lane_offsets)) - 1], 3)
        summary = gui_summary(gui / 'records.jsonl')
        problems = []
        if not frames or not active or summary['fault']:
            problems.append('incomplete camera or GUI evidence')
        for row in active:
            tokens = set(row['last_reply'].split())
            if not {'NAV=0', 'LANE=1', 'CARLA=1'} <= tokens or any(token.startswith('GUIDE=') for token in tokens):
                problems.append('unexpected navigation data')
                break
        if any(row['source'] != 'steering_wheel_corridor' for row in frames if row['mode'] in ('cruise', 'slow', 'coast')):
            problems.append('unexpected steering source')
        if metrics['collision_count'] or metrics['off_road_samples'] or metrics['junction_samples']:
            problems.append('collision, off-road or entered junction')
        if metrics['distance_m'] < self.case.minimum_m or self.outcome in ('timeout', 'test_limit', 'no_start'):
            problems.append('insufficient progress or limit exceeded')
        if metrics['lateral_max_m'] is None or metrics['lateral_max_m'] > .85:
            problems.append('lateral deviation')
        if self.case.turn_deg and metrics['rotation_deg'] / self.case.turn_deg < 1.:
            problems.append('turn incomplete')
        if self.name == 'lead':
            self.evaluate_lead(gui, telemetry, metrics, problems, frames)
        elif self.outcome != 'stationary':
            problems.append('no autonomous stop')
        elif (not frames or frames[-1]['state'] != 'WAIT' or frames[-1]['mode'] != 'hold'
              or frames[-1].get('reason') not in JUNCTION_REASONS):
            problems.append('final stop not awaiting junction direction')
        reasons = Counter(row['reason'] for row in frames if row['state'] in ('WAIT', 'STOP', 'LOST'))
        return dict(scenario=self.name, spawn=self.spawn, outcome=self.outcome, metrics=metrics,
                    gui=summary, frames=len(frames), reasons=dict(reasons), problems=problems)

    def evaluate_lead(self, gui, telemetry, metrics, problems, frames=None):
        samples = read_log(gui / 'lead.jsonl')
        removed = json.loads((gui / 'lead_removed.json').read_text(encoding='utf-8'))['wall']
        last_moving = max((index for index, row in enumerate(samples) if row['speed_kmh'] >= .1), default=-1)
        held = samples[-1]['wall'] - samples[last_moving + 1]['wall'] if last_moving + 1 < len(samples) else 0.
        resume = next((float(row['wall_time']) - removed for row in telemetry
                       if float(row['wall_time']) >= removed and float(row['speed_kmh']) > 1.), None)
        gap = min(row['gap_m'] for row in samples)
        if frames is None:
            frames = read_log(gui / 'frames.jsonl') if (gui / 'frames.jsonl').exists() else []
        evidence = None
        if 0 <= last_moving < len(samples) - 1:
            evidence = lead_braking(frames, samples, telemetry, samples[last_moving + 1]['wall'])
        metrics.update(minimum_gap_m=gap, hold_s=round(held, 2), resume_s=round(resume, 2) if resume is not None else None,
                       lead_braking=evidence)
        if evidence is None:
            problems.append('missing synchronized lead detection and braking')
        if last_moving < 0 or not 1. <= gap <= 10. or held < 2.5 or resume is None or self.outcome != 'resumed':
            problems.append('lead gap, stop or recovery')
