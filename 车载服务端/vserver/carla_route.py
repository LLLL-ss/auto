"""Continuous driving routes derived from CARLA lane successors."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace


MAX_ROUTE_GAP_M = 2.5


def segment(wp):
    return wp.road_id, wp.section_id, wp.lane_id


def _section_points(start):
    # CARLA's lane-end query can continue through several OpenDRIVE sections.
    # Each section is already its own graph node. Never replay the next one.
    points = [start]
    key = segment(start)
    for wp in start.next_until_lane_end(1.):
        if segment(wp) != key:
            break
        points.append(wp)
    return points


class LaneRoute:
    def __init__(self, road_map, start, carla):
        import networkx as nx
        from agents.navigation.local_planner import RoadOption

        self.options = RoadOption
        self.graph = nx.DiGraph()
        self.lanes = {}
        topology = road_map.get_topology()
        for entry, _ in topology:
            key = segment(entry)
            if key not in self.lanes:
                self.lanes[key] = _section_points(entry)
        # A junction merge can be offset by a whole lane (Town03), or link a
        # long section back to its own beginning (Town06).
        self.graph.add_nodes_from(self.lanes)
        for entry, exit_wp in topology:
            key, dest = segment(entry), segment(exit_wp)
            end = self.lanes[key][-1].transform.location
            if dest in self.lanes and end.distance(self.lanes[dest][0].transform.location) <= MAX_ROUTE_GAP_M:
                self.graph.add_edge(key, dest, weight=len(self.lanes[key]))
        self.changes = {}
        # Outer ring lanes may have no junction leading back into the city.
        for key, points in self.lanes.items():
            if len(points) < 55 or points[0].is_junction:
                continue
            for side in ('Left', 'Right'):
                if not all(str(p.lane_change) in (side, 'Both') for p in points[12:44]):
                    continue
                other = [getattr(p, f'get_{side.lower()}_lane')() for p in points]
                if any(p is None or p.lane_type != carla.LaneType.Driving for p in other):
                    continue
                dest = segment(other[0])
                if dest not in self.lanes or dest[2]*key[2] <= 0 or any(segment(p) != dest for p in other):
                    continue
                for successor in list(self.graph.successors(dest)):
                    if (dest, successor) in self.changes or self.graph.has_edge(key, successor):
                        continue
                    self.graph.add_edge(key, successor, weight=len(points)+120)
                    self.changes[key, successor] = self._blend(points, other, carla)
        # A terminating lane may still have a legal exit through a lane change.
        while dead_ends := [key for key, count in self.graph.out_degree if not count]:
            self.graph.remove_nodes_from(dead_ends)
        self.lanes = {key: points for key, points in self.lanes.items() if key in self.graph}
        self.targets = {key for key, lane in self.lanes.items() if not lane[0].is_junction}
        self.cursor = segment(start)
        self.initial = _section_points(start)
        self.history = deque(maxlen=20)
        self.pending = deque()
        # A lane change needs the entire section, which may be unavailable at spawn.
        successors = self.graph[self.cursor] if self.cursor in self.graph else ()
        first = next((n for n in successors if (self.cursor, n) not in self.changes), None)
        if first is None:
            raise ValueError(f'CARLA 起点没有连续的后续路线 {self.cursor}')
        self.pending.append(first)
        self.planned = set()
        self.paths = nx.single_source_dijkstra

    @staticmethod
    def _blend(points, other, carla):
        result = list(points[:12])
        for i in range(12, 44):
            t = (i-12)/32
            ratio = t*t*(3-2*t)
            a, b = points[i].transform, other[i].transform
            loc = a.location + (b.location-a.location)*ratio
            result.append(SimpleNamespace(transform=carla.Transform(loc, a.rotation), is_junction=False))
        return result + other[44:]

    def extend(self, visited):
        plan = []
        while len(plan) < 250:
            source = self.cursor
            if not self.pending:
                distances, paths = self.paths(self.graph, source, weight='weight')
                candidates = self.targets.intersection(paths) - {source}
                remaining = candidates - visited - self.planned
                if not remaining:
                    self.planned.clear()
                    remaining = candidates - visited or candidates
                target = min(remaining, key=lambda n: (distances[n], n))
                self.pending.extend(paths[target][1:])
            dest = self.pending.popleft()
            points = self.initial or self.changes.get((source, dest), self.lanes[source])
            self.initial = None
            for wp in points:
                if plan and plan[-1][0].transform.location.distance(wp.transform.location) > MAX_ROUTE_GAP_M:
                    raise ValueError(f'CARLA 路线不连续 {source} → {dest}')
                plan.append((wp, self.options.LANEFOLLOW))
            self.planned.add(source)
            self.cursor = dest
        return plan

    def reference(self, location, queue):
        # Crossing lanes can be closer than the lane we are turning along.
        from itertools import islice
        nearby = [*self.history, *(p for p, _ in islice(queue, 12))]
        return min(nearby, key=lambda wp: wp.transform.location.distance(location), default=None)
