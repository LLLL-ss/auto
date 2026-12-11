"""Optional per-frame detection evidence; never used as input to the tracker."""
from __future__ import annotations

import json
from pathlib import Path


class DetectionTrace:
    """Stream JSONL to a new file. Coordinates are xyxy pixels on the input image.

    `model` means after model postprocessing and the configured class/score floor,
    NOT every network proposal. Association scores can be promoted by history.
    `emitted` distinguishes detector boxes from optical-flow-only predictions.
    """
    def __init__(self, path, names):
        self.names = names
        self.file = Path(path).open('x', encoding='utf8')
        self.frame = 0

    def with_tracker(self, *args, tracker, shift):
        # A pending track is evidence only if it was UPDATED THIS FRAME; a stale
        # idx belongs to a different input array. Lost/removed tracks never count.
        pending = {int(s.idx): int(s.track_id) for s in tracker.tracked_stracks
                   if not s.is_activated and s.frame_id == tracker.frame_id}
        self(*args, pending=pending, shift=shift)

    def __call__(self, t, raw, screened, distinct, associated, tracks, emitted, *, pending=None, shift=None):
        def box(row):
            return [float(v) for v in row[:4]]

        def candidates(rows, score_key='score'):
            return [dict(box=box(r), cls=self.names[int(r[5])], **{score_key: float(r[4])}) for r in rows]

        record = dict(frame=self.frame, t_s=float(t), model=candidates(raw),
                      screened=candidates(screened), distinct=candidates(distinct),
                      association=candidates(associated, 'association_score'),
                      tracked=[dict(box=box(r), cls=self.names[int(r[6])], track_id=int(r[4]),
                                    input_index=int(r[-1])) for r in tracks],
                      emitted=[dict(box=box(o.box), cls=o.cls, track_id=o.track_id, score=float(o.score),
                                    source=o.detection_source, detector_width_used=getattr(o, 'detector_width_used', False))
                               for o in emitted])
        returned = {r['input_index']: r['track_id'] for r in record['tracked']}
        for i, candidate in enumerate(record['association']):
            if i in returned:
                candidate.update(tracker_status='returned', tracker_id=returned[i])
            elif pending is not None and i in pending:
                candidate.update(tracker_status='pending_confirmation', tracker_id=pending[i])
            else:
                candidate.update(tracker_status='not_returned', tracker_id=None)
        record['background_shift_px'] = shift
        self.file.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
        self.frame += 1

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
