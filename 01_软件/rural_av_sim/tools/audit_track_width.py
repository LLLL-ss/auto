"""Export narrow track boxes for manual review; works on old and new diagnostic JSONL."""
import argparse
import csv
import json
import math
from pathlib import Path


FIELDS = ('frame', 't_s', 'track_id', 'input_index', 'class', 'model_score', 'width_ratio',
          'tracker_width_px', 'observed_width_px', 'emitted_width_px', 'detector_width_used')


def narrow_tracks(records, max_ratio=2 / 3):
    if not 0 < max_ratio <= 1:
        raise ValueError('max_ratio must be in (0, 1]')
    for rec in records:
        shown = {o['track_id']: o for o in rec['emitted'] if o['source'] == 'detector' and o['track_id'] is not None}
        for track in rec['tracked']:
            i = track['input_index']
            if not 0 <= i < len(rec['distinct']):
                raise ValueError(f"invalid current input index {i} at frame {rec['frame']}")
            row = rec['distinct'][i]
            if row['cls'] not in {'car', 'bus', 'truck'}:
                continue
            measured = row['box'][2] - row['box'][0]
            filtered = track['box'][2] - track['box'][0]
            if not (math.isfinite(measured) and math.isfinite(filtered) and 0 < filtered <= max_ratio * measured):
                continue
            ob = shown.get(track['track_id'])
            yield (rec['frame'], rec['t_s'], track['track_id'], i, row['cls'], row['score'],
                   round(filtered / measured, 5), round(filtered, 2), round(measured, 2),
                   round(ob['box'][2] - ob['box'][0], 2) if ob else '',
                   int(ob['detector_width_used']) if ob and 'detector_width_used' in ob else '')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--max-ratio', type=float, default=2 / 3, help='tracker width / same-frame detector width')
    a = p.parse_args()
    if not 0 < a.max_ratio <= 1:
        p.error('--max-ratio must be in (0, 1]')
    with a.trace.open(encoding='utf8') as src, a.output.open('x', newline='', encoding='utf-8-sig') as dst:
        w = csv.writer(dst); w.writerow(FIELDS); w.writerows(narrow_tracks(map(json.loads, src), a.max_ratio))


if __name__ == '__main__':
    main()
