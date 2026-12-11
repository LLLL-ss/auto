"""Run final native geometry and the broader turn regressions for v0.9.3."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.diagnose_bend_geometry import RECORD,VIDEO


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['target','regression'])
    p.add_argument('--label',default='native');p.add_argument('--config');p.add_argument('--warmup',type=int,default=96)
    p.add_argument('--start',type=float,default=106.);p.add_argument('--end',type=float,default=124.);a=p.parse_args()
    if a.action=='target':
        import tools.repair_turn_video as run
        run.RECORD=RECORD
        run.replay(a.label,a.start,a.end,a.warmup,a.config)
    else:
        import tools.turn_scene_experiment as run
        run.RECORD=RECORD
        run.WINDOWS=[w for w in run.WINDOWS if w[0]!='screenshot']
        run.WINDOWS+=[('target106_124',106.,124.),('bend_057',53.,61.),('bend_623',619.,627.),
                      ('bend_648',644.,652.),('bend_774',770.,778.),('bend_950',946.,954.)]
        run.run(a.label,a.config)
