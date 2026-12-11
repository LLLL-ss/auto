"""Reproduce the target bend and other bends after the approach-path update."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
RECORD=PROJECT.parents[1]/'07_整理记录/弯道路径连续优化_v0.9.4_20261108'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['target','regression'])
    p.add_argument('--label',default='after_target')
    p.add_argument('--config')
    p.add_argument('--start',type=float,default=106.)
    p.add_argument('--end',type=float,default=124.)
    p.add_argument('--warmup',type=int,default=96)
    args=p.parse_args()
    RECORD.mkdir(parents=True,exist_ok=True)
    if args.action=='target':
        import tools.repair_turn_video as run
        run.RECORD=RECORD
        run.replay(args.label,args.start,args.end,args.warmup,args.config)
    else:
        import tools.turn_scene_experiment as run
        run.RECORD=RECORD
        run.WINDOWS=[w for w in run.WINDOWS if w[0]!='screenshot']
        run.WINDOWS+=[('target106_124',106.,124.),('bend_057',53.,61.),('bend_623',619.,627.),
                      ('bend_648',644.,652.),('bend_774',770.,778.),('bend_950',946.,954.)]
        run.run(args.label,args.config)
