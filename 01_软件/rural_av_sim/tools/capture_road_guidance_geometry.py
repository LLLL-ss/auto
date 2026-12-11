"""Capture current observed road geometry for repeatable CPU planner diagnostics."""
import os,sys,pickle
from pathlib import Path
APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP)); os.environ["RURALAV_RESOURCE_DIR"]=str(APP)
from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
root=APP.parents[1]; record=root/"07_整理记录/道路约束走廊与转角_v0.18.0_20261109"
source=VideoSource(root/"02_原始数据/行车录像/云E29415_1.mp4")
pipe=Pipeline(load_config(),source.path if hasattr(source,"path") else root/"02_原始数据/行车录像/云E29415_1.mp4",source.width,source.height)
rows=[]; original=pipe.road_guidance.update
pending=[]
def capture(road,t,speed):
 pending.append(pickle.dumps(road,protocol=5))
 return original(road,t,speed)
pipe.road_guidance.update=capture
source.seek(4560)
for i in range(4560,4896):
 idx,pixels=source.read(); result=pipe.process(idx,source.time_of(idx),pixels)
 rows.append((idx,result.t_s,pickle.dumps(result.road,protocol=5),pending.pop(),pipe.cam,result.prediction.raw_speed_mps))
 if (i-4560+1)%64==0: print(i,flush=True)
with (record/"observed_geometry.pkl").open("wb") as f: pickle.dump(dict(rows=rows,cfg=pipe.cfg,cam=pipe.cam,selfcal=pipe.selfcal,vehicle=pipe.vehicle),f,protocol=5)
source.close()
