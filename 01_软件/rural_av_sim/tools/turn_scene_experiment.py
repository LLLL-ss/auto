"""Reproducible turn-scene sampling, annotation and before/after evaluation."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RECORD = ROOT / "07_整理记录/弯道专项优化_20261108"
VIDEO = ROOT / "02_原始数据/行车录像/云E29729_2.mp4"
sys.path.insert(0, str(PROJECT))


def write_image(path, bgr):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, bgr)[1].tofile(str(path))


def sample(times, name="overview", video=VIDEO, *, record=RECORD):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    for t in times:
        index = round(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot decode {video.name}:{index}")
        frame = cv2.resize(frame, (640, 360))
        write_image(record / "samples" / video.stem / f"{index:05d}.jpg", frame)
        frames.append((index, t, frame))
    cap.release()
    for offset in range(0, len(frames), 12):
        sheet = Image.new("RGB", (1920, 1160), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (index, t, frame) in enumerate(frames[offset:offset + 12]):
            x, y = (k % 4) * 480, (k // 4) * 386
            sheet.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((480,270)), (x,y+25))
            draw.text((x+8,y+5), f"{video.stem[1:]}  t={t:.2f}s  frame={index}", fill="black")
        target = record / f"{name}_{offset//12+1:02d}.jpg"
        sheet.save(target, quality=92)
        print(target, flush=True)


WINDOWS = [
    ("screenshot", 110., 122.), ("bend_078", 76., 84.),
    ("bend_260", 256., 264.), ("bend_300", 296., 304.),
    ("bend_460", 456., 464.), ("bend_580", 576., 584.),
    ("bend_640", 636., 644.), ("bend_760", 756., 764.),
    ("bend_780", 776., 784.), ("bend_820", 816., 824.),
    ("bend_880", 876., 884.), ("bend_940", 936., 944.),
    ("bend_1040", 1036., 1044.), ("bend_1060", 1056., 1064.),
    ("bend_1100", 1096., 1104.), ("straight_200", 196., 204.),
    ("straight_660", 656., 664.), ("straight_1000", 996., 1004.)]


def reversal(points):
    if points is None:
        return 0.
    p = np.asarray(points)
    p = p[np.isfinite(p).all(1)]
    if len(p)<3:
        return 0.
    u = p[:,0]
    return float(max(0., min(u[0],u[-1])-u.min(), u.max()-max(u[0],u[-1])))


def run(label, config=None, names=None):
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    src = VideoSource(VIDEO)
    cfg = load_config(config)
    pipe = Pipeline(cfg, VIDEO, src.width, src.height)
    renderer = Renderer(pipe.cfg,pipe.cam)
    out = RECORD / label
    out.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for name, begin, end in WINDOWS:
        if names and name not in names:
            continue
        start,stop=round(begin*src.fps),round(end*src.fps)
        src.seek(start)
        pipe.reset()
        rows=[]
        writer=cv2.VideoWriter(str(out/f"{name}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),src.fps,(960,540))
        for _ in range(stop-start):
            idx,frame=src.read()
            if frame is None:raise RuntimeError("Unexpected EOF")
            result=pipe.process(idx,src.time_of(idx),frame)
            g=result.road
            row={"clip":name,"frame":idx,"t":src.time_of(idx),"status":g.status,"confidence":g.confidence,
                 "reason":g.reason,"parts":g.conf_parts,"motion_rate":result.motion.yaw_rate_deg_s,
                 "motion_conf":result.motion.confidence,"heading":result.steer.road_heading_deg,
                 "center_reversal_px":reversal(g.center_px),"reference_reversal_px":reversal(g.ref_px),
                 "center":None if g.center_px is None else g.center_px.tolist(),
                 "reference":None if g.ref_px is None else g.ref_px.tolist(),
                 "corridor":None if result.corridor_px is None else result.corridor_px.tolist(),
                 "timing":result.timing_ms}
            rows.append(row)
            rendered=renderer.draw(frame,result,{"bev":False})
            writer.write(cv2.resize(rendered,(960,540)))
            if idx%16==4 or idx in (1828,4833):
                write_image(out/f"{name}_{idx:05d}.jpg",cv2.resize(rendered,(960,540)))
        writer.release()
        all_rows.extend(rows)
        (out/f"{name}.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf-8")
        print(json.dumps({"clip":name,"frames":len(rows),"visible":sum(r['reference'] is not None for r in rows),
                          "reversals":sum(r['reference_reversal_px']>.05*src.width for r in rows)},ensure_ascii=False),flush=True)
    src.close()
    (out/"pipeline.json").write_text(json.dumps(pipe.describe(),ensure_ascii=False,indent=2),encoding="utf-8")
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sample","run"])
    parser.add_argument("--times", type=float, nargs="+")
    parser.add_argument("--name", default="overview")
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--config")
    parser.add_argument("--clips",nargs="+")
    args = parser.parse_args()
    RECORD.mkdir(parents=True, exist_ok=True)
    if args.action=="sample":
        sample(args.times or list(range(0,1200,20)), args.name, args.video)
    else:
        run(args.name,args.config,args.clips)


if __name__ == "__main__":
    main()
