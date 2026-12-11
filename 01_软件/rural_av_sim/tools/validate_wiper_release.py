"""Paired real-video checks for windscreen-wiper occlusion handling.

Blade presence labels and conservative blade-interior polygons were visually
reviewed before model execution. They are small engineering checks, not a
representative benchmark or expert segmentation truth. No steering/CAN or
metric ranging truth is available in these clips.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))
RECORD = ROOT/"07_整理记录/雨刷遮挡鲁棒优化_v0.15.0_20261109"
CASES = (
    ("sweep_a", "云E29415_1", 2424, 2441, 2432),
    ("sweep_b", "云E29415_1", 2500, 2517, 2508),
    ("sweep_c", "云E29415_1", 2556, 2573, 2564),
    ("vehicle_clear", "云E29729_1", 5656, 5673, 5664),
    ("bend_clear", "云E29729_2", 1824, 1841, 1832),
)
PRESENT = {"sweep_a": [2432], "sweep_b": [2508], "sweep_c": [2564],
           "vehicle_clear": [], "bend_clear": []}
HELDOUT_CASES=(("heldout_2", "云E29415_2",2400,2417,2403),)
HELDOUT_PRESENT={"heldout_2":[2403,2407]}
PIPELINE_CASES=CASES+HELDOUT_CASES
ALL_PRESENT={**PRESENT,**HELDOUT_PRESENT}
# Conservative, hand-chosen blade INTERIORS only, at original 1280x720.
# The blur boundary is deliberately not claimed to be ground-truth segmentation.
INTERIORS = {
    "sweep_a": {2432: [[0, 145], [1279, 145], [1279, 180], [0, 180]]},
    "sweep_b": {2508: [[0, 180], [1279, 210], [1279, 275], [0, 240]]},
    "sweep_c": {2564: [[0, 335], [1279, 345], [1279, 370], [0, 366]]},
}


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", image)[1].tofile(path)


def annotations():
    return {"annotation_kind": "assistant visual review of contact sheets and individual blade frames",
        "review_scope": "85 frames, three visible blade frames and 82 clear frames; not an expert benchmark",
        "development_extension_scope": {"video":"云E29415_2","start":2400,"end_exclusive":2417,
                          "blade_present_frames":[2403,2407],
                          "note":"Originally held out; first frozen detector missed both bottom-clipped blades. These frames were then used for a bottom-only repair and are development data. First failure remains in iteration1."},
        "reviewed_images_dir": str(RECORD/"validation/annotations"),
        "reviewed_contact_sheets_sha256": {p.name: sha(p) for p in (RECORD/"validation/annotations").glob("*_sheet.png")},
        "cases": [{"case": name, "video": stem, "start_frame": start, "end_frame_exclusive": end,
                   "blade_present_frames": PRESENT[name],
                   "conservative_blade_interiors": INTERIORS.get(name, {}),
                   "positive_visible_object": ({"frame": 5664, "class": "car", "box": [393,315,490,400]}
                                               if name == "vehicle_clear" else None)}
                  for name, stem, start, end, _ in CASES]}


def detector_checks(output,cases=CASES,present=PRESENT,interiors=INTERIORS,group="detector"):
    from ruralav.config import load_config
    from ruralav.perception.wiper import WiperOcclusion
    from ruralav.video import VideoSource
    cfg = load_config(overrides={"wiper": {"enabled": True}})
    rows, times = [], []
    for name, stem, start, end, _ in cases:
        source = VideoSource(ROOT/"02_原始数据/行车录像"/f"{stem}.mp4")
        detector = WiperOcclusion(cfg, source.width, source.height)
        source.seek(start)
        for _ in range(start, end):
            index, image = source.read()
            begun = time.perf_counter()
            result = detector.update(image, source.time_of(index))
            elapsed = (time.perf_counter()-begun)*1000
            times.append(elapsed)
            row = {"case": name, "frame": index, "expected_present": index in present[name],
                   "detected": result.active, "coverage": result.coverage,
                   "confidence": result.confidence, "elapsed_ms": elapsed}
            polygon = interiors.get(name, {}).get(index)
            if polygon is not None:
                interior = np.zeros(result.mask.shape, np.uint8)
                cv2.fillPoly(interior, [np.asarray(polygon, np.int32)], 255)
                row["manual_interior_coverage"] = float(np.mean(result.mask[interior != 0] != 0))
                overlay = image.copy()
                overlay[result.mask != 0] = (.45*overlay[result.mask != 0]+.55*np.array([0,0,255])).astype(np.uint8)
                cv2.polylines(overlay, [np.asarray(polygon, np.int32)], True, (0,255,255), 2)
                save_png(output/group/f"{name}_{index}_overlay.png", overlay)
                save_png(output/group/f"{name}_{index}_mask.png", result.mask)
            elif result.active:
                overlay=image.copy()
                overlay[result.mask != 0]=(.45*overlay[result.mask != 0]+.55*np.array([0,0,255])).astype(np.uint8)
                save_png(output/group/f"{name}_{index}_false_positive.png",overlay)
            rows.append(row)
        source.close()
    tp = sum(r["detected"] and r["expected_present"] for r in rows)
    fp = sum(r["detected"] and not r["expected_present"] for r in rows)
    fn = sum(not r["detected"] and r["expected_present"] for r in rows)
    report = {"rows": rows, "frame_labels": {"tp": tp, "fp": fp, "fn": fn,
        "tn": len(rows)-tp-fp-fn, "precision": tp/(tp+fp) if tp+fp else None,
        "recall": tp/(tp+fn) if tp+fn else None},
        "elapsed_ms_p50": float(np.median(times)), "elapsed_ms_p95": float(np.percentile(times,95)),
        "limitation": "Very small visually reviewed frame set; polygons cover conservative blade interiors only. Coverage is not full-mask IoU or pixel precision."}
    write_json(output/f"{group}_summary.json", report)
    return report


def row_from_result(result):
    motion, turn, pred, road = result.motion, result.vehicle_turn, result.prediction, result.road
    return {"frame": result.frame_idx, "t_s": result.t_s,
        "motion_valid": motion.valid, "motion_raw_yaw_deg_s": motion.raw_yaw_rate_deg_s,
        "motion_yaw_deg_s": motion.yaw_rate_deg_s, "motion_confidence": motion.confidence,
        "motion_tracks": motion.n_tracks, "motion_inliers": motion.n_inliers,
        "prediction_valid": pred.valid, "prediction_source": pred.source,
        "prediction_motion_observation_age_s":getattr(pred,"motion_observation_age_s",0.),
        "prediction_yaw_deg_s": pred.yaw_rate_deg_s,
        "prediction_heading_deg": pred.heading_change_deg,
        "steering_valid": turn.valid, "steering_angle_deg": turn.angle_deg,
        "steering_raw_deg": turn.raw_angle_deg, "steering_direction": turn.direction,
        "road_usable": road.usable, "road_status": road.status, "road_confidence": road.confidence,
        "road_reason": road.reason, "road_source": road.geometry_source,
        "wiper_active": getattr(result,"wiper_active",False),
        "wiper_coverage": getattr(result,"wiper_coverage",0.),
        "wiper_confidence": getattr(result,"wiper_confidence",0.),
        "wiper_note": getattr(result,"wiper_note",""),
        "wiper_inferred_road_fraction": result.timing_ms.get("wiper_inferred_road_fraction",0.),
        "road_mask_fraction": float(np.mean(result.road_mask != 0)) if result.road_mask is not None else None,
        "obstacles": [{"class": ob.cls, "track_id": ob.track_id, "score": ob.score,
                       "box": ob.box, "distance_m": ob.distance_m,
                       "distance_valid": ob.distance_valid, "source": ob.detection_source,
                       "distance_status": ob.distance_status} for ob in result.obstacles],
        "timing_ms": result.timing_ms}


def series_metrics(rows):
    def variation(field, valid_field):
        steps = [abs(b[field]-a[field]) for a,b in zip(rows, rows[1:])
                 if a[valid_field] and b[valid_field] and math.isfinite(a[field]) and math.isfinite(b[field])]
        return {"step_p95": float(np.percentile(steps,95)) if steps else None,
                "step_max": max(steps, default=None), "total_variation": sum(steps)}
    return {"frames": len(rows), "motion_valid": sum(r["motion_valid"] for r in rows),
            "prediction_valid": sum(r["prediction_valid"] for r in rows),
            "prediction_bridged":sum(r["prediction_valid"] and r["prediction_source"]=="wiper_short_motion_prediction" for r in rows),
            "steering_valid": sum(r["steering_valid"] for r in rows),
            "road_usable": sum(r["road_usable"] for r in rows),
            "road_statuses": dict(Counter(r["road_status"] for r in rows)),
            "raw_yaw": variation("motion_raw_yaw_deg_s", "motion_valid"),
            "prediction_heading": variation("prediction_heading_deg", "prediction_valid"),
            "steering": variation("steering_angle_deg", "steering_valid"),
            "pipeline_ms_p50": float(np.median([r["timing_ms"].get("pipeline",0.) for r in rows]))}


def run_pipeline_case(pipe, source, renderer, case, output):
    from ruralav.export import FrameCSV, SteeringCSV, PredictionCSV
    name, stem, start, end, target = case
    dest = output/name
    dest.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(start)
    rows = []
    fcsv, scsv, pcsv = FrameCSV(dest/"frames.csv",12), SteeringCSV(dest/"steering.csv"), PredictionCSV(dest/"prediction.csv")
    try:
        for _ in range(start,end):
            index, image = source.read()
            original=image.copy()
            result = pipe.process(index, source.time_of(index), image)
            assert np.array_equal(original,image),"Pipeline modified original frame pixels"
            if result.prediction.source=="wiper_short_motion_prediction":
                assert result.prediction.wiper_guard_active
                assert result.prediction.motion_observation_status in ("missing", "occlusion_rejected")
                assert 0.<result.prediction.motion_observation_age_s<=float(pipe.cfg["prediction"].get("wiper_bridge_max_age_s", .18))+1e-8
            rows.append(row_from_result(result))
            assert result.vehicle_turn.valid == math.isfinite(result.vehicle_turn.angle_deg)
            fcsv.write(result,result.timing_ms); scsv.write(result); pcsv.write(result)
            if index == target:
                save_png(dest/"rendered.png",renderer.draw(image,result,{"bev":False}))
                save_png(dest/"raw.png",image)
                if getattr(result,"wiper_mask",None) is not None:
                    save_png(dest/"wiper_mask.png",result.wiper_mask)
    finally:
        fcsv.close();scsv.close();pcsv.close()
    for filename in ("steering.csv","frames.csv","prediction.csv"):
        with (dest/filename).open(encoding="utf-8-sig",newline="") as stream:
            saved = list(csv.DictReader(stream))
        assert len(saved)==len(rows) and not any(None in r for r in saved),filename
        for a,b in zip(saved,rows):
            if filename=="prediction.csv":
                assert a["prediction_source"]==b["prediction_source"]
                if b["prediction_valid"] and "prediction_motion_observation_age_s" in a:
                    assert math.isclose(float(a["prediction_motion_observation_age_s"]),b["prediction_motion_observation_age_s"],abs_tol=1e-6)
            elif b["steering_valid"]:
                assert math.isclose(float(a["steering_wheel_angle_deg"]),b["steering_angle_deg"],abs_tol=1e-6)
            else:
                assert not a["steering_wheel_angle_deg"]
            if "wiper_active" in a:
                assert int(a["wiper_active"])==int(b["wiper_active"])
                assert math.isclose(float(a["wiper_coverage"]),b["wiper_coverage"],abs_tol=1e-6)
    write_json(dest/"observations.json",rows)
    metrics=series_metrics(rows)
    write_json(dest/"metrics.json",metrics)
    return rows, metrics


def pipeline_checks(output):
    # Imports are delayed so annotation/detector review does not allocate GPUs.
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    import torch
    report={"before":{},"after":{},"inputs_sha256":{},
            "limitation":"Same real frames, wiper enabled/disabled; numerical stability and usability diagnostics, no steering/ranging truth."}
    all_rows={}
    videos=dict.fromkeys(case[1] for case in PIPELINE_CASES)
    for mode,enabled in (("before",False),("after",True)):
        all_rows[mode]={}
        for stem in videos:
            video=ROOT/"02_原始数据/行车录像"/f"{stem}.mp4"
            if stem not in report["inputs_sha256"]:
                report["inputs_sha256"][stem]=sha(video)
            source=VideoSource(video)
            cfg=load_config(overrides={"wiper":{"enabled":enabled}})
            pipe=Pipeline(cfg,video,source.width,source.height)
            renderer=Renderer(pipe.cfg,pipe.cam)
            for case in (c for c in PIPELINE_CASES if c[1]==stem):
                rows,metrics=run_pipeline_case(pipe,source,renderer,case,output/mode)
                report[mode][case[0]]=metrics
                all_rows[mode][case[0]]=rows
                print(f'{mode} {case[0]}: {metrics["motion_valid"]}/{metrics["frames"]} motion, {metrics["road_usable"]} road',flush=True)
            source.close();del renderer,pipe,source;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    # One independently visible car is a sanity check only, not dataset recall.
    def iou(a,b):
        x1,y1=max(a[0],b[0]),max(a[1],b[1]);x2,y2=min(a[2],b[2]),min(a[3],b[3])
        inter=max(0.,x2-x1)*max(0.,y2-y1)
        return inter/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
    target=[393,315,490,400]
    report["visible_car_check"]={}
    for mode in ("before","after"):
        row=next(r for r in all_rows[mode]["vehicle_clear"] if r["frame"]==5664)
        matches=[ob for ob in row["obstacles"] if ob["class"]=="car" and iou(ob["box"],target)>.3]
        report["visible_car_check"][mode]={"matched":bool(matches),"matches":matches}
    report["paired_continuity"]={}
    for case in PIPELINE_CASES:
        name=case[0]
        before,after=all_rows["before"][name],all_rows["after"][name]
        paired=[]
        for b,a in zip(before,after):
            assert b["frame"]==a["frame"] and b["t_s"]==a["t_s"]
            paired.append({"frame":a["frame"],"manual_blade_present":a["frame"] in ALL_PRESENT[name],
                "active":bool(a["timing_ms"].get("wiper_active",False)),
                "mask_fraction":a["timing_ms"].get("wiper_coverage",0.),
                "before_motion_valid":b["motion_valid"],"after_motion_valid":a["motion_valid"],
                "after_prediction_source":a["prediction_source"],
                "after_prediction_motion_observation_age_s":a["prediction_motion_observation_age_s"],
                "before_raw_yaw":b["motion_raw_yaw_deg_s"],"after_raw_yaw":a["motion_raw_yaw_deg_s"],
                "before_steering":b["steering_angle_deg"],"after_steering":a["steering_angle_deg"],
                "before_road_status":b["road_status"],"after_road_status":a["road_status"]})
        report["paired_continuity"][name]=paired
    write_json(output/"pipeline_summary.json",report)
    return report


def blade_overlay_audit(output):
    """Count overlays on manually confirmed blade interiors, excluding HUD."""
    report={}
    for name,frames in INTERIORS.items():
        # Every positive case currently has one reviewed target frame.
        polygon=next(iter(frames.values()))
        report[name]={}
        for mode in ("before","after"):
            folder=output/mode/name
            original=cv2.imdecode(np.fromfile(folder/"raw.png",np.uint8),cv2.IMREAD_COLOR)
            rendered=cv2.imdecode(np.fromfile(folder/"rendered.png",np.uint8),cv2.IMREAD_COLOR)
            mask=np.zeros(original.shape[:2],np.uint8)
            cv2.fillPoly(mask,[np.asarray(polygon,np.int32)],1)
            mask[68:221,:471]=0
            mask[70:107,480:1001]=0
            mask=mask.astype(bool)
            changed=np.max(np.abs(rendered.astype(np.int16)-original.astype(np.int16)),axis=2)>3
            yellow=np.linalg.norm(rendered.astype(float)-np.array([0.,190.,255.]),axis=2)<35.
            report[name][mode]={"manually_confirmed_interior_pixels":int(mask.sum()),
                "overlay_changed_pixels":int(np.sum(changed&mask)),
                "yellow_edge_pixels":int(np.sum(yellow&mask))}
    write_json(output/"blade_overlay_audit.json",report)
    return report


def report_markdown(path, report):
    detector=report["detector"]
    labels=detector["frame_labels"]
    lines=["# 雨刷遮挡鲁棒性验证","",
        "采用三个雨刷扫动窗口与两个无雨刷窗口。85帧均已视觉复核，3帧存在明显雨刷，82帧未见雨刷。标签仅为助手工程复核，不是专家标注或独立大规模测试集。", "",
        f"雨刷帧级审计为TP {labels['tp']}、FP {labels['fp']}、FN {labels['fn']}、TN {labels['tn']}。检测耗时中位数{detector['elapsed_ms_p50']:.2f}毫秒，P95 {detector['elapsed_ms_p95']:.2f}毫秒。",
        "三个手绘多边形仅覆盖肉眼明确的雨刷内部，统计其被掩膜覆盖的比例，不把该比例称为完整雨刷像素精度。", ""]
    if "heldout_detector" in report:
        h=report["heldout_detector"]["frame_labels"]
        lines += ["扩展开发样本为云E29415_2的2400至2416帧，包含真实会车与两帧底边截断雨刷。初版冻结模型在该窗口漏检两帧，失败证据保留在iteration1；随后用于底边专项修复，现已属于开发样本，不能再称为独立测试集。",
                  f"该17帧扩展审计TP {h['tp']}、FP {h['fp']}、FN {h['fn']}、TN {h['tn']}，须与原85帧分开报告。", ""]
    if "pipeline" in report:
        p=report["pipeline"]
        lines += ["|窗口|帧数|运动观测有效 关→开|道路可用 关→开|走廊有效 关→开|新版短时预测桥接帧|转角单步P95 关→开|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name,_,_,_,_ in PIPELINE_CASES:
            b,a=p["before"][name],p["after"][name]
            fmt=lambda value:f'{value:.3f}' if value is not None else '无有效相邻对'
            lines.append(f'|{name}|{a["frames"]}|{b["motion_valid"]}→{a["motion_valid"]}|{b["road_usable"]}→{a["road_usable"]}|{b["prediction_valid"]}→{a["prediction_valid"]}|{a["prediction_bridged"]}|{fmt(b["steering"]["step_p95"])}→{fmt(a["steering"]["step_p95"])}|')
        lines += ["", "两组运行使用相同录像帧及模型配置，仅雨刷保护开关不同。短窗口的模型初始化和跟踪状态影响结果，不能视为全录像性能。白色前车检查只验证一个可见目标，没有完整检测、测距或方向盘真值，不报告真实召回率和角度误差改善。"]
        lines += ["", "转角单步P95并非每个窗口都降低。不能把排除雨刷像素等同于所有片段更平滑；特别是当前未发现雨刷时，两段清晰对照窗口的偏航、走廊和转角逐帧相同。前车单目标检查的检测框、得分与距离两组也相同。",
                  "短时桥接仅在已检测雨刷且当前运动失效时使用最近有效偏航，最多0.12秒，不刷新其年龄。桥接保留独立prediction_source及观测年龄；上表运动观测有效数不会把桥接算作实测恢复。"]
    if "blade_overlay" in report:
        lines += ["", "## 雨刷像素上的错误叠加审计", "",
                  "在肉眼确认的雨刷内部多边形上排除HUD区域，统计原始画面被道路或边界渲染改变的像素。它检验显示是否把雨刷当作路面或路缘，不等同于道路分割准确率。", "",
                  "|窗口|内部有效像素|被叠加改变像素 关→开|黄色边界像素 关→开|",
                  "|---|---:|---:|---:|"]
        for name,m in report["blade_overlay"].items():
            b,a=m["before"],m["after"]
            lines.append(f'|{name}|{a["manually_confirmed_interior_pixels"]}|{b["overlay_changed_pixels"]}→{a["overlay_changed_pixels"]}|{b["yellow_edge_pixels"]}→{a["yellow_edge_pixels"]}|')
    lines += ["", "被雨刷遮住的像素不是当前真实观测。任何短时补全或旧帧输运都应标为推算，不能把暂时未知区域当成已经验证可通行。降低跳变也可能来自拒绝观测，必须连同有效率一起看。", "",
              "逐帧结果、输入和代码哈希、掩膜覆盖图及标准CSV均保存在同目录。"]
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RECORD/"validation")
    parser.add_argument("--detector-only",action="store_true")
    parser.add_argument("--reuse-pipeline",action="store_true",help="Reuse unchanged-core pipeline evidence; recompute detector and image audits only")
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    paths=[APP/"configs/default.yaml",APP/"ruralav/pipeline.py",APP/"ruralav/perception/wiper.py",
           APP/"ruralav/perception/motion.py",APP/"ruralav/perception/road_extract.py",
           APP/"ruralav/perception/obstacles.py",APP/"ruralav/perception/ranging.py",
           APP/"ruralav/perception/occlusion.py",APP/"ruralav/perception/occlusion_support.py",
           APP/"ruralav/types.py",APP/"ruralav/config.py",APP/"ruralav/export.py",
           APP/"ruralav/viz/render.py",APP/"ruralav/planning/prediction.py",Path(__file__)]
    initial_hashes={str(p):sha(p) for p in paths if p.exists()}
    write_json(args.out/"manual_annotations.json",annotations())
    report={"detector":detector_checks(args.out)}
    report["heldout_detector"]=detector_checks(args.out,HELDOUT_CASES,HELDOUT_PRESENT,{},"heldout_detector")
    if not args.detector_only:
        if args.reuse_pipeline:
            previous=json.loads((args.out/"summary.json").read_text(encoding="utf-8"))
            for p,digest in previous["code_sha256"].items():
                if Path(p).resolve()!=Path(__file__).resolve() and sha(p)!=digest:
                    raise ValueError(f"Core changed since saved pipeline run: {p}")
            report["pipeline"]=json.loads((args.out/"pipeline_summary.json").read_text(encoding="utf-8"))
            report["pipeline_evidence_reused"]=True
            report["pipeline_execution_code_sha256"]=previous.get("pipeline_execution_code_sha256",previous["code_sha256"])
        else:
            report["pipeline"]=pipeline_checks(args.out)
            report["pipeline_evidence_reused"]=False
            report["pipeline_execution_code_sha256"]=initial_hashes
        report["blade_overlay"]=blade_overlay_audit(args.out)
    report["code_sha256"]={str(p):sha(p) for p in paths if p.exists()}
    report["code_unchanged_during_run"]=(report["code_sha256"]==initial_hashes)
    report["annotation_sha256"]=sha(args.out/"manual_annotations.json")
    write_json(args.out/"summary.json",report);report_markdown(args.out/"验证报告.md",report)
    print(json.dumps(clean({"detector":report["detector"]["frame_labels"],"out":str(args.out)}),ensure_ascii=False),flush=True)


if __name__=="__main__":main()
