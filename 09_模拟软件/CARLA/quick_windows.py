"""Review visible lane markings around failure times, separately from training labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json

from PIL import Image, ImageDraw, ImageFont
from quick_pool import sha, read_csv, pool, rgb_bytes
from quick_review import QC, send_review, window_assignments, save_csv
from audit_quick_labels import require

PROMPT="""You are labeling the visual evidence in simulated RGB video, not deciding how to drive.
The three panels are earlier, central and later frames, top to bottom. Evaluate only visible evidence.
For each panel, inspect the lane spanning the lower center. Counting ONLY painted boundaries
(dashed or solid), can you see both sides, just the left paint, just the right, neither, or uncertain?
Curbs, barriers, shadows and road edges are not paint. If at an intersection without a defined
lane mark uncertain. Separately, label the right edge of the ROAD surface in the central frame.
Report the broad visible change of the background (similar, changed or uncertain).
Only return JSON {"paint":["left","left","left"],"central_right_edge":"curb",
"background":"similar","evidence":"brief visible cues; no advice or inferred causes"}.
Use only both,left,right,neither,uncertain for paint and curb,paint,barrier,other,uncertain for edge."""


def parse(raw):
    o=json.loads(raw[raw.index("{"):raw.rindex("}")+1])
    require(isinstance(o["paint"],list) and len(o["paint"])==3 and all(
        x in ("both","left","right","neither","uncertain") for x in o["paint"]),"boundary")
    require(o["central_right_edge"] in ("curb","paint","barrier","other","uncertain")
            and o["background"] in ("similar","changed","uncertain")
            and isinstance(o["evidence"],str) and o["evidence"].strip(),"context")
    return o


def review_windows(offline=False,workers=2):
    rows=pool()
    records=read_csv(QC/"evidence.csv")
    folder=QC/"windows"
    folder.mkdir(exist_ok=True)

    def task(assignment):
        w,i,delta=assignment
        r=rows[i]
        sheet=Image.new("RGB",(640,1506),(22,22,22))
        pen=ImageDraw.Draw(sheet)
        font=ImageFont.truetype("arial.ttf",17)
        ids=[]
        for k,j in enumerate((i-20,i,i+20)):
            src=rows[j]
            require(src["run_id"]==r["run_id"] and records[j]["sample_id"]==src["sample_id"]
                    and int(w["camera_start_frame"])<=int(src["frame"])<=int(w["camera_end_frame"]),"window")
            data=rgb_bytes(src)
            require(sha(data)==records[j]["sha256"],"image signature")
            pen.text((6,k*502+1),("Earlier","Central","Later")[k],fill="white",font=font)
            sheet.paste(Image.open(BytesIO(data)).convert("RGB"),(0,k*502+22))
            ids.append(src["sample_id"])
        buf=BytesIO()
        sheet.save(buf,format="JPEG",quality=95,subsampling=0)
        o,sig=send_review(buf.getvalue(),PROMPT,ids,folder,offline,parse)
        return dict(run_id=r["run_id"],map=r["map"],partition="train",state=w["state"],reason=w["reason"],
                    center_requested=w["center_camera_frame"],rgb_frame=r["frame"],delta_frames=delta,
                    telemetry_frame=r["telemetry_frame"],speed_kmh=r["speed_kmh"],
                    before=ids[0],sample_id=ids[1],after=ids[2],paint_before=o["paint"][0],paint_center=o["paint"][1],
                    paint_after=o["paint"][2],right_edge=o["central_right_edge"],background=o["background"],
                    visual_evidence=o["evidence"],sheet=sig,human_verified="false",use_for_control="false")

    with ThreadPoolExecutor(workers) as executor:
        output=list(executor.map(task,window_assignments(rows)))
    save_csv(QC/"window_context.csv",output)
    print("Reviewed windows",len(output),flush=True)
    return output


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--offline",action="store_true")
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    review_windows(args.offline,args.workers)
