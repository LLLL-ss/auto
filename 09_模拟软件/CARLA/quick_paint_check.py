"""Independent close look at lane paint at each training incident."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import sys

from PIL import Image
from quick_pool import pool,rgb_bytes,read_csv,sha
from quick_review import QC,send_review,save_csv,window_assignments
from audit_quick_labels import require

INSTRUCTION="""Annotate this roadway close-up. Trace the lane containing the bottom center.
Look for white or yellow paint on its immediate left and right. Dashed stripes and continuous
paint both count. A raised sidewalk, a wall, a rail and the edge of asphalt do NOT count.
Separately inspect the far right edge of all paved lanes. Where a white line has more asphalt
beyond it before a sidewalk or wall, distinguish that line from the actual curb or barrier.
Output only JSON {"left":"white_dashes","right":"none","outer_edge":"curb",
"evidence":"brief visual evidence"}. For left/right choose white_dashes,white_solid,
yellow_dashes,yellow_solid,none,uncertain. For outer_edge choose curb,barrier,paint,other,uncertain."""


def parse(s):
    obj=json.loads(s[s.index("{"):s.rindex("}")+1])
    for key in ("left","right"):
        require(obj[key] in ("white_dashes","white_solid","yellow_dashes","yellow_solid","none","uncertain"),key)
    require(obj["outer_edge"] in ("curb","barrier","paint","other","uncertain") and
            isinstance(obj["evidence"],str) and obj["evidence"].strip(),"edge")
    return obj


def verify_paint(offline=True):
    rows=pool()
    records=read_csv(QC/"evidence.csv")
    folder=QC/"window_confirm"
    folder.mkdir(exist_ok=True)

    def task(win):
        _,i,_=win
        sid=rows[i]["sample_id"]
        data=rgb_bytes(rows[i])
        require(sha(data)==records[i]["sha256"] and records[i]["sample_id"]==sid,"identity")
        crop=Image.open(BytesIO(data)).convert("RGB").crop((0,182,640,444)).resize((1280,524))
        buf=BytesIO()
        crop.save(buf,format="JPEG",quality=96,subsampling=0)
        info,key=send_review(buf.getvalue(),INSTRUCTION,[sid],folder,offline,parse)
        a,b=info["left"],info["right"]
        paint="uncertain" if "uncertain" in (a,b) else {
            (True,True):"both",(True,False):"left",(False,True):"right",(False,False):"neither"}[a!="none",b!="none"]
        return dict(sample_id=sid,zoom_paint=paint,zoom_left=a,zoom_right=b,
                    zoom_outer_edge=info["outer_edge"],zoom_evidence=info["evidence"],zoom_sheet=key)

    with ThreadPoolExecutor(4) as executor:
        results=list(executor.map(task,window_assignments(rows)))
    save_csv(QC/"window_close.csv",results)
    print("Close checks",len(results),flush=True)
    return {entry["sample_id"]:entry for entry in results}


if __name__=="__main__":
    verify_paint("--online" not in sys.argv)
