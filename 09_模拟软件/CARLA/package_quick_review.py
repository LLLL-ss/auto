"""Build the self-contained preview and verify the distributable weak road archive."""
from collections import Counter
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from finalize_quick_review import DEST, A, QC, read_csv, sha, require
from check_weak_road import validate_release

HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CARLA 道路标注复核</title>
<style>
*{box-sizing:border-box}body{background:#0e1821;color:#ebf1f7;margin:auto;padding:28px 3%;font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1480px}
small,.sub{color:#b1c6d5}header,.line,nav{display:flex;gap:13px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:clamp(24px,3vw,36px);margin:0}h2{font-size:18px}a{color:#8ce3d0}header small{letter-spacing:2px;color:#80deca}nav{margin:24px 0}
button,select{cursor:pointer;color:#deedf8;background:#1c3042;border:1px solid #38546a;border-radius:8px;padding:9px 14px;font:inherit}
button:hover,select:hover{border-color:#82e4d8}button:disabled{opacity:.4}input{accent-color:#79dfc4;flex:1;min-width:120px}
figure{margin:0;flex:1;min-width:min(420px,100%)}figure img{display:block;width:100%;height:auto;border-radius:10px}figcaption{margin-bottom:7px;color:#cedde8}
#status{color:#95e5cf;margin-left:auto}#info{overflow-wrap:anywhere}i{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 5px 0 12px}
footer{border-top:1px solid #304255;margin-top:25px;padding-top:16px;font-size:14px;color:#b1c6d5}
</style><header><div><small>CARLA · RGB / 01—04</small><h1>道路标注复核</h1></div><a href="README.md">数据说明</a></header>
<p class="sub">AWS Quick advanced 与本地视觉模型联合筛选。仅供离线道路分割研究，未经过人工真值验证。</p>
<nav><select id="town" aria-label="地图"><option value="">全部地图</option></select>
<select id="filter" aria-label="条件"><option value="">全部入选画面</option><option value="box">有目标框</option><option value="problem">采集异常</option>
<option value="window">问题窗口代表帧</option><option value="train">辅助训练</option><option value="val">内部验证</option></select>
<span id="status" aria-live="polite"></span></nav>
<div id="panel">
<div class="line"><figure><figcaption>相机原图</figcaption><img id="orig" width="640" height="480" alt="原图"></figure>
<figure><figcaption>复核结果<i style="background:#54d975"></i>道路<i style="background:#ffb400"></i>忽略<i style="background:cyan"></i>目标</figcaption>
<img id="mask" width="640" height="480" alt="标注叠图"></figure></div>
<nav><button id="prev">上一张</button><input id="index" type="range" min="0" step="1" aria-label="帧序号"><button id="next">下一张</button></nav>
<div id="info"></div></div>
<footer>目录内的 0 / 1 / 255 单通道 PNG 才是分割标签。画面中的目标框只记录确认看见的目标，未画框的区域可能仍有物体。
<a href="problem_windows.csv">查看全部问题窗口</a> · <a href="positive_boxes.jpg">查看目标图集</a> · <a href="frame_decisions.csv">查看全量去留</a></footer>
<script>
const rows=DATA_JSON,el=s=>document.getElementById(s),town=el("town"),filter=el("filter"),slider=el("index")
let list=[],i=0
for(const m of [...new Set(rows.map(r=>r.town))].sort())town.add(new Option(m,m))
function show(n){
 i=Math.max(0,Math.min(list.length-1,n))
 el("panel").hidden=!list.length
 el("status").textContent=list.length?(i+1)+" / "+list.length:"当前组合没有入选帧"
 if(!list.length)return
 const r=list[i]
 slider.max=list.length-1
 slider.value=i
 el("orig").src=r.image
 el("mask").src=r.overlay
 el("prev").disabled=!i
 el("next").disabled=i+1===list.length
 el("info").textContent=r.caption
}
function update(){
 list=rows.filter(r=>(!town.value||r.town===town.value)&&(!filter.value||r.tags.includes(filter.value)))
 show(0)
}
town.onchange=filter.onchange=update
slider.oninput=()=>show(Number(slider.value))
el("prev").onclick=()=>show(i-1)
el("next").onclick=()=>show(i+1)
document.addEventListener("keydown",e=>{
 if(["SELECT","INPUT"].includes(e.target.tagName))return
 if(e.key==="ArrowRight")show(i+1)
 if(e.key==="ArrowLeft")show(i-1)
})
update()
</script></html>"""


def preview():
    manifest=read_csv(DEST/"annotation_manifest.csv")
    windows={r["sample_id"] for r in read_csv(DEST/"problem_windows.csv")}
    folder=DEST/"preview"
    folder.mkdir(exist_ok=True)
    show=[]
    names={"pedestrian":"行人","vehicle":"车辆","traffic_sign":"交通标志","traffic_light":"信号灯"}
    for n,r in enumerate(manifest):
        ob=json.loads((DEST/r["label"]).read_bytes())
        rgb=cv2.imdecode(np.frombuffer((DEST/r["image"]).read_bytes(),np.uint8),1)
        mask=cv2.imdecode(np.frombuffer((DEST/r["mask"]).read_bytes(),np.uint8),0)
        for val,tint,alpha in [(1,(52,226,75),.41),(255,(0,165,255),.38)]:
            layer=cv2.addWeighted(rgb,1-alpha,np.full_like(rgb,tint),alpha,0)
            cv2.copyTo(layer,cv2.compare(mask,val,cv2.CMP_EQ),rgb)
        for box in ob["objects"]:
            x,y,a,b=box["xyxy"]
            cv2.rectangle(rgb,(x,y),(a,b),(255,255,0),1)
        dest=folder/f"{n:03}.jpg"
        dest.write_bytes(cv2.imencode(".jpg",rgb,[cv2.IMWRITE_JPEG_QUALITY,94])[1].tobytes())
        tags=[r["weak_split"]]
        captions=[r["map"],"辅助训练" if tags[0]=="train" else "内部验证","原图帧号 "+ob["telemetry_context_only"]["frame"]]
        if ob["objects"]:
            tags.append("box")
            captions.extend(names.get(k,k)+" × "+str(v) for k,v in Counter(o["category"] for o in ob["objects"]).items())
        if r["pool_status"]=="problem_review":
            tags.append("problem")
            captions.append("静止采集" if r["issue"]=="stationary_capture" else "采集有跳帧")
        if r["sample_id"] in windows:
            tags.append("window")
            captions.append("问题窗口")
        captions.extend(["忽略 "+format(ob["ignore_fraction"],".1%"),r["sample_id"]])
        show.append(dict(town=r["map"],tags=tags,caption="  ·  ".join(captions),image=r["image"],
                         overlay=dest.relative_to(DEST).as_posix()))
    show.sort(key=lambda item:("box" not in item["tags"],"window" not in item["tags"]))
    (DEST/"index.html").write_text(HTML.replace("DATA_JSON",json.dumps(show,ensure_ascii=False)),encoding="utf8")
    shutil.copyfile(QC/"positive_boxes.jpg",DEST/"positive_boxes.jpg")


def package():
    validate_release(DEST)
    preview()
    shutil.copyfile(Path(__file__).with_name("check_weak_road.py"),DEST/"check_weak_road.py")
    files=sorted(p for p in DEST.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    require((DEST/"README.md") in files,"missing documentation")
    (DEST/"SHA256SUMS").write_text("".join(sha(p.read_bytes())+"  "+p.relative_to(DEST).as_posix()+"\n"
                                         for p in files),encoding="utf8")
    validate_release(DEST)
    files.append(DEST/"SHA256SUMS")
    out=A/"weak_road_v1.zip"
    temp=out.with_suffix(".partial")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:
            z.write(p,p.relative_to(A).as_posix())
    with ZipFile(temp) as z:
        require(len(z.namelist())==len(files),"archive size")
        for p in files:
            require(z.read(p.relative_to(A).as_posix())==p.read_bytes(),p.name)
    temp.replace(out)
    digest=sha(out.read_bytes())
    out.with_suffix(".zip.sha256").write_text(digest+"  "+out.name+"\n",encoding="utf8")
    print("Archive",out.name,len(files),out.stat().st_size,digest)


if __name__=="__main__":
    package()
