"""Independent RGB evidence for reviewing AWS Quick proposals. No fit or control."""
import os
os.environ["USE_TF"] = os.environ["USE_FLAX"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation
from ultralytics import YOLO
from quick_pool import ROOT, OUT, pool, rgb_bytes, sha

MODELS = ROOT.parents[1] / "01_软件/rural_av_sim/models"
CACHE = ROOT / "train" / OUT / "rgb_review_v1"
BATCH = 12
FILTER = [0, 1, 2, 3, 5, 6, 7, 9, 11, 15, 16, 17, 18, 19]


def decode(row):
    data = rgb_bytes(row)
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.shape != (480, 640, 3):
        raise ValueError(row["sample_id"])
    return im, sha(data)


def segment(model, x, size, flip=False):
    z = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    logits = model(pixel_values=z.flip(-1) if flip else z).logits
    if flip:
        logits = logits.flip(-1)
    # Compress only road probability and top semantic category for box corroboration.
    probs = logits.float().softmax(1)[:, :1]
    road = F.interpolate(probs, (120,160), mode="bilinear", align_corners=False)[:,0]
    return (road*255).round().byte().cpu().numpy(), logits.argmax(1).byte().cpu().numpy()


def detect(model, frames, device, classes=None):
    preds = model.predict(source=frames, imgsz=640, conf=.20, classes=classes, verbose=False,
                          device=device, half=device == 0, save=False, max_det=40)
    return [[[model.names[int(c)], round(float(p),4), *[int(round(v)) for v in xy]]
             for *xy,p,c in result.boxes.data.cpu().tolist()] for result in preds]


@torch.inference_mode()
def main():
    rows = pool()
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print("Reviewing", len(rows), device, flush=True)
    dirs = [MODELS / f"segformer-b{k}-finetuned-cityscapes-1024-1024" for k in (2,0)]
    models = [SegformerForSemanticSegmentation.from_pretrained(str(d),local_files_only=True)
              .eval().to(device=device,dtype=dtype) for d in dirs]
    if any(m.config.id2label[0] != "road" for m in models):
        raise RuntimeError("Unexpected segmentation classes")
    yfiles = [MODELS/"yolo"/p for p in ("yolo26m.pt","hazard_yolo26s_terrabig3ft_20261117.pt")]
    y, h = [YOLO(str(p)) for p in yfiles]
    params = {str(p.relative_to(MODELS)):sha(p.read_bytes()) for p in yfiles+[d/"pytorch_model.bin" for d in dirs]}
    params["train_manifest"] = sha((ROOT/"train/manifest_train_pool.csv").read_bytes())
    params["format"] = "B2_480x640_B0_flip384x512_road_uint8_v1"
    params["batch"] = BATCH
    ref = CACHE/"source.json"
    if ref.exists() and json.loads(ref.read_text()) != params:
        raise ValueError("Stale evidence directory")
    ref.write_text(json.dumps(params,indent=2),encoding="utf-8")
    mean, std = [torch.tensor(v,device=device,dtype=dtype)[None,:,None,None]
                 for v in ((.485,.456,.406),(.229,.224,.225))]
    yd = 0 if device=="cuda" else "cpu"
    start = time.monotonic()
    with ThreadPoolExecutor(5) as workers:
        for k in range(0,len(rows),BATCH):
            dest = CACHE / f"part_{k:05}.npz"
            if dest.exists():
                continue
            batch = rows[k:k+BATCH]
            frames, hashes = zip(*workers.map(decode,batch))
            images = list(frames)
            x = torch.from_numpy(np.stack(frames)).to(device=device,dtype=dtype).permute(0,3,1,2)
            x = (x[:,[2,1,0]] / 255 - mean)/std
            p2, cls = segment(models[0],x,(480,640))
            p0, _ = segment(models[1],x,(384,512),True)
            det = detect(y, images, yd, FILTER)
            hz = detect(h, images, yd)
            small = np.stack([cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(80,60),interpolation=cv2.INTER_AREA) for im in frames])
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(f, ids=[r["sample_id"] for r in batch], hashes=hashes,
                         p2=p2,p0=p0,cls=cls,small=small, boxes=json.dumps([u+v for u,v in zip(det,hz)]))
            dest.with_suffix(".tmp").replace(dest)
            if k%240==0 or k+BATCH>=len(rows):
                print(k+len(batch),round(time.monotonic()-start,1),flush=True)


if __name__ == "__main__":
    main()
