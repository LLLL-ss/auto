"""Create an auditable AWS Quick advanced road-mask candidate set for real rural RGB.

The result is explicitly AI-reviewed and is kept outside the human-truth training
dataset. It never reads CARLA's sealed test split and never emits control labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quick_review import send_review
from annotate_with_aws_quick_advanced import MODEL, polygon_mask

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "02_原始数据" / "乡村道路标注候选_v0.8.0"
OUT = SOURCE / "advanced_road_v1"
IMAGES = SOURCE / "images"
BATCH = 4

PROMPT = """Offline road-surface annotation of four separate real dashcam frames.
Each tile is one 1280x720 image. Mark only visible paved or concrete road surface
that a vehicle could occupy, including painted lane markings. Exclude sidewalk,
curb, drainage channel, shoulder outside the drivable surface, vegetation, rock,
wall, guardrail, windshield/hood, dashboard and all ADAS/OSD text. A speed bump
painted across the lane stays inside the road polygon. At a junction, include the
visible paved intersection only when it is clearly road. Do not infer hidden road
behind a vehicle or vegetation. Return one item per tile and ONLY JSON.
Schema: {"items":[{"id":1,"road_polygon":[[x,y],...],"drivable_confidence":0.0,
"scene_quality":"good|degraded|invalid","layout":"straight|curve|junction|other",
"notes":"short evidence"}]}. Coordinates are normalized to that tile from 0 to 1.
Use an empty polygon only when no road can be identified. Never return markdown or
control advice."""


def sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def parse(raw: str, count: int):
    raw = raw[raw.find("{"): raw.rfind("}") + 1]
    obj = json.loads(raw)
    items = obj.get("items")
    if not isinstance(items, list) or len(items) != count:
        raise ValueError("incomplete items")
    if sorted(x.get("id") for x in items) != list(range(1, count + 1)):
        raise ValueError("bad tile IDs")
    items.sort(key=lambda x: x["id"])
    for x in items:
        poly = x.get("road_polygon")
        if not isinstance(poly, list) or (poly and len(poly) < 3):
            raise ValueError("bad polygon")
        if any(not isinstance(p, list) or len(p) != 2 or
               any(type(v) not in (int, float) or not 0 <= v <= 1 for v in p)
               for p in poly):
            raise ValueError("bad point")
        if type(x.get("drivable_confidence")) not in (int, float) or not 0 <= x["drivable_confidence"] <= 1:
            raise ValueError("bad confidence")
        if x.get("scene_quality") not in {"good", "degraded", "invalid"}:
            raise ValueError("bad quality")
        # Keep provider's scene word for audit. It is descriptive metadata and
        # never a control or training target, so do not discard a valid tile
        # because the model used a synonymous layout word.
        if not isinstance(x.get("layout"), str) or not x["layout"].strip():
            raise ValueError("bad layout")
        if not isinstance(x.get("notes"), str) or not x["notes"].strip():
            raise ValueError("missing notes")
    return items


def rows():
    with (SOURCE / "annotation_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def image_data(row):
    path = SOURCE / row["image"]
    data = path.read_bytes()
    im = Image.open(BytesIO(data)).convert("RGB")
    if im.size != (1280, 720):
        raise ValueError(f"unexpected image size {path.name} {im.size}")
    return data, im


def sheet(batch):
    out = Image.new("RGB", (1280, 720), (15, 15, 15))
    pen = ImageDraw.Draw(out)
    font = ImageFont.truetype("arial.ttf", 22)
    for i, row in enumerate(batch):
        data, im = image_data(row)
        x, y = (i % 2) * 640, (i // 2) * 360
        im = im.resize((640, 360), Image.Resampling.LANCZOS)
        out.paste(im, (x, y))
        pen.rectangle((x, y, x + 639, y + 359), outline=(255, 200, 0), width=2)
        pen.rectangle((x + 4, y + 4, x + 148, y + 32), fill=(0, 0, 0))
        pen.text((x + 8, y + 7), f"tile-{i + 1}", fill=(255, 240, 0), font=font)
    buf = BytesIO()
    out.save(buf, format="JPEG", quality=94, subsampling=0)
    return buf.getvalue()


def work_one(batch, index, offline=False):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(exist_ok=True)
    data = sheet(batch)
    prompt = PROMPT + f"\nThis sheet has {len(batch)} tiles in row-major order."
    ids = [r["image"] for r in batch]
    # send_review provides content-addressed caching and verifies model identity.
    try:
        items, key = send_review(data, prompt, ids, OUT / "raw", offline,
                                 lambda raw: parse(raw, len(batch)))
    except Exception:
        # A provider response can occasionally be empty for a multi-tile sheet.
        # Retry the same source images individually, preserving traceability.
        if len(batch) == 1:
            raise
        items = []
        keys = []
        for row in batch:
            one_data = image_data(row)[0]
            one_prompt = PROMPT + "\nThis sheet has 1 tile."
            one, one_key = send_review(one_data, one_prompt, [row["image"]], OUT / "raw", offline,
                                       lambda raw: parse(raw, 1))
            items.extend(one)
            keys.append(one_key)
        key = "fallback:" + ",".join(keys)
    return index, items, key, data


def write_outputs(all_rows, results):
    (OUT / "images").mkdir(exist_ok=True)
    (OUT / "masks").mkdir(exist_ok=True)
    (OUT / "labels").mkdir(exist_ok=True)
    manifest = []
    reports = []
    for index, batch in enumerate([all_rows[i:i + BATCH] for i in range(0, len(all_rows), BATCH)]):
        items, key, data = results[index][0], results[index][1], results[index][2]
        for j, (row, item) in enumerate(zip(batch, items, strict=True)):
            source = SOURCE / row["image"]
            sid = Path(row["image"]).stem
            raw = source.read_bytes()
            (OUT / "images" / (sid + ".jpg")).write_bytes(raw)
            mask = polygon_mask(item, 1280, 720)
            mask_bytes = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
            (OUT / "masks" / (sid + ".png")).write_bytes(mask_bytes)
            label = dict(schema="rural_road_ai_review_v1", sample_id=sid, image=f"images/{sid}.jpg",
                         mask=f"masks/{sid}.png", image_sha256=sha(raw), mask_sha256=sha(mask_bytes),
                         source_manifest=row["image"], source_video=row["source_video"],
                         frame=row["frame"], route_group=row["route_group"],
                         provider=MODEL, provider_sheet=key, provider_tile=j + 1,
                         road_polygon=item["road_polygon"],
                         drivable_confidence=item["drivable_confidence"],
                         scene_quality=item["scene_quality"], layout=item["layout"], notes=item["notes"],
                         annotation_status="ai_visual_checked", human_verified=False,
                         training_ready=False, use_for_control=False)
            (OUT / "labels" / (sid + ".json")).write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
            ratio=float((mask == 1).mean())
            manifest.append(dict(sample_id=sid, image=f"images/{sid}.jpg", mask=f"masks/{sid}.png",
                                 label=f"labels/{sid}.json", source_video=row["source_video"], frame=row["frame"],
                                 group_id=row["group_id"], route_group=row["route_group"],
                                 provider=MODEL, annotation_status="ai_visual_checked", human_verified="false",
                                 training_ready="false", use_for_control="false", road_ratio=f"{ratio:.6f}"))
            reports.append(dict(sample_id=sid, source=row["image"], sheet=key, tile=j + 1,
                                road_ratio=ratio, quality=item["scene_quality"], layout=item["layout"]))
    fields=list(manifest[0])
    with (OUT / "annotation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(manifest)
    (OUT / "review_summary.json").write_text(json.dumps(dict(model=MODEL, rows=len(manifest),
        batches=len(results), quality={q:sum(r["quality"] == q for r in reports) for q in {r["quality"] for r in reports}},
        training_ready=False, human_verified=0, note="AI visual review only; road masks are not human truth."),
        ensure_ascii=False, indent=2), encoding="utf-8")


def main(offline=False, workers=4):
    all_rows = rows()
    if len(all_rows) != 156:
        raise ValueError(f"unexpected source row count {len(all_rows)}")
    batches=[all_rows[i:i+BATCH] for i in range(0, len(all_rows), BATCH)]
    results={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(work_one,b,i,offline):i for i,b in enumerate(batches)}
        for n,f in enumerate(as_completed(jobs),1):
            i,items,key,data=f.result(); results[i]=(items,key,data)
            print(f"advanced road batch {i+1}/{len(batches)} ({n}/{len(jobs)})", flush=True)
    if set(results) != set(range(len(batches))):
        raise RuntimeError("incomplete provider batches")
    write_outputs(all_rows, results)
    print(json.dumps(json.loads((OUT / "review_summary.json").read_text(encoding="utf8")), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--offline",action="store_true"); p.add_argument("--workers",type=int,default=4)
    a=p.parse_args(); main(a.offline,a.workers)
