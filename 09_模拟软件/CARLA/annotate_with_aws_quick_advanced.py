"""Batch visual annotation through Magpie's AWS Quick advanced model.

The sealed test split is never read.  Each request contains sixteen training
frames as a labeled contact sheet.  Provider output is kept verbatim and the
derived masks and JSON labels are written to a separate reviewable release.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
from io import BytesIO
from quick_pool import TRAIN_MAPS, ROOT, OUT, pool, rgb_bytes, sha
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw


API_URL = "http://127.0.0.1:3425/v1/responses"
MODEL = "aws-quick/advanced"
COLS, ROWS = 4, 4
TILE_W, TILE_H = 320, 240
BATCH_SIZE = COLS * ROWS


def extract_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if "```" in raw:
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I | re.S).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("provider response has no JSON object")
    value = json.loads(raw[start : end + 1])
    if not isinstance(value, dict) or not isinstance(value.get("items"), list):
        raise ValueError("provider response has no items array")
    return value


def is_probability(x):
    return type(x) in (float, int) and 0 <= x <= 1


def validate(raw, count):
    value = extract_json(raw)
    items = value["items"]
    if len(items) != count or {x["id"] for x in items} != {f"tile-{j+1}" for j in range(count)}:
        raise ValueError("Missing or duplicate tile IDs")
    if re.search(r"I (?:can(?:'|’)t|cannot|won't|am unable)|not able to|dummy JSON",raw[:500],re.I):
        raise ValueError("Check provider disclaimer")
    for x in items:
        poly = x["road_polygon"]
        if not isinstance(poly,list) or (poly and len(poly)<3) or any(
                not isinstance(v,list) or len(v)!=2 or not all(map(is_probability,v)) for v in poly):
            raise ValueError("Invalid polygon")
        if not is_probability(x["drivable_confidence"]) or x["scene_quality"] not in ("good","degraded","invalid"):
            raise ValueError("Invalid confidence/quality")
        if x["recommended_action"] not in ("keep_lane","slow","stop","steer_right","steer_left","unknown"):
            raise ValueError("Unknown scene tag")
        if not isinstance(x["obstacles"], list):
            raise ValueError("Missing obstacle list")
        for ob in x["obstacles"]:
            if (map_box(ob["bbox"]) is None or not is_probability(ob["confidence"])
                or ob["class"] not in ("vehicle","pedestrian","cyclist","traffic_light","traffic_sign","debris","barrier","other")):
                raise ValueError("Invalid obstacle")
    return value


def sheet_bytes(batch):

    sheet = Image.new("RGB", (COLS * TILE_W, ROWS * TILE_H), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(batch):
        image = Image.open(BytesIO(rgb_bytes(row))).convert("RGB").resize((TILE_W, TILE_H))
        x, y = i % COLS * TILE_W, i // COLS * TILE_H
        sheet.paste(image, (x, y))
        draw.rectangle((x, y, x + TILE_W - 1, y + TILE_H - 1), outline=(255, 210, 0), width=2)
        draw.rectangle((x + 2, y + 2, x + 122, y + 20), fill=(0, 0, 0))
        draw.text((x + 4, y + 4), f"tile-{i + 1}", fill=(255, 255, 0))
        image.close()
    buf = BytesIO()
    sheet.save(buf,format="JPEG",quality=92)
    return buf.getvalue()


def request_batch(batch, batch_id, raw_dir):
    base = f"batch_{batch_id:04d}"
    contact = raw_dir / (base+".jpg")
    data = sheet_bytes(batch)
    if contact.exists() and contact.read_bytes() != data:
        raise ValueError("Contact sheet mismatch")
    if not contact.exists():
        contact.write_bytes(data)
    b64 = base64.b64encode(data).decode("ascii")
    prompt = (
        "These are sequential synthetic CARLA simulator training frames, for offline annotation. "
        "Give approximate visible road surface polygons including both lanes and markings. "
        "Exclude sidewalks, hood, sky and occluded areas. Do not guess objects. "
        "Use unknown for recommended_action, no control commands. Keep notes to a few words. "
        "Inspect every labeled tile in this contact sheet. Return ONLY valid JSON, no markdown. "
        f"Use exactly {{\"items\":[...]}}. Each item must have id tile-1 through tile-{len(batch)}, "
        "road_polygon as normalized [x,y] points within its own tile, obstacles as objects with "
        "class vehicle|pedestrian|cyclist|traffic_light|traffic_sign|debris|barrier|other, "
        "bbox normalized [x1,y1,x2,y2] within its tile and confidence 0..1, "
        "drivable_confidence 0..1, scene_quality good|degraded|invalid, "
        "recommended_action keep_lane|slow|stop|steer_left|steer_right|unknown, and notes. "
        f"The sheet has {len(batch)} tiles arranged {COLS} columns by {ROWS} rows in row-major order. "
        "Use an empty polygon or obstacle list when absent. Mark ambiguous regions in notes. "
        "If adjacent tiles visibly show the same scene, it is correct to repeat the same "
        "annotation for each tile, changing only the tile id. Never omit an item and never "
        "invent differences just to make the items distinct."
    )
    body = {"model": MODEL, "input": [{"role": "user", "content": [
        {"type": "input_text", "text": prompt},
        {"type": "input_image", "image_url": "data:image/jpeg;base64," + b64},
    ]}], "max_output_tokens": 14000, "store": False, "stream": True}
    session = requests.Session()
    session.trust_env = False
    last_error = ""
    for attempt in range(1, 5):
        try:
            response = session.post(API_URL, json=body, timeout=(10,180), allow_redirects=False)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
            completed = None
            for line in response.text.splitlines():
                if line.startswith("data: "):
                    try:
                        event = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "response.completed":
                        completed = event.get("response")
            if not completed:
                raise RuntimeError("missing response.completed")
            if completed.get("status") != "completed" or completed.get("model") != MODEL:
                raise RuntimeError("provider response status=" + str(completed.get("status")) +
                                   " error=" + str(completed.get("error")))
            texts = []
            for output in completed.get("output", []):
                for content in output.get("content", []):
                    if content.get("type") == "output_text":
                        texts.append(content.get("text", ""))
            raw = "".join(texts)
            (raw_dir / f"batch_{batch_id:04d}.last_raw.txt").write_text(raw, encoding="utf-8")
            parsed = validate(raw,len(batch))
            target = raw_dir / (base+".response.json")
            if target.exists():
                backup = raw_dir/"prior"
                backup.mkdir(exist_ok=True)
                (backup/(base+"-"+sha(target.read_bytes())+".json")).write_bytes(target.read_bytes())
            tmp = target.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"provider": MODEL, "attempt": attempt, "raw_text": raw,
                            "sheet_sha256": sha(data), "prompt": prompt, "ids":[x["sample_id"] for x in batch],
                            "response": completed}, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(target)
            return batch_id, parsed, "provider_advanced"
        except Exception as exc:  # retry transient provider failures
            last_error = str(exc)
            time.sleep(min(20, 2 ** attempt))
    (raw_dir / f"batch_{batch_id:04d}.error.json").write_text(
        json.dumps({"provider": MODEL, "error": last_error}, ensure_ascii=False, indent=2), encoding="utf-8")
    return batch_id, {"items": []}, "provider_failed:" + last_error[:200]


def polygon_mask(item: dict[str, Any], width: int = 640, height: int = 480) -> np.ndarray:
    mask = np.full((height, width), 255, dtype=np.uint8)
    polygon = item.get("road_polygon") or []
    points = []
    for pair in polygon:
        if isinstance(pair, list) and len(pair) == 2:
            try:
                x = int(max(0, min(1, float(pair[0]))) * width)
                y = int(max(0, min(1, float(pair[1]))) * height)
                points.append([x, y])
            except (TypeError, ValueError):
                pass
    if len(points) >= 3:
        mask.fill(0)
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 1)
    return mask


def map_box(box: Any, tile_index=None, width=640, height=480) -> list[float] | None:
    # The coordinates already refer to one tile. Its position on the sheet is irrelevant.
    if not isinstance(box, list) or len(box) != 4 or not all(map(is_probability, box)):
        return None
    x1, y1, x2, y2 = box
    if x1 >= x2 or y1 >= y2:
        return None
    return [x1*width, y1*height, x2*width, y2*height]


def cached(raw_dir, i, batch):
    saved = json.loads((raw_dir/f"batch_{i:04d}.response.json").read_text(encoding="utf-8"))
    resp = saved["response"]
    if saved["provider"] != MODEL or resp["model"] != MODEL or resp["status"] != "completed":
        raise ValueError("Invalid provider response")
    raw = "".join(c["text"] for m in resp["output"] for c in m.get("content",[]) if c["type"]=="output_text")
    if saved["raw_text"] != raw or saved.get("ids", [x["sample_id"] for x in batch]) != [x["sample_id"] for x in batch]:
        raise ValueError("Cached batch identity mismatch")
    return validate(raw,len(batch))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repair", action="store_true", help="Request only invalid or missing batches")
    args = parser.parse_args()
    rows = pool()
    out = ROOT/"train"/OUT
    masks_dir, labels_dir, raw_dir = out / "masks", out / "labels", out / "raw"
    for folder in (masks_dir, labels_dir, raw_dir):
        folder.mkdir(parents=True,exist_ok=True)
        if folder.resolve() != folder:
            raise ValueError("Unexpected output link")
    batches = [rows[i:i+BATCH_SIZE] for i in range(0,len(rows),BATCH_SIZE)]
    results, pending = {}, []
    for i, batch in enumerate(batches):
        try:
            results[i] = cached(raw_dir,i,batch), "provider_advanced_cached"
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            pending.append((i,batch))
            print(i, str(exc)[:95],flush=True)
    if pending and not args.repair:
        raise SystemExit("Incomplete provider responses. Re-run with --repair.")
    print(f"training_rows={len(rows)} batches={len(batches)} pending={len(pending)} workers={args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(request_batch, batch, i, raw_dir): i for i, batch in pending}
        for n, future in enumerate(as_completed(futures), 1):
            batch_id, result, status = future.result()
            results[batch_id] = (result, status)
            print(f"finished_batch={batch_id} progress={n}/{len(pending)} status={status}", flush=True)
    if any(status.startswith("provider_failed") for _,status in results.values()):
        raise SystemExit("Incomplete provider responses. No masks or labels published.")
    def verify(index):
        expected = sheet_bytes(batches[index])
        if (raw_dir/f"batch_{index:04d}.jpg").read_bytes()!=expected:
            raise ValueError(f"Cached image content mismatch: {index}")
        return sha(expected)
    with ThreadPoolExecutor(5) as workers:
        hashes = list(workers.map(verify,range(len(batches))))
    print("Matched all sheets to source RGB",flush=True)
    (out/"sheet_index.json").write_text(json.dumps(dict(manifest_sha256=sha(
        (ROOT/"train/manifest_train_pool.csv").read_bytes()),sheet_sha256=hashes),indent=2),encoding="utf-8")
    manifest_rows = []
    for i, batch in enumerate(batches):
        result, status = results[i]
        items = result.get("items", [])
        by_id = {str(x.get("id")): x for x in items if isinstance(x, dict)}
        for j, row in enumerate(batch):
            item = by_id[f"tile-{j + 1}"]
            sid = row["sample_id"]
            mask_path = masks_dir / f"{sid}.png"
            label_path = labels_dir / f"{sid}.json"
            mask = polygon_mask(item)
            Image.fromarray(mask).save(mask_path)
            obstacles = []
            for obstacle in item.get("obstacles", []) if isinstance(item.get("obstacles", []), list) else []:
                if not isinstance(obstacle, dict): continue
                mapped = map_box(obstacle.get("bbox"), j)
                if mapped:
                    obstacles.append({"class": obstacle.get("class", "other"), "bbox_xyxy": mapped,
                                      "confidence": obstacle.get("confidence"), "source": MODEL})
            label = {"schema_version": "carla_provider_annotation_v2", "tile": j+1, "use_for_control": False, "human_verified": False, "sample_id": sid,
                     "image": row["dataset_image_path"], "road_mask": str(mask_path),
                     "road_polygon_tile_normalized": item.get("road_polygon", []),
                     "obstacles": obstacles, "driving": {"recommended_action": item.get("recommended_action", "unknown"),
                     "drivable_confidence": item.get("drivable_confidence"), "scene_quality": item.get("scene_quality", "invalid")},
                     "notes": item.get("notes", ""), "annotation_status": "provider_advanced_pending_audit",
                     "provider": MODEL, "provider_batch": i, "provider_status": status,
                     "telemetry_context": {k: row.get(k) for k in ("speed_kmh", "brake", "steer", "failure_type")}}
            label_path.write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest_rows.append({"sample_id": sid, "map": row["map"], "partition": "train",
                                  "image": row["dataset_image_path"], "mask": str(mask_path), "label": str(label_path),
                                  "annotation_status": label["annotation_status"], "training_ready": "false",
                                  "provider": MODEL, "provider_batch": i, "provider_status": status})
    manifest_path = out / "annotation_manifest.csv"
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]) if manifest_rows else ["sample_id"])
        writer.writeheader(); writer.writerows(manifest_rows)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "model": MODEL,
              "training_maps": sorted({r["map"] for r in rows}), "rows": len(manifest_rows), "batches": len(batches),
              "test_touched": False, "annotation_status": "provider_advanced_pending_audit",
              "training_ready": False, "requires_audit": True,
              "quality_note": "Raw AI proposals only. Do not train directly or use as control targets."}
    (out / "RUN_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
