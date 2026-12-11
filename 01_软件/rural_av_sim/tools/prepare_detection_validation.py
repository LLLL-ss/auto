"""Download a deterministic, class-stratified subset of labeled COCO2017 val images."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/整体障碍物识别优化_v0.6.0"
OUT = RECORD / "coco2017_val_subset"
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "horse", "sheep", "cow"]


def fetch_json(offset):
    path = OUT / f"metadata_{offset}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    query = urllib.parse.urlencode(dict(dataset="rafaelpadilla/coco2017", config="default", split="val", offset=offset, length=100))
    data = json.loads(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?"+query, timeout=40).read())
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(fetch_json, range(0, 1000, 100)))
    names = pages[0]["features"][2]["type"]["label"]["feature"]["names"]
    rows = sorted((r["row"] for page in pages for r in page["rows"]), key=lambda row:row["image_id"])
    selected, counts, negatives = [], Counter(), 0
    for row in rows:
        labels = set(names[c] for c in row["objects"]["label"])
        wanted = labels.intersection(CLASSES)
        if (wanted and any(counts[name] < 8 for name in wanted)) or (not wanted and negatives < 12):
            selected.append(row)
            counts.update(wanted)
            negatives += int(not wanted)

    def image(row):
        path = OUT / f"{row['image_id']:012d}.jpg"
        if not path.exists():
            data = urllib.request.urlopen(row["image"]["src"], timeout=40).read()
            path.write_bytes(data)
        obj = row["objects"]
        return dict(image=path.name, coco_image_id=row["image_id"],
                    annotations=[dict(cls=names[c], box=[b[0], b[1], b[0]+b[2], b[1]+b[3]], crowd=crowd)
                                 for c,b,crowd in zip(obj["label"],obj["bbox"],obj["iscrowd"])])

    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = list(pool.map(image, selected))
    report = dict(source="COCO2017 val via rafaelpadilla/coco2017; original human annotations",
                  selection="Sorted image_id in first 1000 val rows; take images until >=8 images per target class plus first12 negatives; no image chosen by model output.",
                  target_classes=CLASSES, images_per_class=dict(counts), negative_images=negatives, samples=samples)
    (OUT/"annotations.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(len(samples), "images", dict(counts), "negative", negatives, flush=True)


if __name__ == "__main__":
    main()
