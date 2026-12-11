import csv

import numpy as np
import pytest
from PIL import Image

from tools.audit_rural_dataset import audit_dataset
from tools.train_rural_segformer import RoadMaskDataset
from test_rural_training_tools import EchoProcessor


def dataset(root, shared_group=False, same_pixels=False, reviewed=True):
    rows = []
    for i, split in enumerate(["train", "val"]):
        (root/split/"images").mkdir(parents=True)
        (root/split/"masks").mkdir()
        Image.new("RGB", (8, 6), (20 if same_pixels else 20+i, 30, 40)).save(root/split/"images/frame.png")
        Image.fromarray(np.array([0,1,255]*16, np.uint8).reshape(6,8)).save(root/split/"masks/frame.png")
        rows.append({"image":f"{split}/images/frame.png", "mask":f"{split}/masks/frame.png", "split":split,
            "group_id":"same" if shared_group else f"trip{i}", "route_group":f"route{i}",
            "source_video":f"video{i}.mp4", "annotation_status":"reviewed" if reviewed else "pending_review"})
    with (root/"annotation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def test_audit_records_disjoint_sources_and_ignore_pixels(tmp_path):
    dataset(tmp_path)
    report = audit_dataset(tmp_path)
    assert report["counts"] == {"train":1,"val":1}
    assert report["pixel_counts"] == {"background":32,"road":32,"ignore":32}


@pytest.mark.parametrize("option", ["shared_group", "same_pixels"])
def test_audit_blocks_leakage(tmp_path, option):
    dataset(tmp_path, **{option:True})
    with pytest.raises(ValueError, match="数据泄漏"):
        audit_dataset(tmp_path)


def test_audit_blocks_unreviewed_candidates(tmp_path):
    dataset(tmp_path, reviewed=False)
    with pytest.raises(ValueError, match="reviewed"):
        audit_dataset(tmp_path)


def test_palette_mask_uses_class_indices_not_palette_brightness(tmp_path):
    dataset(tmp_path)
    path = tmp_path/"train/masks/frame.png"
    labels = np.array([0,1,255]*16, np.uint8).reshape(6,8)
    palette = Image.fromarray(labels, mode="P")
    palette.putpalette([255,255,255, 127,127,127]+[0,0,0]*254)
    palette.save(path)
    data = RoadMaskDataset(tmp_path/"train", EchoProcessor())
    _, actual = data[0]
    assert set(actual.unique().tolist()) == {0,1,255}
