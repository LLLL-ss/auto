import numpy as np
import pytest
import torch
from PIL import Image

from tools.train_rural_segformer import RoadMaskDataset


class EchoProcessor:
    def __call__(self, images, segmentation_maps, return_tensors):
        pixels = np.asarray(images).copy()
        labels = np.asarray(segmentation_maps).copy()
        return {"pixel_values": torch.from_numpy(pixels).permute(2, 0, 1)[None].float(),
                "labels": torch.from_numpy(labels.astype(np.int64))[None]}


def write_pair(root, mask_values, image_size=(8, 6), mask_size=None):
    images, masks = root / "images", root / "masks"
    images.mkdir(parents=True); masks.mkdir()
    Image.new("RGB", image_size, (20, 30, 40)).save(images / "frame.jpg")
    Image.fromarray(np.asarray(mask_values, dtype=np.uint8).reshape(mask_size or image_size[::-1])).save(
        masks / "frame.png")


def test_rural_dataset_reads_binary_mask_with_ignore_label(tmp_path):
    values = [0, 1, 255] * 16
    write_pair(tmp_path, values)
    dataset = RoadMaskDataset(tmp_path, EchoProcessor())
    pixels, labels = dataset[0]
    assert pixels.shape == (3, 6, 8)
    assert set(torch.unique(labels).tolist()) == {0, 1, 255}


def test_rural_dataset_rejects_undefined_mask_values(tmp_path):
    write_pair(tmp_path, [0, 1, 2] * 16)
    with pytest.raises(ValueError, match="掩膜只允许"):
        RoadMaskDataset(tmp_path, EchoProcessor())


def test_rural_dataset_rejects_image_mask_size_mismatch(tmp_path):
    write_pair(tmp_path, [0, 1] * 18, mask_size=(6, 6))
    with pytest.raises(ValueError, match="尺寸不同"):
        RoadMaskDataset(tmp_path, EchoProcessor())


def test_rural_dataset_rejects_unlabeled_training_images(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir(parents=True); masks.mkdir()
    Image.new("RGB", (8, 6)).save(images / "unlabeled.jpg")
    with pytest.raises(ValueError, match="缺少掩膜"):
        RoadMaskDataset(tmp_path, EchoProcessor())
