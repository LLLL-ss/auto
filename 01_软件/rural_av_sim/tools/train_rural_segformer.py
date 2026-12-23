"""Fine-tune SegFormer for binary rural-road segmentation from manually labeled masks."""
from __future__ import annotations

import argparse
import json
import os
import random
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_rural_dataset import audit_dataset
from tools.training_device import training_device

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset

# The inference package is PyTorch-only. Avoid optional TensorFlow imports in
# Transformers, which may be broken or version-incompatible in this project env.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


class RoadMaskDataset(Dataset):
    def __init__(self, root: Path, processor, augment: bool = False):
        self.root, self.processor, self.augment = root, processor, augment
        self.images, self.masks = root / "images", root / "masks"
        if not self.images.is_dir() or not self.masks.is_dir():
            raise FileNotFoundError(f"数据目录需包含 images/ 和 masks/：{root}")
        image_files = [p for p in sorted(self.images.iterdir())
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        image_stems = {p.stem for p in image_files}
        mask_files = {p.stem: p for p in self.masks.glob("*.png")}
        missing = sorted(image_stems - set(mask_files))
        extra = sorted(set(mask_files) - image_stems)
        if missing or extra:
            raise ValueError(f"图像/掩膜必须同名且一一对应；缺少掩膜={missing[:5]}，无图像掩膜={extra[:5]}：{root}")
        self.pairs = [(image, mask_files[image.stem]) for image in image_files]
        if not self.pairs:
            raise ValueError(f"{root} 下没有同名图像/PNG掩膜对")
        for image, mask in self.pairs:
            with Image.open(image) as rgb, Image.open(mask) as label:
                if rgb.size != label.size:
                    raise ValueError(f"图像与掩膜尺寸不同：{image.name}")
                if label.mode not in {"L", "P"}:
                    raise ValueError(f"掩膜必须是 L/P 单通道标签图：{mask}")
                values = set(np.unique(np.asarray(label)).tolist())
                if not values.issubset({0, 1, 255}):
                    raise ValueError(f"掩膜只允许 0=非路面、1=路面、255=忽略，异常值 {values - {0, 1, 255}}：{mask}")
                if values == {255}:
                    raise ValueError(f"掩膜全忽略，不能用于训练：{mask}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask = Image.fromarray(np.asarray(source).copy().astype(np.uint8), mode="L")
        if self.augment:
            if random.random() < .5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(.85, 1.15))
        encoded = self.processor(images=image, segmentation_maps=mask, return_tensors="pt")
        return encoded["pixel_values"][0], encoded["labels"][0].long()


def collate(batch):
    pixels, labels = zip(*batch)
    return torch.stack(pixels), torch.stack(labels)


@torch.inference_mode()
def evaluate(model, loader, device):
    # Keep variable-length indexing and bincount on the host for NPU runs.
    stats_device = "cpu" if device.type == "npu" else device
    confusion = torch.zeros((2, 2), dtype=torch.int64, device=stats_device)
    model.eval()
    for pixels, labels in loader:
        pixels = pixels.to(device)
        logits = model(pixel_values=pixels).logits
        logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        predicted = logits.argmax(1).to(stats_device)
        labels = labels.to(stats_device)
        valid = labels != 255
        ids = labels[valid] * 2 + predicted[valid]
        confusion += torch.bincount(ids, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = confusion.flatten().float().cpu().tolist()
    road_iou = tp / max(tp + fp + fn, 1.0)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    return {"road_iou": road_iou, "road_precision": precision, "road_recall": recall,
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def train(args):
    audit = audit_dataset(args.dataset)
    device = training_device(args.device, getattr(args, "npu_index", 0))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    processor = SegformerImageProcessor.from_pretrained(
        args.base_model, size={"height": args.height, "width": args.width}, do_reduce_labels=False)
    train_set = RoadMaskDataset(args.dataset / "train", processor, augment=True)
    val_set = RoadMaskDataset(args.dataset / "val", processor)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate)
    model = SegformerForSemanticSegmentation.from_pretrained(
        str(args.base_model), num_labels=2,
        id2label={0: "background", 1: "road"}, label2id={"background": 0, "road": 1},
        ignore_mismatched_sizes=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    best_iou = -1.0
    history = []
    args.output.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for pixels, labels in train_loader:
            pixels, labels = pixels.to(device), labels.to(device)
            if not (labels != 255).any():
                raise ValueError("缩放后的训练批次全为忽略标签；请检查掩膜或调整训练分辨率")
            optimizer.zero_grad(set_to_none=True)
            logits = model(pixel_values=pixels).logits
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, labels, ignore_index=255)
            if not torch.isfinite(loss):
                raise ValueError("训练损失非有限值；中止并保留排查记录")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": sum(losses) / max(len(losses), 1), **metrics}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if metrics["road_iou"] > best_iou:
            best_iou = metrics["road_iou"]
            model.save_pretrained(args.output)
            processor.save_pretrained(args.output)
    (args.output / "training_metrics.json").write_text(
        json.dumps({"base_model": str(args.base_model), "train_images": len(train_set),
                    "validation_images": len(val_set), "history": history,
                    "seed": args.seed, "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "dataset_audit": audit, "torch_version": torch.__version__,
                    "head_initialization": "binary classification head reinitialized; encoder/decoder transfer from Cityscapes",
                    "base_config_sha256": hashlib.sha256((args.base_model/'config.json').read_bytes()).hexdigest()},
                   ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="包含 train/{images,masks} 与 val/{images,masks} 的目录")
    parser.add_argument("--base-model", type=Path, default=Path("models/segformer-b0-finetuned-cityscapes-1024-1024"))
    parser.add_argument("--output", type=Path, default=Path("models/segformer-rural-road"))
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "npu"), default="auto")
    parser.add_argument("--npu-index", type=int, default=0, help="使用 --device npu 时选择可见设备编号")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
