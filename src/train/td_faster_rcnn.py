"""Faster R-CNN ResNet50-FPN table detector training (extracted from W07 notebook)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as tf

from src.config import EvalConfig
from src.preprocessing.pubtables import parse_voc

from .common import seed_everything, write_run_meta

FASTER_RCNN_CLASSES = {"table": 1, "table rotated": 2}


class PubTablesDetectionDataset(Dataset):
    """PubTables-1M detection dataset returning `(image_tensor, target_dict)`."""

    def __init__(self, images_dir: Path, annotations_dir: Path) -> None:
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.samples: list[tuple[Path, Path]] = []
        for img_path in sorted(images_dir.glob("*.jpg")):
            xml_path = annotations_dir / f"{img_path.stem}.xml"
            if xml_path.is_file():
                self.samples.append((img_path, xml_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img_path, xml_path = self.samples[index]
        with Image.open(img_path) as src:
            image = tf.to_tensor(src.convert("RGB"))
        _, objects = parse_voc(xml_path)
        boxes: list[list[float]] = []
        labels: list[int] = []
        for obj in objects:
            if obj.label in FASTER_RCNN_CLASSES:
                x1, y1, x2, y2 = obj.bbox
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(FASTER_RCNN_CLASSES[obj.label])
        target = {
            "boxes": (
                torch.tensor(boxes, dtype=torch.float32)
                if boxes
                else torch.zeros((0, 4), dtype=torch.float32)
            ),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([index]),
        }
        return image, target


def build_faster_rcnn_model(
    num_classes: int = 3, *, pretrained: bool = True, fast_heads: bool = True
) -> torch.nn.Module:
    """Build Faster R-CNN ResNet50-FPN with PubTables-1M 3-class head."""
    extra: dict[str, Any] = {}
    if fast_heads:
        extra = {
            "rpn_pre_nms_top_n_train": 1000,
            "rpn_post_nms_top_n_train": 500,
            "rpn_pre_nms_top_n_test": 500,
            "rpn_post_nms_top_n_test": 100,
            "box_batch_size_per_image": 128,
        }
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn(weights=weights, **extra)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _collate(batch: list[Any]) -> tuple[list[Any], list[Any]]:
    return [item[0] for item in batch], [item[1] for item in batch]


def train_faster_rcnn(
    cfg: EvalConfig,
    images_dir: Path,
    annotations_dir: Path,
    out_dir: Path,
    *,
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 0.02,
    resume: Path | None = None,
) -> Path:
    """Fine-tune Faster R-CNN ResNet50-FPN on PubTables-1M detection split."""
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    dataset = PubTablesDetectionDataset(images_dir, annotations_dir)
    if not len(dataset):
        raise ValueError(f"No training images found in {images_dir}")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate
    )
    model = build_faster_rcnn_model(pretrained=resume is None).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        momentum=0.9,
        weight_decay=5e-4,
    )
    start_epoch = 0
    if resume is not None and resume.is_file():
        ckpt = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model", ckpt))
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0))

    write_run_meta(
        out_dir,
        {
            "task": "train_td_faster_rcnn",
            "seed": cfg.seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "device": str(device),
            "resume": str(resume) if resume else None,
        },
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "best_faster_rcnn.pt"
    model.train()
    for epoch in range(start_epoch, epochs):
        for images, targets in loader:
            imgs = [img.to(device) for img in images]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = model(imgs, tgts)
            total_loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            checkpoint_path,
        )
    return checkpoint_path
