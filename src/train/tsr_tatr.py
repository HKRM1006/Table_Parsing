"""TATR-TSR fine-tuning (S2: E_clean / E_lines / E_comb and S3: span-weighted sampling)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from src.config import EvalConfig
from src.preprocessing.augmentation import Preset, augment
from src.preprocessing.pubtables import (
    StructureSample,
    load_structure_sample,
    parse_voc,
)

from .common import seed_everything, write_run_meta

MICRO_BATCH = 8
ACCUMULATION_STEPS = 2
EFFECTIVE_BATCH = MICRO_BATCH * ACCUMULATION_STEPS


@dataclass(frozen=True)
class TrainingExample:
    index: int
    sample: StructureSample
    provenance: dict


def weights_for_spans(root: Path, sample_ids: Sequence[str], weight: int) -> list[int]:
    """Assign higher sampling weight to tables containing spanning cells (S3)."""
    if weight < 1:
        raise ValueError("Span weight must be a positive integer")
    labels = root / "Structure_Annotations_Train"
    return [
        (
            weight
            if any(
                annotation.label == "table spanning cell"
                for annotation in parse_voc(labels / f"{sample_id}.xml")[1]
            )
            else 1
        )
        for sample_id in sample_ids
    ]


def epoch_order(
    size: int, seed: int, weights: Sequence[int] | None = None
) -> list[int]:
    if size < 1:
        raise ValueError("Training sample size must be positive")
    generator = torch.Generator().manual_seed(seed)
    if weights is None:
        return torch.randperm(size, generator=generator).tolist()
    if len(weights) != size or any(weight < 1 for weight in weights):
        raise ValueError("Weights must cover the full training sample")
    return torch.multinomial(
        torch.tensor(weights, dtype=torch.double),
        size,
        replacement=True,
        generator=generator,
    ).tolist()


class StructureTrainDataset:
    """Share the same manifest prefix and order across TSR training arms."""

    def __init__(
        self,
        root: Path,
        sample_ids: Sequence[str],
        preset: Preset,
        seed: int,
        *,
        span_weight: int = 1,
    ) -> None:
        if not sample_ids:
            raise ValueError("Training manifest must not be empty")
        if span_weight < 1:
            raise ValueError("Span weight must be positive")
        self.ids = list(sample_ids)
        self.root = root
        self.preset = preset
        self.seed = seed
        self.epoch = 0
        self.sampling_weights = (
            weights_for_spans(root, self.ids, span_weight) if span_weight > 1 else None
        )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> TrainingExample:
        sample_id = self.ids[index]
        sample = load_structure_sample(
            self.root / "Structure_Images_Train" / f"{sample_id}.jpg",
            self.root / "Structure_Annotations_Train" / f"{sample_id}.xml",
            self.root / "Structure_Words" / f"{sample_id}_words.json",
        )
        transformed, provenance = augment(
            sample, sample_id, self.preset, self.epoch, self.seed
        )
        return TrainingExample(index, transformed, provenance)


def coco_target(
    sample: StructureSample, image_id: int, labels: Mapping[str, int]
) -> dict:
    """Convert pixel xyxy to the processor's external COCO xywh format."""
    width, height = sample.size
    annotations = []
    for annotation in sample.objects:
        x1, y1, x2, y2 = annotation.bbox
        left, right = max(x1, 0.0), min(x2, width)
        top, bottom = max(y1, 0.0), min(y2, height)
        if left >= right or top >= bottom:
            raise ValueError(f"Invalid target box for image {image_id}: {annotation}")
        annotations.append(
            {
                "category_id": labels[annotation.label],
                "bbox": [left, top, right - left, bottom - top],
                "area": (right - left) * (bottom - top),
                "iscrowd": 0,
            }
        )
    return {"image_id": image_id, "annotations": annotations}


@dataclass(frozen=True)
class TATRCollator:
    processor: Any
    labels: Mapping[str, int]

    def __call__(self, batch: Sequence[TrainingExample]) -> tuple[dict, list[dict]]:
        inputs = self.processor(
            images=[Image.fromarray(item.sample.image) for item in batch],
            annotations=[
                coco_target(item.sample, item.index, self.labels) for item in batch
            ],
            return_tensors="pt",
        )
        return dict(inputs), [item.provenance for item in batch]


def load_checkpoint(
    path: Path | str, device: torch.device, max_size: int | None
) -> tuple[Any, Any]:
    processor = AutoImageProcessor.from_pretrained(str(path), use_fast=False)
    if max_size is not None:
        size = dict(processor.size)
        shortest = int(size.get("shortest_edge") or max_size)
        size["longest_edge"] = max_size
        size["shortest_edge"] = min(shortest, max_size)
        processor.size = size
    model = AutoModelForObjectDetection.from_pretrained(str(path), use_safetensors=True)
    return model.to(device).train(), processor


def adamw(model: torch.nn.Module) -> torch.optim.AdamW:
    backbone, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            target = backbone if name.startswith("model.backbone.") else head
            target.append(parameter)
    if not backbone or not head:
        raise ValueError("Could not identify TATR backbone and transformer parameters")
    return torch.optim.AdamW(
        [{"params": backbone, "lr": 2e-6}, {"params": head, "lr": 2e-5}],
        weight_decay=1e-4,
    )


def epoch_batches(
    dataset: StructureTrainDataset,
    collator: TATRCollator,
    epoch: int,
    *,
    start_step: int = 0,
    workers: int = 2,
) -> DataLoader:
    if len(dataset) % EFFECTIVE_BATCH:
        raise ValueError("Training count must use whole effective batches")
    if not 0 <= start_step <= len(dataset) // EFFECTIVE_BATCH:
        raise ValueError("Invalid starting step")
    dataset.epoch = epoch
    ordered = epoch_order(len(dataset), dataset.seed + epoch, dataset.sampling_weights)
    return DataLoader(
        dataset,
        sampler=ordered[start_step * EFFECTIVE_BATCH :],
        collate_fn=collator,
        batch_size=MICRO_BATCH,
        num_workers=workers,
    )


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Iterator[tuple[dict, list[dict]]],
    device: torch.device,
    use_bfloat16: bool,
) -> tuple[float, list[dict]]:
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    augmented = []
    for _ in range(ACCUMULATION_STEPS):
        inputs, provenance = next(batches)
        augmented.extend(provenance)
        labels = [
            {name: tensor.to(device) for name, tensor in sample.items()}
            for sample in inputs.pop("labels")
        ]
        model_inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16
        ):
            loss = model(**model_inputs, labels=labels).loss / ACCUMULATION_STEPS
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
    optimizer.step()
    return float(total.item()), augmented


def benchmark(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    steps: int,
    use_bfloat16: bool,
) -> dict:
    if steps < 1 or steps * ACCUMULATION_STEPS > len(loader):
        raise ValueError("Benchmark needs enough full training batches")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = monotonic()
    batches = iter(loader)
    for _ in range(steps):
        train_step(model, optimizer, batches, device, use_bfloat16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = monotonic() - start
    return {
        "steps": steps,
        "seconds": seconds,
        "examples": steps * EFFECTIVE_BATCH,
        "examples_per_second": steps * EFFECTIVE_BATCH / seconds,
        "peak_vram_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "precision": "bf16" if use_bfloat16 else "fp32",
    }


def train_tatr(
    cfg: EvalConfig,
    manifest_ids: Sequence[str],
    out_dir: Path,
    *,
    preset: Preset = "orig",
    epochs: int = 3,
    span_weight: int = 1,
    max_size: int | None = None,
    resume_state: Path | None = None,
) -> Path:
    """Fine-tune TATR-TSR (`E_clean`, `E_lines`, `E_comb`, `S3`) with `--resume` and `run_meta.json`."""
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    model, processor = load_checkpoint(cfg.tsr_checkpoint, device, max_size)
    optimizer = adamw(model)
    dataset = StructureTrainDataset(
        cfg.pt1m_root, manifest_ids, preset, cfg.seed, span_weight=span_weight
    )
    collator = TATRCollator(processor, model.config.label2id)
    start_epoch = 0
    if resume_state is not None and resume_state.is_file():
        state = torch.load(resume_state, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    write_run_meta(
        out_dir,
        {
            "task": "train_tsr_tatr",
            "seed": cfg.seed,
            "preset": preset,
            "epochs": epochs,
            "span_weight": span_weight,
            "max_size": max_size,
            "device": str(device),
            "precision": "bf16" if use_bf16 else "fp32",
        },
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, epochs):
        loader = epoch_batches(dataset, collator, epoch)
        steps = len(dataset) // EFFECTIVE_BATCH
        batches = iter(loader)
        for _ in range(steps):
            train_step(model, optimizer, batches, device, use_bf16)
        epoch_dir = out_dir / f"epoch_{epoch + 1}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir, safe_serialization=True)
        processor.save_pretrained(epoch_dir)
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            out_dir / "state.pt",
        )
    return out_dir
