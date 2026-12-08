"""Table Detection (TD) model wrappers: YOLO, TATR-det, and Faster R-CNN.

All detectors expose a unified inference interface:
    `predict(image: np.ndarray) -> list[Box]`
    `predict_batch(images: list[np.ndarray]) -> list[list[Box]]`
returning `xyxy` pixel boxes with `frame="page"`.
"""

from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
from filelock import FileLock
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from ultralytics import YOLO

from src.config.types import Box

TD_LABEL_NAMES = {0: "table", 1: "table rotated"}
FASTER_RCNN_LABEL_NAMES = {1: "table", 2: "table rotated"}


class _AtomicImageCache:
    """Atomic JSON cache keyed by input pixels and inference settings."""

    def __init__(
        self, root: Path, settings: dict[str, Any], frame: str = "page"
    ) -> None:
        self.root = root
        self.frame = frame
        self.settings = json.dumps(
            {**settings, "frame": frame},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()

    def key(self, images: Sequence[np.ndarray]) -> str:
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(self.settings + b"\0")
        for image in images:
            digest.update(json.dumps([image.dtype.str, image.shape]).encode() + b"\0")
            digest.update(np.ascontiguousarray(image).tobytes())
        return digest.hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any:
        try:
            payload = json.loads(self._path(key).read_bytes())
        except FileNotFoundError:
            return None
        return payload["records"]

    def put(self, key: str, value: list) -> list:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            previous = self.get(key)
            if previous is not None:
                return previous
            encoded = json.dumps(
                {"frame": self.frame, "records": value},
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
            return value


class TDModel(ABC):
    """Unified table detection inference interface."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> list[Box]:
        """Detect tables in a single RGB page image (`frame='page'`)."""

    def predict_batch(
        self, images: list[np.ndarray], *, imgsz: int | None = None
    ) -> list[list[Box]]:
        """Detect tables in a batch of RGB page images."""
        del imgsz
        return [self.predict(image) for image in images]


class YOLOTableDetector(TDModel):
    """Ultralytics YOLO26n table detector wrapper with optional raw prediction cache."""

    def __init__(
        self,
        weights: Path,
        device: str = "cpu",
        conf: float = 0.5,
        iou: float = 0.5,
        imgsz: int = 640,
        raw_cache_root: Path | None = None,
    ) -> None:
        self.weights = Path(weights)
        self.model: Any = None
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.raw_cache_root = raw_cache_root
        self.caches: dict[int, _AtomicImageCache] = {}
        self.cache_meta: dict[str, Any] = {
            "model": "yolo",
            "weights": str(self.weights),
            "device": device,
            "conf": conf,
            "iou": iou,
        }
        if raw_cache_root is None:
            self._load()

    def _load(self) -> None:
        self.model = YOLO(self.weights)

    def predict(self, image: np.ndarray) -> list[Box]:
        return self.predict_batch([image])[0]

    def predict_batch(
        self, images: list[np.ndarray], *, imgsz: int | None = None
    ) -> list[list[Box]]:
        if not images:
            return []
        size = self.imgsz if imgsz is None else imgsz
        if self.raw_cache_root is None:
            return self._predict(images, size)
        if size not in self.caches:
            self.caches[size] = _AtomicImageCache(
                self.raw_cache_root, {**self.cache_meta, "imgsz": size}, "page"
            )
        cache = self.caches[size]
        key = cache.key(images)
        raw = cache.get(key)
        if raw is None:
            preds = self._predict(images, size)
            raw = cache.put(
                key,
                [
                    [
                        {"bbox": b.bbox, "score": b.score, "label": b.class_id}
                        for b in page
                    ]
                    for page in preds
                ],
            )
        return [
            [
                Box(
                    bbox=item["bbox"],
                    score=item["score"],
                    class_id=int(item["label"]),
                    label=TD_LABEL_NAMES.get(int(item["label"]), "table"),
                    frame="page",
                )
                for item in page
            ]
            for page in raw
        ]

    def _predict(self, images: list[np.ndarray], imgsz: int) -> list[list[Box]]:
        if self.model is None:
            self._load()
        results = self.model.predict(
            [Image.fromarray(image) for image in images],
            conf=self.conf,
            iou=self.iou,
            imgsz=imgsz,
            device=self.device,
            verbose=False,
        )
        output: list[list[Box]] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                output.append([])
                continue
            output.append(
                [
                    Box(
                        bbox=bbox,
                        score=float(score),
                        class_id=int(cls_id),
                        label=TD_LABEL_NAMES.get(int(cls_id), "table"),
                        frame="page",
                    )
                    for bbox, score, cls_id in zip(
                        boxes.xyxy.tolist(),
                        boxes.conf.tolist(),
                        boxes.cls.tolist(),
                        strict=True,
                    )
                ]
            )
        return output


class TATRDetector(TDModel):
    """Hugging Face Table Transformer Detection wrapper (`microsoft/table-transformer-detection`)."""

    DEFAULT_MODEL_ID = "microsoft/table-transformer-detection"

    def __init__(
        self,
        checkpoint: Path | str = DEFAULT_MODEL_ID,
        device: str = "cpu",
        conf: float = 0.5,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.device = device
        self.conf = conf
        self.processor = AutoImageProcessor.from_pretrained(self.checkpoint)
        self.model = (
            AutoModelForObjectDetection.from_pretrained(self.checkpoint)
            .to(self.device)
            .eval()
        )

    def predict(self, image: np.ndarray) -> list[Box]:
        return self.predict_batch([image])[0]

    def predict_batch(
        self, images: list[np.ndarray], *, imgsz: int | None = None
    ) -> list[list[Box]]:
        del imgsz
        if not images:
            return []
        pil_images = [Image.fromarray(image) for image in images]
        inputs = self.processor(
            images=pil_images[0] if len(pil_images) == 1 else pil_images,
            input_data_format="channels_last",
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
            detections = self.processor.post_process_object_detection(
                outputs,
                threshold=self.conf,
                target_sizes=[image.shape[:2] for image in images],
            )
        id2label = self.model.config.id2label
        return [
            [
                Box(
                    bbox=box,
                    score=float(score),
                    class_id=int(cls_id),
                    label=str(id2label.get(int(cls_id), "table")),
                    frame="page",
                )
                for box, cls_id, score in zip(
                    det["boxes"].tolist(),
                    det["labels"].tolist(),
                    det["scores"].tolist(),
                    strict=True,
                )
            ]
            for det in detections
        ]


class FasterRCNNDetector(TDModel):
    """Torchvision Faster R-CNN ResNet50-FPN table detector (extracted from W07 notebook)."""

    def __init__(
        self,
        weights: Path,
        device: str = "cpu",
        conf: float = 0.5,
        num_classes: int = 3,
        fast_heads: bool = True,
    ) -> None:
        self.weights = Path(weights)
        self.device = torch.device(device)
        self.conf = conf

        extra: dict[str, Any] = {}
        if fast_heads:
            extra = {
                "rpn_pre_nms_top_n_train": 1000,
                "rpn_post_nms_top_n_train": 500,
                "rpn_pre_nms_top_n_test": 500,
                "rpn_post_nms_top_n_test": 100,
                "box_batch_size_per_image": 128,
            }
        model = fasterrcnn_resnet50_fpn(weights=None, **extra)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        state = torch.load(self.weights, map_location=self.device, weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()

    def predict(self, image: np.ndarray) -> list[Box]:
        return self.predict_batch([image])[0]

    def predict_batch(
        self, images: list[np.ndarray], *, imgsz: int | None = None
    ) -> list[list[Box]]:
        del imgsz
        if not images:
            return []
        tensors = [
            torch.from_numpy(np.ascontiguousarray(img))
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .to(self.device)
            for img in images
        ]
        with torch.inference_mode():
            outputs = self.model(tensors)
        results: list[list[Box]] = []
        for out in outputs:
            boxes: list[Box] = []
            for box, cls_id, score in zip(
                out["boxes"].tolist(),
                out["labels"].tolist(),
                out["scores"].tolist(),
                strict=True,
            ):
                if float(score) < self.conf:
                    continue
                cid = int(cls_id)
                boxes.append(
                    Box(
                        bbox=box,
                        score=float(score),
                        class_id=max(0, cid - 1),
                        label=FASTER_RCNN_LABEL_NAMES.get(cid, "table"),
                        frame="page",
                    )
                )
            results.append(boxes)
        return results


def build_td_model(
    arch: str,
    weights: Path | str,
    *,
    device: str = "cpu",
    conf: float = 0.5,
    iou: float = 0.5,
    imgsz: int = 640,
    raw_cache_root: Path | None = None,
) -> TDModel:
    """Instantiate a TD detector by architecture name (`yolo`, `tatr_det`, `faster_rcnn`)."""
    key = arch.lower()
    if key == "yolo":
        return YOLOTableDetector(
            Path(weights),
            device=device,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            raw_cache_root=raw_cache_root,
        )
    if key in {"tatr_det", "tatr-det"}:
        return TATRDetector(checkpoint=weights, device=device, conf=conf)
    if key in {"faster_rcnn", "faster-rcnn", "fasterrcnn"}:
        return FasterRCNNDetector(Path(weights), device=device, conf=conf)
    raise ValueError(f"Unsupported TD architecture: {arch}")
