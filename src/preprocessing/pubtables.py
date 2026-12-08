"""Read the evaluation artifacts published with PubTables-1M."""

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.config.types import Cell


@dataclass(frozen=True)
class ObjectAnnotation:
    label: str
    bbox: list[float]


@dataclass(frozen=True)
class Word:
    text: str
    bbox: list[float]
    block: int
    line: int
    span: int


@dataclass(frozen=True)
class StructureSample:
    image: np.ndarray
    objects: list[ObjectAnnotation]
    words: list[Word]
    size: tuple[int, int]


@dataclass(frozen=True)
class GroundTruthTable:
    bbox: list[float]
    cells: list[Cell]
    words: list[Word]
    sample_id: str
    label: str = "table"
    has_projected_row_header: bool = False


@dataclass(frozen=True)
class PageSample:
    image: np.ndarray
    objects: list[ObjectAnnotation]
    words: list[Word]
    tables: list[GroundTruthTable] | None = None


def parse_voc(path: Path) -> tuple[tuple[int, int], list[ObjectAnnotation]]:
    root = ET.parse(path).getroot()
    size = (
        int(root.findtext("size/width") or ""),
        int(root.findtext("size/height") or ""),
    )
    objects: list[ObjectAnnotation] = []
    for entry in root.findall("object"):
        label = entry.findtext("name")
        if not label:
            raise ValueError(f"Missing object name in {path}")
        bbox = [
            float(entry.findtext(f"bndbox/{coordinate}") or "")
            for coordinate in ("xmin", "ymin", "xmax", "ymax")
        ]
        objects.append(ObjectAnnotation(label, bbox))
    return size, objects


def read_words(path: Path) -> list[Word]:
    with path.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if isinstance(records, dict):
        records = records["words"]
    return [
        Word(
            text=record["text"],
            bbox=[float(coordinate) for coordinate in record["bbox"]],
            block=record.get("block_num", -1),
            line=record.get("line_num", -1),
            span=record.get("span_num", -1),
        )
        for record in records
    ]


def load_structure_sample(
    image_path: Path, annotation_path: Path, words_path: Path
) -> StructureSample:
    size, objects = parse_voc(annotation_path)
    with Image.open(image_path) as source:
        if source.size != size:
            raise ValueError(f"Image size does not match the annotation: {image_path}")
        image = np.asarray(source.convert("RGB"))
    return StructureSample(image, objects, read_words(words_path), size)
