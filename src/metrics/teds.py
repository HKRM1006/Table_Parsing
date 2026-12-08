"""Tree-Edit-Distance-based Similarity (TEDS / TEDS-S)."""

from typing import Any

from apted import APTED, Config
from lxml import etree
from rapidfuzz.distance import Levenshtein

from .html_utils import normalize_for_teds


class _TEDSConfig(Config):
    def __init__(self, structure_only: bool) -> None:
        self.structure_only = structure_only

    def children(self, node: etree._Element) -> list[etree._Element]:
        return list(node)

    def rename(self, left: etree._Element, right: etree._Element) -> float:
        if left.tag != right.tag or left.attrib != right.attrib:
            return 1.0
        if self.structure_only or left.tag != "td":
            return 0.0
        return float(Levenshtein.normalized_distance(left.text or "", right.text or ""))


def teds(pred_html: str, gt_html: str, structure_only: bool = False) -> float:
    prediction = normalize_for_teds(pred_html)
    truth = normalize_for_teds(gt_html)
    if etree.tostring(prediction) == etree.tostring(truth):
        return 1.0
    max_nodes = max(sum(1 for _ in prediction.iter()), sum(1 for _ in truth.iter()))
    distance: Any = APTED(
        prediction, truth, _TEDSConfig(structure_only)
    ).compute_edit_distance()
    return 1.0 - float(distance) / max_nodes
