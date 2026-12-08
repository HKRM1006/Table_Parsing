"""Validate and summarize predictions at the evaluation unit (L1..L5)."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean
from typing import Any

import numpy as np

from .cell_iou import bbox_iou
from .det_metrics import map50
from .stats import bootstrap_ci

LAYER_METRICS = {
    "L1": ("map50", "precision", "recall"),
    "L2": (
        "teds_s",
        "teds",
        "cell_iou",
        "cell_iou_matched",
        "cell_precision@0.5",
        "cell_recall@0.5",
        "cell_f1@0.5",
    ),
    "L3": ("cer", "wer", "false_empty_rate", "unassigned_line_rate"),
    "L4": (
        "teds_s",
        "teds",
        "cell_iou",
        "cell_iou_matched",
        "cell_precision@0.5",
        "cell_recall@0.5",
        "cell_f1@0.5",
        "cer",
        "wer",
    ),
    "L5": ("teds_s", "teds"),
}


def finite(value: Any) -> bool:
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return True


def clean_records(rows: list[dict], expected: set[str]) -> tuple[list[dict], dict]:
    reasons: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    seen: set[str] = set()
    clean = []
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id not in expected:
            reasons["unexpected_id"] += 1
            continue
        if sample_id in seen:
            reasons["duplicate_id"] += 1
            continue
        seen.add(sample_id)
        status = row["status"]
        if status not in {"ok", "error", "gt_invalid"}:
            raise ValueError(f"Unknown outcome {status!r} for {sample_id}")
        if not finite(row):
            reasons["nonfinite"] += 1
            gt_finite = all(
                finite(row.get(key))
                for key in ("gt", "gt_boxes", "gt_tables", "tags", "gt_tags")
            )
            status = "error" if gt_finite else "gt_invalid"
            row = {
                **row,
                "status": status,
                "metrics": {},
                "scored_tables": [],
                "pred_boxes": [],
            }
        elif status != "ok":
            reason = row.get("reason") or status
            reasons[reason] += 1
        statuses[status] += 1
        clean.append(row)
    missing = sorted(expected - seen)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} manifest predictions, first: {missing[:3]}"
        )
    report = {
        "n_manifest": len(expected),
        "n_ok": statuses["ok"],
        "n_error": statuses["error"],
        "n_gt_invalid": statuses["gt_invalid"],
        "reasons": dict(reasons),
    }
    if any("stress" in row for row in clean):
        report["n_stress_excluded"] = sum(
            not row.get("stress", {}).get("eligible", True) for row in clean
        )
    return clean, report


def metric_observations(rows: list[dict], layer: str, strict: bool) -> list[dict]:
    observed: list[dict] = []
    for row in rows:
        if row["status"] == "gt_invalid" or not row.get("stress", {}).get(
            "eligible", True
        ):
            continue
        if row["status"] == "error":
            if strict:
                zeros = {
                    key: 0.0 for key in LAYER_METRICS[layer] if key.startswith("teds")
                }
                for tags in row.get("gt_tags", [row.get("tags", {})]):
                    observed.append({"metrics": zeros, "tags": tags})
            continue
        if layer == "L5":
            observed.extend(row["scored_tables"])
        else:
            observed.append(row)
    return observed


def _stats(values: list[float], repeats: int, seed: int) -> dict:
    return {
        "value": mean(values) if values else None,
        "ci95": bootstrap_ci(values, repeats, seed) if values else None,
        "n": len(values),
    }


def _detection_arrays(
    predictions: list[dict], truths: list[dict], conf: float
) -> tuple[list, np.ndarray]:
    n = len(truths)
    categories = sorted({label for gt in truths for label in gt["labels"]})
    detailed = []
    operating = np.zeros((3, n), dtype=np.int64)
    operating[2] = [len(gt["boxes"]) for gt in truths]
    for label in categories:
        ground_counts = np.zeros(n, dtype=np.int64)
        ranked = []
        for i, (pred, gt) in enumerate(zip(predictions, truths, strict=True)):
            boxes = [
                box
                for box, cls in zip(gt["boxes"], gt["labels"], strict=True)
                if cls == label
            ]
            ground_counts[i] = len(boxes)
            candidates = sorted(
                (
                    (score, box)
                    for box, cls, score in zip(
                        pred["boxes"], pred["labels"], pred["scores"], strict=True
                    )
                    if cls == label
                ),
                key=lambda pair: -pair[0],
            )
            remaining: set[int] = set(range(len(boxes)))
            for order, (score, box) in enumerate(candidates):
                overlap, index = max(
                    ((bbox_iou(box, boxes[j]), j) for j in remaining),
                    default=(0.0, -1),
                )
                match = overlap >= 0.5
                if match:
                    remaining.remove(index)
                if order < 100:
                    ranked.append((score, i, match))
                if score >= conf:
                    operating[0 if match else 1, i] += 1
        ranked.sort(key=lambda item: -item[0])
        detailed.append(
            (
                ground_counts,
                np.array([row[1] for row in ranked], dtype=np.int64),
                np.array([row[2] for row in ranked], dtype=bool),
            )
        )
    for i, pred in enumerate(predictions):
        operating[1, i] += sum(
            cls not in categories and score >= conf
            for cls, score in zip(pred["labels"], pred["scores"], strict=True)
        )
    return detailed, operating


def _detection_ci(
    predictions: list[dict], truths: list[dict], conf: float, n: int, seed: int
) -> dict[str, list[float]]:
    detailed, operating = _detection_arrays(predictions, truths, conf)
    rng = np.random.default_rng(seed)
    samples = np.zeros((n, 3), dtype=float)
    recall_levels = np.linspace(0, 1, 101)
    size = len(truths)
    for i in range(n):
        counts = np.bincount(rng.integers(0, size, size=size), minlength=size)
        averages = []
        for ground_counts, indices, matched in detailed:
            count_gt = ground_counts @ counts
            if not count_gt:
                continue
            multiplicities = counts[indices]
            present = multiplicities > 0
            weights = multiplicities[present]
            tp = np.cumsum(weights * matched[present])
            total = np.cumsum(weights)
            precision = np.maximum.accumulate((tp / total)[::-1])[::-1]
            lookup = np.searchsorted(tp / count_gt, recall_levels, side="left")
            averages.append(float(np.mean(np.append(precision, 0)[lookup])))
        tp, fp, total_gt = operating @ counts
        samples[i] = (
            mean(averages) if averages else 0.0,
            tp / (tp + fp) if tp + fp else 0.0,
            tp / total_gt if total_gt else 0.0,
        )
    return {
        key: np.quantile(samples[:, index], [0.025, 0.975]).tolist()
        for index, key in enumerate(LAYER_METRICS["L1"])
    }


def _detection(
    rows: list[dict], strict: bool, conf: float, repeats: int, seed: int
) -> dict:
    extended = any("content" in row for row in rows)
    selected = [
        row
        for row in rows
        if row["status"] == "ok"
        or (strict and row["status"] == "error" and "gt_boxes" in row)
    ]
    if not selected:
        return {key: _stats([], repeats, seed) for key in LAYER_METRICS["L1"]}
    predictions, truths = [], []
    for row in selected:
        preds = row["pred_boxes"] if row["status"] == "ok" else []
        gts = row["gt_boxes"]
        predictions.append(
            {
                "boxes": [box["bbox"] for box in preds],
                "labels": [box["cls"] for box in preds],
                "scores": [box["score"] for box in preds],
            }
        )
        truths.append(
            {
                "boxes": [box["bbox"] for box in gts],
                "labels": [box["cls"] for box in gts],
            }
        )
    values = map50(predictions, truths, conf, full_iou_range=extended)
    ci = _detection_ci(predictions, truths, conf, repeats, seed)
    return {
        key: {"value": value, "ci95": ci.get(key), "n": len(selected)}
        for key, value in values.items()
    }


def aggregate(
    rows: list[dict],
    expected: set[str],
    layer: str,
    *,
    repeats: int = 1000,
    seed: int = 42,
    conf: float = 0.5,
) -> tuple[dict, dict, list[dict]]:
    clean, report = clean_records(rows, expected)
    metrics: dict[str, Any] = {}
    grouped: list[dict] = []
    for strict, policy in ((True, "strict"), (False, "ok_only")):
        if layer == "L1":
            metrics[policy] = _detection(clean, strict, conf, repeats, seed)
            if any("content" in row for row in clean):
                for key in ("td_pass", "complete", "clean", "excess"):
                    pages = []
                    for row in clean:
                        values = [
                            item[key] for item in row.get("content", []) if key in item
                        ]
                        if values:
                            pages.append(sum(values) / len(values))
                        elif strict and key != "excess":
                            pages.append(0.0)
                    metrics[policy][key] = _stats(pages, repeats, seed)
            continue
        observed = metric_observations(clean, layer, strict)
        metrics[policy] = {
            key: _stats(
                [row["metrics"][key] for row in observed if key in row["metrics"]],
                repeats,
                seed,
            )
            for key in LAYER_METRICS[layer]
        }
        values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        for row in observed:
            tags = row.get("tags", {})
            if not tags:
                continue
            n_rows = tags["n_rows"]
            skew = abs(tags["skew_deg"])
            groups = {
                "border_level": tags["border_level"],
                "has_span": str(tags["has_span"]).lower(),
                "multiline": "yes" if tags["multiline_ratio"] > 0 else "no",
                "n_rows": (
                    "small" if n_rows <= 5 else "medium" if n_rows <= 15 else "large"
                ),
                "skew": "low" if skew < 1 else "medium" if skew < 3 else "high",
            }
            for dimension, group in groups.items():
                for key, value in row["metrics"].items():
                    if key in LAYER_METRICS[layer]:
                        values[dimension, group, key].append(value)
        for (dimension, group, key), series in sorted(values.items()):
            stats = _stats(series, repeats, seed)
            grouped.append(
                {
                    "layer": layer,
                    "policy": policy,
                    "dimension": dimension,
                    "group": group,
                    "metric": key,
                    "value": stats["value"],
                    "ci_low": stats["ci95"][0],
                    "ci_high": stats["ci95"][1],
                    "n": stats["n"],
                    "low_n": stats["n"] < 30,
                }
            )
    if layer == "L5":
        metrics["false_positive_tables"] = sum(
            row.get("false_positive_tables", 0)
            for row in clean
            if row["status"] == "ok"
        )
    return metrics, report, grouped
