"""Thin CLI entry point for `table-parsing` (no business logic)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.config import Box, load_config
from src.metrics import aggregate
from src.pipeline import TablePipeline
from src.postprocess import WBTConfig, trim_box_wbt
from src.reproduce import EXPERIMENT_REGISTRY, reproduce_all, reproduce_experiment
from src.train import train_faster_rcnn, train_tatr, train_yolo_ale


def _cmd_parse(args: argparse.Namespace) -> None:
    overrides = list(args.override or [])
    if args.td_weights:
        overrides.append(f"td_weights={args.td_weights}")
    if args.tsr_checkpoint:
        overrides.append(f"tsr_checkpoint={args.tsr_checkpoint}")
    if args.device:
        overrides.append(f"device={args.device}")
    if args.ocr_device:
        overrides.append(f"ocr_device={args.ocr_device}")

    cfg = load_config(preset=args.preset, overrides=overrides)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    pixels = np.asarray(image)

    pipeline = TablePipeline(cfg)
    try:
        result = pipeline.run(pixels)
    finally:
        pipeline.close()

    args.out.mkdir(parents=True, exist_ok=True)
    for idx, html in enumerate(result.html):
        (args.out / f"table_{idx}.html").write_text(html, encoding="utf-8")
    for idx, md in enumerate(result.markdown):
        (args.out / f"table_{idx}.md").write_text(md, encoding="utf-8")
    (args.out / "result.json").write_text(
        json.dumps({"frame": "page", **asdict(result)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    drawing = ImageDraw.Draw(image)
    for table in result.tables:
        drawing.rectangle(table.table_bbox, outline="red", width=3)
        for cell in table.cells:
            drawing.rectangle(cell.bbox, outline="blue", width=1)
    image.save(args.out / "overlay.jpg")
    print(json.dumps({"timings_ms": result.timings_ms, "warnings": result.warnings}))


def _cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(preset=args.preset, overrides=args.override)
    if args.target == "td":
        if args.arch == "faster_rcnn":
            out = train_faster_rcnn(
                cfg,
                args.images_dir,
                args.annotations_dir,
                args.out,
                epochs=args.epochs,
                resume=args.resume,
            )
        else:
            out = train_yolo_ale(
                cfg,
                args.data_yaml,
                args.out,
                delta=args.delta,
                epochs=args.epochs,
                resume=bool(args.resume),
            )
        print(json.dumps({"checkpoint": str(out)}))
    else:
        ids = [
            line.strip()
            for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        out = train_tatr(
            cfg,
            ids,
            args.out,
            preset=args.aug_preset,
            epochs=args.epochs,
            span_weight=args.span_weight,
            resume_state=args.resume,
        )
        print(json.dumps({"output_dir": str(out)}))


def _cmd_eval(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_ids = {r["sample_id"] for r in rows}
    metrics, report, _ = aggregate(
        rows, expected_ids, layer=args.layer, repeats=args.bootstrap_n, seed=args.seed
    )
    print(json.dumps({"metrics": metrics, "report": report}, indent=2))


def _cmd_reproduce(args: argparse.Namespace) -> None:
    if args.exp_id == "all":
        results = reproduce_all(
            runs_root=args.runs_root, out_dir=args.out, quick=args.quick
        )
    else:
        results = [
            reproduce_experiment(
                args.exp_id,
                runs_root=args.runs_root,
                out_dir=args.out,
                quick=args.quick,
            )
        ]
    print(json.dumps([asdict(r) for r in results], indent=2, default=str))


def _cmd_postprocess(args: argparse.Namespace) -> None:
    with Image.open(args.image) as source:
        pixels = np.asarray(source.convert("RGB"))
    box = [float(v) for v in args.bbox.split(",")]
    if args.method == "wbt":
        new_box, stats = trim_box_wbt(pixels, box, WBTConfig(trim_sides="tblr"))
        print(json.dumps({"bbox": new_box, "stats": stats}))
    else:
        det = Box(box, 1.0, 0, "table", "page")
        print(json.dumps(asdict(det)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="table-parsing", description="Table Parsing CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_parse = sub.add_parser("parse", help="Parse tables from a page image")
    p_parse.add_argument("--image", type=Path, required=True)
    p_parse.add_argument("--out", type=Path, required=True)
    p_parse.add_argument("--preset", default="E2E_final")
    p_parse.add_argument("--td-weights", type=Path)
    p_parse.add_argument("--tsr-checkpoint", type=str)
    p_parse.add_argument("--device", type=str)
    p_parse.add_argument("--ocr-device", type=str)
    p_parse.add_argument("--override", action="append", default=[])
    p_parse.set_defaults(func=_cmd_parse)

    p_train = sub.add_parser("train", help="Train or fine-tune TD / TSR models")
    p_train.add_argument("target", choices=["td", "tsr"])
    p_train.add_argument("--preset", default="T0")
    p_train.add_argument("--arch", default="yolo")
    p_train.add_argument("--data-yaml", type=Path)
    p_train.add_argument("--images-dir", type=Path)
    p_train.add_argument("--annotations-dir", type=Path)
    p_train.add_argument("--manifest", type=Path)
    p_train.add_argument("--aug-preset", default="orig")
    p_train.add_argument("--delta", type=int, default=0)
    p_train.add_argument("--span-weight", type=int, default=1)
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--resume", type=Path, default=None)
    p_train.add_argument("--out", type=Path, required=True)
    p_train.add_argument("--override", action="append", default=[])
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Aggregate metrics from predictions.jsonl")
    p_eval.add_argument("--predictions", type=Path, required=True)
    p_eval.add_argument(
        "--layer", choices=["L1", "L2", "L3", "L4", "L5"], required=True
    )
    p_eval.add_argument("--bootstrap-n", type=int, default=2000)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.set_defaults(func=_cmd_eval)

    p_rep = sub.add_parser("reproduce", help="Reproduce and verify saved experiments")
    p_rep.add_argument("exp_id", choices=["all", *sorted(EXPERIMENT_REGISTRY)])
    p_rep.add_argument("--runs-root", type=Path, default=Path("runs"))
    p_rep.add_argument("--out", type=Path, default=None)
    p_rep.add_argument("--quick", action="store_true")
    p_rep.set_defaults(func=_cmd_reproduce)

    p_pp = sub.add_parser("postprocess", help="Run standalone postprocessing on a box")
    p_pp.add_argument("--method", choices=["wbt"], required=True)
    p_pp.add_argument("--image", type=Path, required=True)
    p_pp.add_argument("--bbox", required=True, help="x1,y1,x2,y2 in page pixels")
    p_pp.set_defaults(func=_cmd_postprocess)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
