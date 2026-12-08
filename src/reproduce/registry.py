"""Experiment registry mapping experiment IDs to configs, manifests, and saved runs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    split: str  # "test" (locked) | "dev_a" | "dev_b" | "dev_c"
    layer: str  # "L1" | "L2" | "L4" | "L5"
    preset: str
    manifest: str
    run_id: str
    primary_metrics: tuple[str, ...]
    tolerance_points: float = 0.1
    has_training: bool = False
    notes: str = ""


EXPERIMENT_REGISTRY: dict[str, ExperimentSpec] = {
    "T0": ExperimentSpec(
        exp_id="T0",
        split="test",
        layer="L1",
        preset="T0",
        manifest="pt1m_det_test.txt",
        run_id="20261205T065751_5e9afcb_9703d9",
        primary_metrics=("td_pass", "clean", "excess", "map50"),
    ),
    "T1": ExperimentSpec(
        exp_id="T1",
        split="test",
        layer="L1",
        preset="T1",
        manifest="pt1m_det_test.txt",
        run_id="20261205T071116_5e9afcb_acf1a9",
        primary_metrics=("td_pass", "clean", "excess", "map50"),
    ),
    "T2": ExperimentSpec(
        exp_id="T2",
        split="test",
        layer="L1",
        preset="T2",
        manifest="pt1m_det_test.txt",
        run_id="20261205T074944_5e9afcb_242cad",
        primary_metrics=("td_pass", "map50"),
        has_training=True,
        notes="ALE delta=0 retrained control; seed variance applies if retrained.",
    ),
    "T4": ExperimentSpec(
        exp_id="T4",
        split="test",
        layer="L1",
        preset="T4",
        manifest="pt1m_det_test.txt",
        run_id="20261205T072932_5e9afcb_aa23d3",
        primary_metrics=("td_pass", "clean", "excess", "map50"),
    ),
    "S0": ExperimentSpec(
        exp_id="S0",
        split="test",
        layer="L2",
        preset="S0",
        manifest="pt1m_struct_test_10k.txt",
        run_id="20261205T045810_5e9afcb_b7085a",
        primary_metrics=("teds_s", "teds"),
    ),
    "S0_ocr": ExperimentSpec(
        exp_id="S0_ocr",
        split="test",
        layer="L4",
        preset="S0",
        manifest="pt1m_struct_test_ocr_2000.txt",
        run_id="20261205T060440_5e9afcb_72ff49",
        primary_metrics=("teds_s", "teds"),
    ),
    "S1_ocr": ExperimentSpec(
        exp_id="S1_ocr",
        split="test",
        layer="L4",
        preset="S1_ocr",
        manifest="pt1m_struct_test_ocr_2000.txt",
        run_id="20261205T064405_5e9afcb_d5c8ca",
        primary_metrics=("teds_s", "teds"),
    ),
    "E0_orig": ExperimentSpec(
        exp_id="E0_orig",
        split="test",
        layer="L2",
        preset="S0",
        manifest="pt1m_struct_test_ocr_2000.txt",
        run_id="20261205T045812_5e9afcb_c6c231",
        primary_metrics=("teds_s",),
    ),
    "E_clean_orig": ExperimentSpec(
        exp_id="E_clean_orig",
        split="test",
        layer="L2",
        preset="S0",
        manifest="pt1m_struct_test_ocr_2000.txt",
        run_id="20261205T072539_5e9afcb_45b228",
        primary_metrics=("teds_s",),
        has_training=True,
        notes="Fine-tuned TATR control arm; seed variance applies if retrained.",
    ),
    "E2E_baseline": ExperimentSpec(
        exp_id="E2E_baseline",
        split="test",
        layer="L5",
        preset="E2E_baseline",
        manifest="pt1m_page_e2e_2000.jsonl",
        run_id="20261205T083952_5e9afcb_4e92cc",
        primary_metrics=("teds_s", "teds"),
    ),
    "E2E_final": ExperimentSpec(
        exp_id="E2E_final",
        split="test",
        layer="L5",
        preset="E2E_final",
        manifest="pt1m_page_e2e_2000.jsonl",
        run_id="20261205T100647_5e9afcb_4fb85b",
        primary_metrics=("teds_s", "teds"),
    ),
    "R2_T1a_WBT": ExperimentSpec(
        exp_id="R2_T1a_WBT",
        split="dev_c",
        layer="L1",
        preset="R2_T1a_WBT",
        manifest="pt1m_det_dev_c.txt",
        run_id="r2_t1a_wbt_dev_c",
        primary_metrics=("td_pass", "clean", "excess", "map50"),
    ),
    "R2_O1_CLSA": ExperimentSpec(
        exp_id="R2_O1_CLSA",
        split="dev_b",
        layer="L4",
        preset="R2_O1_CLSA",
        manifest="pt1m_struct_dev_b.txt",
        run_id="r2_o1_clsa_dev_b",
        primary_metrics=("teds", "teds_s"),
    ),
}
