"""Unit and golden equivalence tests for `src.preprocessing`."""

import sys
from pathlib import Path

import numpy as np
import pytest

from src.preprocessing import (
    ObjectAnnotation,
    StructureSample,
    Word,
    apply_stress,
    augment,
    bbox_area,
    build_manifest,
    crop_table,
    deskew,
    estimate_skew,
    intersect_bbox,
    parse_voc,
    remove_lines,
    rotate,
    to_crop,
    to_page,
)


def _synthetic_ruled_table() -> StructureSample:
    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    img[20:22, 10:190] = 0
    img[60:62, 10:190] = 0
    img[100:102, 10:190] = 0
    img[20:102, 10:12] = 0
    img[20:102, 100:102] = 0
    img[20:102, 188:190] = 0
    # Add text-like dark blocks inside cells
    img[35:45, 25:75] = 20
    img[35:45, 115:165] = 20
    img[75:85, 25:75] = 20
    img[75:85, 115:165] = 20
    objects = [
        ObjectAnnotation("table", [10.0, 20.0, 190.0, 102.0]),
        ObjectAnnotation("table row", [10.0, 20.0, 190.0, 61.0]),
        ObjectAnnotation("table row", [10.0, 61.0, 190.0, 102.0]),
        ObjectAnnotation("table column", [10.0, 20.0, 101.0, 102.0]),
        ObjectAnnotation("table column", [101.0, 20.0, 190.0, 102.0]),
    ]
    words = [
        Word("A", [25.0, 35.0, 75.0, 45.0], 0, 0, 0),
        Word("B", [115.0, 35.0, 165.0, 45.0], 0, 0, 1),
        Word("1", [25.0, 75.0, 75.0, 85.0], 0, 1, 0),
        Word("2", [115.0, 75.0, 165.0, 85.0], 0, 1, 1),
    ]
    return StructureSample(img, objects, words, (200, 120))


@pytest.mark.unit
def test_crop_and_coordinate_roundtrip() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = crop_table(image, [10.2, 20.8, 50.1, 60.4], padding=3)
    assert crop.origin == [7.0, 17.0]
    assert crop.image.shape == (47, 47, 3)
    box = [12.5, 22.5, 40.0, 55.0]
    assert to_page(to_crop(box, crop.origin, crop.scale), crop.origin, crop.scale) == (
        pytest.approx(box, abs=1e-9)
    )
    assert bbox_area(intersect_bbox([0, 0, 10, 10], [5, 5, 15, 15])) == 25.0


@pytest.mark.unit
def test_deskew_recovers_small_rotation() -> None:
    sample = _synthetic_ruled_table()
    rotated, _, _, _ = rotate(sample.image, sample.objects, sample.words, 3.0)
    est = estimate_skew(rotated)
    assert abs(est - (-3.0)) <= 0.5
    corrected, angle = deskew(rotated)
    assert angle == est
    assert corrected.ndim == 3 and corrected.shape[2] == 3


@pytest.mark.unit
def test_augmentation_and_stress_deterministic() -> None:
    sample = _synthetic_ruled_table()
    out1, meta1 = augment(sample, "PMC0001_table_0", "A4_combined", 0, 42)
    out2, meta2 = augment(sample, "PMC0001_table_0", "A4_combined", 0, 42)
    assert np.array_equal(out1.image, out2.image)
    assert meta1 == meta2

    s1, sm1 = apply_stress(sample, "PMC0001_table_0", "borderless_A", 42)
    s2, sm2 = apply_stress(sample, "PMC0001_table_0", "borderless_A", 42)
    assert np.array_equal(s1.image, s2.image)
    assert sm1 == sm2

    cleaned, lmeta = remove_lines(sample.image, sample.objects, sample.words, "all")
    assert lmeta["pixels"] > 0
    assert cleaned.shape == sample.image.shape


@pytest.mark.unit
def test_voc_and_manifest_parsing(tmp_path: Path) -> None:
    xml_path = Path("EVF_CN_2023_0.xml")
    if xml_path.is_file():
        size, objs = parse_voc(xml_path)
        assert size[0] > 0 and size[1] > 0
        assert len(objs) >= 1

    jsonl = tmp_path / "records.jsonl"
    jsonl.write_text(
        '{"file_name": "a/b/PMC1_table_0.jpg"}\n{"file_name": "PMC1_table_0.jpg"}\n{"file_name": "PMC2_table_1.jpg"}\n',
        encoding="utf-8",
    )
    assert build_manifest(jsonl) == ["PMC1_table_0", "PMC2_table_1"]


@pytest.mark.unit
def test_preprocessing_matches_dacn_golden() -> None:
    dacn_root = Path(r"d:\DACN")
    if not (dacn_root / "scr").is_dir():
        pytest.skip("DACN reference repo not mounted")
    sys.path.insert(0, str(dacn_root))
    try:
        from scr.augmentation.stress import apply_stress as old_stress
        from scr.data.pubtables import ObjectAnnotation as OldObj
        from scr.data.pubtables import StructureSample as OldSample
        from scr.data.pubtables import Word as OldWord

        sample = _synthetic_ruled_table()
        old_sample = OldSample(
            sample.image.copy(),
            [OldObj(o.label, list(o.bbox)) for o in sample.objects],
            [
                OldWord(w.text, list(w.bbox), w.block, w.line, w.span)
                for w in sample.words
            ],
            sample.size,
        )
        for cond in ("borderless_A", "borderless_B", "skew_2", "noise", "combined"):
            new_out, new_meta = apply_stress(sample, "PMC123_table_0", cond, 42)
            old_out, old_meta = old_stress(old_sample, "PMC123_table_0", cond, 42)
            assert np.array_equal(new_out.image, old_out.image), f"Mismatch on {cond}"
            assert new_meta == old_meta
    finally:
        sys.path.remove(str(dacn_root))
