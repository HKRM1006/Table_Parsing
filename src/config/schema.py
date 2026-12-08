"""Pydantic configuration schemas for `table-parsing`."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .types import StressCondition


class WeightRef(BaseModel):
    """Reference to a model weight file or checkpoint."""

    model_config = ConfigDict(extra="forbid")

    path: Path
    hf_id: str | None = None
    hf_revision: str | None = None


class EvalConfig(BaseModel):
    """Validated evaluation & pipeline configuration."""

    model_config = ConfigDict(extra="forbid")

    pt1m_root: Path = Path("data/raw/PubTables-1M")
    runs_root: Path = Path("runs")
    ckpt_root: Path = Path("checkpoints")
    aug_root: Path = Path("data/aug")
    manifest_dir: Path = Path("data/manifests")

    td_arch: str = "yolo"
    td_weights: Path = Path("Note/best.pt")
    td_conf: float = Field(default=0.5, ge=0.0, le=1.0)
    td_ap_conf: float = Field(default=0.001, ge=0.0, le=1.0)
    td_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    td_imgsz: int = Field(default=640, gt=0)
    td_fusion: dict[str, Any] | None = None
    td_refine: dict[str, Any] | None = None
    td_wbt: dict[str, Any] | None = None
    td_raw_cache_root: Path | None = None
    td_tau: float | None = Field(default=13.862749919121029, ge=0.0)

    tsr_arch: str = "tatr"
    tsr_checkpoint: Path | str = Path("checkpoints/tatr")
    tsr_max_size: int = Field(default=1000, gt=0)
    tsr_thresholds: dict[str, float] | None = None
    tsr_grid: dict[str, Any] | None = None
    tsr_raw_cache_root: Path | None = None
    tsr_stress: StressCondition | None = None

    ocr_device: str = "cpu"
    ocr_lang: str = "en"
    ocr_mode: str = "crop_assign"
    ocr_rec_batch_size: int | None = Field(default=None, ge=1)
    ocr_cache_root: Path | None = None
    ocr_clsa: dict[str, Any] | None = None

    device: str = "cpu"
    batch_size: int = Field(default=16, ge=1, le=16)

    @field_validator("device", mode="before")
    @classmethod
    def _coerce_device(cls, value: Any) -> Any:
        return str(value) if isinstance(value, int) else value

    padding: int = Field(default=3, ge=0)
    seed: int = 42
    bootstrap_n: int = Field(default=2000, ge=1)
    border_full: float = Field(default=0.8, ge=0.0, le=1.0)
    borderless: float = Field(default=0.2, ge=0.0, le=1.0)
    grid_teds_threshold: float = Field(default=0.95, ge=0.0, le=1.0)


class AugmentationConfig(BaseModel):
    """Parameters for synthetic table augmentations (line removal, noise, skew)."""

    model_config = ConfigDict(extra="forbid")

    mode: str = "A4"
    seed: int = 42
    skew_angles_deg: list[float] = Field(default_factory=lambda: [1.0, 2.0, 3.0, 5.0])
    jpeg_quality_min: int = Field(default=45, ge=1, le=100)
    jpeg_quality_max: int = Field(default=85, ge=1, le=100)


class RegistryConfig(BaseModel):
    """Top-level defaults file with weight registry and named frozen presets."""

    model_config = ConfigDict(extra="forbid")

    default_preset: str = "E2E_final"
    weights: dict[str, WeightRef] = Field(default_factory=dict)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    defaults: EvalConfig = Field(default_factory=EvalConfig)
