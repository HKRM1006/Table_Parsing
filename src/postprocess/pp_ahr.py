"""R2-S1 (PP & AHR): Conditional Denoising + Tight-Crop Deskew and Adaptive High-Res Routing.

Note: Preserves the exact `-angle_deg` sign from DACN to reproduce R2-S1a numbers
faithfully (see `docs/BUGS_FOUND.md` #1).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.preprocessing.deskew import estimate_skew


@dataclass(frozen=True)
class PPAHRConfig:
    noise_laplacian_thr: float = 250.0
    denoise_method: str = "bilateral"  # "bilateral" | "median3"
    deskew_enabled: bool = True
    deskew_min_deg: float = 0.5
    tight_crop_after_deskew: bool = True
    highres_trigger_px: int = 900
    highres_max_size: int = 1400


def estimate_noise_mad(image: np.ndarray) -> float:
    """High-frequency Laplacian MAD estimator."""
    gray = (
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    ).astype(np.float32)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray, cv2.CV_32F, kernel)
    sigma = float(np.median(np.abs(conv)) * 1.4826 / 6.0)
    bg_mask = gray > 220
    bg_sigma = float(np.std(gray[bg_mask])) if int(bg_mask.sum()) > 100 else sigma
    return max(sigma, bg_sigma * 10.0)


def _tight_crop_white_border(
    image: np.ndarray, pad: int = 8
) -> tuple[np.ndarray, tuple[int, int]]:
    """Trim pure-white rotation canvas expansion while preserving a small margin."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    ys, xs = np.where(gray < 245)
    if len(ys) == 0 or len(xs) == 0:
        return image, (0, 0)
    h, w = image.shape[:2]
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    if y2 <= y1 + 16 or x2 <= x1 + 16:
        return image, (0, 0)
    return image[y1:y2, x1:x2].copy(), (x1, y1)


def preprocess_for_tsr(
    image: np.ndarray, cfg: PPAHRConfig
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply conditional noise-gated denoising and tight-crop white-border deskew."""
    out = image
    noise_score = estimate_noise_mad(out)
    denoised = False
    if noise_score >= cfg.noise_laplacian_thr:
        if cfg.denoise_method == "median3":
            out = cv2.medianBlur(out, 3)
        else:
            out = cv2.bilateralFilter(out, d=5, sigmaColor=35, sigmaSpace=35)
        denoised = True

    deskewed = False
    angle_deg = 0.0
    crop_offset = (0, 0)
    if cfg.deskew_enabled:
        angle_deg = float(estimate_skew(out))
        if abs(angle_deg) >= cfg.deskew_min_deg:
            h, w = out.shape[:2]
            cx, cy = w / 2.0, h / 2.0
            mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
            cos_a = abs(mat[0, 0])
            sin_a = abs(mat[0, 1])
            nw = int(np.ceil(h * sin_a + w * cos_a))
            nh = int(np.ceil(h * cos_a + w * sin_a))
            mat[0, 2] += (nw / 2.0) - cx
            mat[1, 2] += (nh / 2.0) - cy
            out = cv2.warpAffine(
                out,
                mat,
                (nw, nh),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            deskewed = True
            if cfg.tight_crop_after_deskew:
                out, crop_offset = _tight_crop_white_border(out, pad=8)

    return out, {
        "noise_score": noise_score,
        "denoised": denoised,
        "deskewed": deskewed,
        "angle_deg": angle_deg,
        "crop_offset": list(crop_offset),
    }


def select_max_size(
    image: np.ndarray, cfg: PPAHRConfig, default_max_size: int = 1000
) -> int:
    """Adaptive high-res routing for tall/dense tables (R2-S1b)."""
    h, w = image.shape[:2]
    if max(h, w) >= cfg.highres_trigger_px or (w > 0 and h / w >= 1.4):
        return cfg.highres_max_size
    return default_max_size
