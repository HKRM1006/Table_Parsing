"""Estimate and correct small rotation angles in RGB table crops."""

import cv2
import numpy as np

from src.preprocessing.augmentation.geometry import rotate


def estimate_skew(image: np.ndarray) -> float:
    """Return the OpenCV correction angle, with sign opposite to the skew."""
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Deskew expects a non-empty RGB crop")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    scale = min(1.0, 900 / max(gray.shape))
    if scale < 1:
        height, width = gray.shape
        gray = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if np.count_nonzero(ink) < 8:
        return 0.0
    height, width = ink.shape
    border = int(np.ceil(np.sin(np.deg2rad(6)) * max(height, width) / 2))
    ink = np.pad(ink, border)
    height, width = ink.shape

    def score(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        rotated = cv2.warpAffine(ink, matrix, (width, height), flags=cv2.INTER_NEAREST)
        rows = rotated.sum(axis=1, dtype=np.float64)
        return float(rows @ rows)

    coarse = max(range(-6, 7), key=lambda angle: (score(angle), -abs(angle)))
    fine = np.arange(max(-6.0, coarse - 0.75), min(6.0, coarse + 0.75) + 0.01, 0.125)
    angle = max(fine, key=lambda value: (score(float(value)), -abs(value)))
    return float(angle) if score(float(angle)) > score(0) else 0.0


def deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
    angle = estimate_skew(image)
    if angle == 0:
        return image, angle
    corrected, _, _, _ = rotate(image, [], [], angle)
    return corrected, angle
