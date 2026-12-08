"""Deterministic photometric scan effects, with JPEG applied last."""

import cv2
import numpy as np
from numpy.random import Generator

PROBABILITIES = (
    ("gaussian", 0.5),
    ("salt_pepper", 0.2),
    ("gaussian_blur", 0.4),
    ("motion_blur", 0.15),
    ("brightness_contrast", 0.6),
    ("gamma", 0.3),
    ("illumination", 0.3),
    ("shadow", 0.1),
    ("paper", 0.3),
    ("resample", 0.3),
    ("binarize", 0.1),
)


def scan_noise(
    image: np.ndarray,
    rng: Generator,
    *,
    jpeg_probability: float = 0.5,
    require_effect: bool = True,
) -> tuple[np.ndarray, list[dict]]:
    if not 0 <= jpeg_probability <= 1:
        raise ValueError("JPEG probability must be between zero and one")
    effects = (*PROBABILITIES, ("jpeg", jpeg_probability))
    selected = [name for name, chance in effects if rng.random() < chance]
    while require_effect and not selected:
        selected = [name for name, chance in effects if rng.random() < chance]
    actions = []
    output = image.copy()
    for name in selected:
        output, meta = _apply(output, name, rng)
        actions.append({"effect": name, **meta})
    return output, actions


def jpeg(image: np.ndarray, rng: Generator) -> tuple[np.ndarray, dict]:
    quality = int(rng.integers(30, 91))
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise ValueError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), {"quality": quality}


def _uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def _apply(image: np.ndarray, name: str, rng: Generator) -> tuple[np.ndarray, dict]:
    height, width = image.shape[:2]
    if name == "gaussian":
        sigma = float(rng.uniform(2, 12))
        return _uint8(image + rng.normal(0, sigma, image.shape)), {"sigma": sigma}
    if name == "salt_pepper":
        fraction = float(rng.uniform(0.0005, 0.004))
        draw = rng.random((height, width))
        output = image.copy()
        output[draw < fraction / 2] = 0
        output[draw >= 1 - fraction / 2] = 255
        return output, {"fraction": fraction}
    if name == "gaussian_blur":
        kernel = int(rng.choice([3, 5]))
        sigma = float(rng.uniform(0.5, 1.5))
        output = cv2.GaussianBlur(image, (kernel, kernel), sigma)
        return output, {"kernel": kernel, "sigma": sigma}
    if name == "motion_blur":
        length = int(rng.integers(3, 8))
        angle = float(rng.uniform(0, 180))
        return _motion_blur(image, length, angle), {"length": length, "angle": angle}
    if name == "brightness_contrast":
        alpha, beta = float(rng.uniform(0.7, 1.3)), float(rng.uniform(-25, 25))
        return _uint8(image * alpha + beta), {"alpha": alpha, "beta": beta}
    if name == "gamma":
        gamma = float(rng.uniform(0.7, 1.5))
        lookup = _uint8(255 * (np.arange(256) / 255) ** gamma)
        return cv2.LUT(image, lookup), {"gamma": gamma}
    if name == "illumination":
        grid = rng.uniform(0.8, 1.1, (3, 3))
        field = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        return _uint8(image * field[:, :, None]), {"grid": grid.tolist()}
    if name == "shadow":
        return _shadow(image, rng)
    if name == "paper":
        strength = float(rng.uniform(0.03, 0.08))
        grain = cv2.GaussianBlur(rng.standard_normal((height, width)), (5, 5), 1)
        return _uint8(image + 255 * strength * grain[..., None]), {"strength": strength}
    if name == "resample":
        scale = float(rng.uniform(0.5, 0.9))
        reduced = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(image, reduced, interpolation=cv2.INTER_CUBIC)
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC), {
            "scale": scale
        }
    if name == "binarize":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        threshold, mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB), {"threshold": threshold}
    if name == "jpeg":
        return jpeg(image, rng)
    raise ValueError(f"Unsupported scan effect: {name}")


def _motion_blur(image: np.ndarray, length: int, angle: float) -> np.ndarray:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1
    center = ((length - 1) / 2, (length - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (length, length))
    return cv2.filter2D(image, -1, kernel / kernel.sum())


def _shadow(image: np.ndarray, rng: Generator) -> tuple[np.ndarray, dict]:
    height, width = image.shape[:2]
    edge = rng.uniform(0.15, 0.85, size=2)
    polygon = np.array(
        [
            [0, 0],
            [round(width * edge[0]), 0],
            [round(width * edge[1]), height],
            [0, height],
        ],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, polygon, 1)
    factor = float(rng.uniform(0.7, 0.9))
    output = _uint8(image * (1 - mask[..., None] * (1 - factor)))
    return output, {"factor": factor, "polygon": polygon.tolist()}
