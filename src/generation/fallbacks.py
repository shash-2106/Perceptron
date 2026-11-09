"""OpenCV adverse-condition transforms for existing labelled images.

These transforms are image-space approximations, not physically accurate
weather simulation. They preserve image geometry. Labels can therefore be
copied as *candidates*, but must be visually reviewed before training.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.generation.procedural import ProceduralScenarioGenerator



RNG = np.random.Generator
Transform = Callable[[np.ndarray, RNG], np.ndarray]


def _fog(image: np.ndarray, rng: RNG) -> np.ndarray:
    h, w = image.shape[:2]
    haze = np.full_like(image, 235, dtype=np.uint8)
    mask = rng.normal(0.78, 0.08, (h, w)).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), max(3, min(h, w) / 12))
    mask = np.clip(mask, 0.45, 1.0)[..., None]
    strength = 0.35
    blended = image.astype(np.float32) * (1 - strength * mask) + haze.astype(np.float32) * (strength * mask)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _rain(image: np.ndarray, rng: RNG) -> np.ndarray:
    h, w = image.shape[:2]
    overlay = np.zeros_like(image)
    count = max(30, int(h * w * 0.12 / 180))
    for _ in range(count):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        length = int(rng.integers(8, max(10, h // 18)))
        cv2.line(overlay, (x, y), (max(0, x - 3), min(h - 1, y + length)), (190, 195, 200), 1)
    overlay = cv2.GaussianBlur(overlay, (3, 3), 0.5)
    return cv2.addWeighted(image, 1.0, overlay, 0.35, 0)


def _low_light(image: np.ndarray, rng: RNG) -> np.ndarray:
    del rng  # deterministic transform; same input always gives same output
    gamma = 1.8
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    dark = cv2.LUT(image, table)
    return cv2.convertScaleAbs(dark, alpha=0.88, beta=-8)


def _blur(image: np.ndarray, rng: RNG) -> np.ndarray:
    del rng
    return cv2.GaussianBlur(image, (9, 9), 0)


def _brightness(image: np.ndarray, rng: RNG) -> np.ndarray:
    del rng
    return cv2.convertScaleAbs(image, alpha=1.15, beta=18)


def _snow(image: np.ndarray, rng: RNG) -> np.ndarray:
    h, w = image.shape[:2]
    overlay = image.copy()
    count = max(20, int(h * w * 0.0015))
    for _ in range(count):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        radius = int(rng.integers(1, 3))
        cv2.circle(overlay, (x, y), radius, (235, 240, 245), -1)
    return cv2.addWeighted(image, 0.88, overlay, 0.32, 0)


def _motion_blur(image: np.ndarray, rng: RNG) -> np.ndarray:
    del rng
    kernel_size = 11
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def _contrast(image: np.ndarray, rng: RNG) -> np.ndarray:
    del rng
    return cv2.convertScaleAbs(image, alpha=0.65, beta=0)


TRANSFORMS: dict[str, Transform] = {
    "fog": _fog,
    "rain": _rain,
    "low_light": _low_light,
    "blur": _blur,
    "brightness": _brightness,
    "contrast": _contrast,
    "snow": _snow,
    "motion_blur": _motion_blur,
}

ALIASES = {
    "dark": "low_light", "night": "low_light", "dim": "low_light",
    "motion blur": "motion_blur", "defocus": "blur", "haze": "fog",
    "overcast": "brightness", "bright sunlight": "brightness",
    "low contrast": "contrast",
}


def infer_transformation(prompt: str) -> str:
    text = prompt.lower().replace("-", " ").replace("_", " ")
    for alias, effect in ALIASES.items():
        if alias in text:
            return effect
    for effect in TRANSFORMS:
        if effect.replace("_", " ") in text:
            return effect
    if any(word in text for word in ("adverse", "weather", "challenging", "degraded")):
        return "fog"
    raise ValueError("Could not infer an OpenCV transform from prompt; pass transformation= explicitly.")


def apply_transformation(
    image_path: str | Path,
    output_path: str | Path,
    transformation: str,
    *,
    seed: int | None = None,
) -> Path:
    """Apply one named transform and save the output; seed controls stochastic effects."""
    effect = transformation.lower().strip()
    if effect not in TRANSFORMS:
        raise ValueError(f"Unknown transformation {effect!r}. Available: {sorted(TRANSFORMS)}")
    source = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(f"Could not read source image: {image_path}")
    rng = np.random.default_rng(seed)
    transformed = TRANSFORMS[effect](source, rng)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), transformed):
        raise IOError(f"Failed to write transformed image: {destination}")
    return destination
"""
Procedural Corruptions & Degraded Visual Simulation Fallbacks.
Provides local, zero-cost, deterministic adverse weather and industrial defect corruptions.
Backward-compatible wrapper around ProceduralScenarioGenerator.
"""

class ProceduralFallback:
    """
    Backward-compatible wrapper for ProceduralScenarioGenerator.
    Applies standard atmospheric and sensor corruptions to driving / PCB images.
    """

    def __init__(self):
        self.generator = ProceduralScenarioGenerator()

    def apply_fog(self, image_path: str, severity: float = 0.5) -> str:
        """Apply atmospheric light scattering simulation."""
        res = self.generator.generate(image_path=image_path, condition="fog", domain="driving", severity=severity)
        return res["output_image"]

    def apply_rain(self, image_path: str, severity: float = 0.5) -> str:
        """Apply rain streak and water droplet simulation."""
        res = self.generator.generate(image_path=image_path, condition="rain", domain="driving", severity=severity)
        return res["output_image"]

    def apply_lowlight(self, image_path: str, severity: float = 0.5) -> str:
        """Apply non-linear low-illumination attenuation."""
        res = self.generator.generate(image_path=image_path, condition="low light", domain="driving", severity=severity)
        return res["output_image"]

    def apply_pcb_lighting(self, image_path: str, severity: float = 0.5) -> str:
        """Apply non-uniform inspection lighting variation."""
        res = self.generator.generate(image_path=image_path, condition="lighting variations", domain="pcb", severity=severity)
        return res["output_image"]

    def apply_pcb_reflection(self, image_path: str, severity: float = 0.5) -> str:
        """Apply specular glint and metallic reflection."""
        res = self.generator.generate(image_path=image_path, condition="reflections", domain="pcb", severity=severity)
        return res["output_image"]

    def apply_pcb_blur(self, image_path: str, severity: float = 0.5) -> str:
        """Apply optical defocus blur."""
        res = self.generator.generate(image_path=image_path, condition="blur", domain="pcb", severity=severity)
        return res["output_image"]

    def apply_pcb_occlusion(self, image_path: str, severity: float = 0.5) -> str:
        """Apply particulate contamination."""
        res = self.generator.generate(image_path=image_path, condition="occlusion", domain="pcb", severity=severity)
        return res["output_image"]
