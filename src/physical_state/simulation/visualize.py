"""Contact sheets for visually inspecting simulator output."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.physical_state.simulation.base import RenderedSample


def upscale(image: np.ndarray, factor: int) -> np.ndarray:
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def mask_overlay(frame: np.ndarray, mask: np.ndarray, colour=(255, 40, 40)) -> np.ndarray:
    overlay = frame.astype(np.float32).copy()
    alpha = np.clip(mask, 0, 1)[..., None] * 0.6
    overlay = overlay * (1 - alpha) + np.array(colour, np.float32) * alpha
    return overlay.astype(np.uint8)


def sample_strip(sample: RenderedSample, *, factor: int = 3, with_clean: bool = True, with_mask: bool = True
                 ) -> np.ndarray:
    """Rows: observed frames (reference first) / nominal-observation frames / defect mask overlay."""
    gap = np.full((sample.reference.shape[0], 2, 3), 255, np.uint8)

    def row(images: list[np.ndarray]) -> np.ndarray:
        parts = []
        for image in images:
            parts.extend([image, gap])
        return np.concatenate(parts[:-1], axis=1)

    blank = np.full_like(sample.reference, 255)
    rows = [row([sample.reference, *sample.frames])]
    if with_clean:
        rows.append(row([blank, *sample.clean_frames]))
    if with_mask:
        rows.append(row([blank, *[mask_overlay(f, m) for f, m in zip(sample.frames, sample.masks)]]))
    separator = np.full((2, rows[0].shape[1], 3), 255, np.uint8)
    stacked = [rows[0]]
    for extra in rows[1:]:
        stacked.extend([separator, extra])
    return upscale(np.concatenate(stacked, axis=0), factor)


def save_contact_sheet(samples: list[RenderedSample], path: str | Path, *, factor: int = 3,
                       labels: list[str] | None = None) -> Path:
    strips = []
    for index, sample in enumerate(samples):
        strip = sample_strip(sample, factor=factor)
        header = np.full((18, strip.shape[1], 3), 255, np.uint8)
        text = labels[index] if labels else sample.spec.sample_id()
        cv2.putText(header, text[:140], (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        strips.extend([header, strip, np.full((8, strip.shape[1], 3), 255, np.uint8)])
    width = max(s.shape[1] for s in strips)
    padded = [np.pad(s, ((0, 0), (0, width - s.shape[1]), (0, 0)), constant_values=255) for s in strips]
    sheet = np.concatenate(padded, axis=0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return path
