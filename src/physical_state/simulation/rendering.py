"""Small, deterministic image-synthesis helpers (float32 images in [0, 1]).

All randomness is passed in as a ``numpy.random.Generator``; nothing here touches
global random state.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


@lru_cache(maxsize=8)
def pixel_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-coordinate grids (xs, ys), each float32 [size, size]. Treat as read-only."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    xs.setflags(write=False)
    ys.setflags(write=False)
    return xs, ys


def smooth_noise(rng: np.random.Generator, size: int, sigma_x: float, sigma_y: float | None = None) -> np.ndarray:
    """Zero-mean, unit-variance Gaussian-filtered noise (anisotropic if sigma_y differs)."""
    noise = rng.standard_normal((size, size)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=float(sigma_x), sigmaY=float(sigma_y or sigma_x),
                             borderType=cv2.BORDER_REFLECT)
    std = float(noise.std())
    return (noise - noise.mean()) / (std if std > 1e-8 else 1.0)


def gaussian_blob(size: int, cx: float, cy: float, sx: float, sy: float | None = None, angle: float = 0.0) -> np.ndarray:
    xs, ys = pixel_grid(size)
    sy = sx if sy is None else sy
    dx, dy = xs - cx, ys - cy
    c, s = np.cos(angle), np.sin(angle)
    u = (c * dx + s * dy) / max(sx, 1e-3)
    v = (-s * dx + c * dy) / max(sy, 1e-3)
    return np.exp(-0.5 * (u * u + v * v)).astype(np.float32)


def line_mask(size: int, points: np.ndarray | list, thickness: float = 1.0, supersample: int = 4,
              closed: bool = False) -> np.ndarray:
    """Anti-aliased polyline coverage mask in [0, 1]."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros((size, size), np.float32)
    canvas = np.zeros((size * supersample, size * supersample), np.uint8)
    scaled = np.round(pts * supersample + (supersample - 1) / 2).astype(np.int32)
    cv2.polylines(canvas, [scaled], closed, 255, thickness=max(1, int(round(thickness * supersample))),
                  lineType=cv2.LINE_AA)
    return cv2.resize(canvas.astype(np.float32) / 255.0, (size, size), interpolation=cv2.INTER_AREA)


def segments_mask(size: int, segments: list[np.ndarray], thickness: float = 1.0, supersample: int = 4) -> np.ndarray:
    """Coverage mask of many separate segments drawn on one canvas (fast for rain streaks)."""
    canvas = np.zeros((size * supersample, size * supersample), np.uint8)
    polylines = [np.round(np.asarray(s) * supersample + (supersample - 1) / 2).astype(np.int32) for s in segments]
    if polylines:
        cv2.polylines(canvas, polylines, False, 255, thickness=max(1, int(round(thickness * supersample))),
                      lineType=cv2.LINE_AA)
    return cv2.resize(canvas.astype(np.float32) / 255.0, (size, size), interpolation=cv2.INTER_AREA)


def polygon_mask(size: int, points: np.ndarray | list, supersample: int = 4) -> np.ndarray:
    canvas = np.zeros((size * supersample, size * supersample), np.uint8)
    scaled = np.round(np.asarray(points, dtype=np.float64) * supersample + (supersample - 1) / 2).astype(np.int32)
    cv2.fillPoly(canvas, [scaled], 255, lineType=cv2.LINE_AA)
    return cv2.resize(canvas.astype(np.float32) / 255.0, (size, size), interpolation=cv2.INTER_AREA)


def irregular_polygon(cx: float, cy: float, radius: float, rng: np.random.Generator, *, points: int = 14,
                      roughness: float = 0.35, aspect: float = 1.0, angle: float = 0.0) -> np.ndarray:
    """Star-shaped irregular outline (tears, chips, spalls)."""
    theta = np.linspace(0, 2 * np.pi, points, endpoint=False)
    radii = radius * (1 + roughness * rng.uniform(-1, 1, points))
    x, y = radii * np.cos(theta) * aspect, radii * np.sin(theta)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1)


def motion_blur(image: np.ndarray, length: float, angle: float) -> np.ndarray:
    if length < 1.5:
        return image
    k = int(np.ceil(length)) | 1
    kernel = np.zeros((k, k), np.float32)
    centre = k // 2
    dx, dy = np.cos(angle) * (length - 1) / 2, np.sin(angle) * (length - 1) / 2
    cv2.line(kernel, (int(round(centre - dx)), int(round(centre - dy))),
             (int(round(centre + dx)), int(round(centre + dy))), 1.0, 1, cv2.LINE_AA)
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT)


def warp_affine(image: np.ndarray, matrix: np.ndarray, *, is_mask: bool = False, replicate: bool = False
                ) -> np.ndarray:
    """``replicate`` extends edge pixels (use when reflecting would duplicate the object)."""
    height, width = image.shape[:2]
    if is_mask:
        border = cv2.BORDER_CONSTANT
    else:
        border = cv2.BORDER_REPLICATE if replicate else cv2.BORDER_REFLECT
    return cv2.warpAffine(image, matrix.astype(np.float32), (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=border, borderValue=0)


def remap(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, *, is_mask: bool = False) -> np.ndarray:
    return cv2.remap(image, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT if is_mask else cv2.BORDER_REFLECT, borderValue=0)


def to_gray(image: np.ndarray) -> np.ndarray:
    return image @ LUMA


def to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)


def blend(image: np.ndarray, colour: np.ndarray | list, alpha: np.ndarray) -> np.ndarray:
    """Alpha-blend a flat colour into ``image`` with a per-pixel alpha map."""
    alpha3 = np.clip(alpha, 0.0, 1.0)[..., None]
    return image * (1 - alpha3) + np.asarray(colour, np.float32)[None, None, :] * alpha3
