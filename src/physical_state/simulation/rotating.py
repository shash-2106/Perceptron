"""Demonstration 2: rotating mechanical component (disc / hub) seen by a free-running camera.

The component is drawn in its own coordinates and rotated into each frame, so a
defect moves with the part (as it physically would) while lighting, occluders
and the camera stay fixed. The reference image is a healthy part at angle 0, so
frames are not pixel-aligned with the reference. Comparing them needs real
understanding rather than subtraction.

Deliberate confounders:
* surface_appearance  oil sheen / dust film / machining marks on the part → look like corrosion or cracks
* occlusion           a guard or cable edge cutting the rim → looks like a chip
* bolt holes          dark circles that are part of the design → look like pitting
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.physical_state.core.schemas import DefectType, ScenarioSpec
from src.physical_state.simulation.base import ObservationPlan, ScenarioAdapter
from src.physical_state.simulation.rendering import (
    blend,
    gaussian_blob,
    line_mask,
    motion_blur,
    pixel_grid,
    polygon_mask,
    smooth_noise,
    warp_affine,
)


@dataclass
class RotatingScene:
    metal: np.ndarray
    background: np.ndarray
    radius: float
    hub: float
    bolts: list[tuple[float, float]]
    theta0: float
    step: float
    defect_type: DefectType
    final_severity: float
    geometry: dict[str, Any]


def _wrap(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


class RotatingSimulator(ScenarioAdapter):
    environment = "rotating"
    supported_conditions = ("rotation_speed", "viewpoint", "illumination", "vibration", "occlusion",
                            "surface_appearance")

    def _polar(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = pixel_grid(size)
        c = (size - 1) / 2
        return np.hypot(xs - c, ys - c), np.arctan2(ys - c, xs - c)

    # ---------------------------------------------------------------- world

    def build_scene(self, spec: ScenarioSpec, rng: np.random.Generator, defect_rng: np.random.Generator) -> RotatingScene:
        size = spec.image_size
        r, phi = self._polar(size)
        base = np.array([0.62, 0.63, 0.66], np.float32) + rng.uniform(-0.05, 0.05, 3).astype(np.float32)
        rings = 0.045 * np.sin(2 * np.pi * r / rng.uniform(2.2, 3.2) + rng.uniform(0, 2 * np.pi))
        metal = base[None, None, :] * (1 + rings + 0.03 * smooth_noise(rng, size, 0.8))[..., None]
        background = np.array([0.13, 0.13, 0.15], np.float32)[None, None, :] * (
            1 + 0.15 * smooth_noise(rng, size, 3.0))[..., None]
        radius, hub = 0.42 * size, 0.13 * size
        bolt_phase = rng.uniform(0, 2 * np.pi)
        bolts = [(0.27 * size, bolt_phase + k * np.pi / 3) for k in range(6)]

        state = spec.physical_state
        u, v = state.location
        alpha = 2 * np.pi * v
        geometry: dict[str, Any] = {"alpha": alpha, "rho": (0.5 + 0.45 * u) * radius}
        if state.defect_type is DefectType.LINEAR:
            n = 8
            geometry["steps"] = np.linspace(0, 1, n)
            geometry["wiggle"] = np.cumsum(defect_rng.normal(0, 0.03, n))
            geometry["length"] = radius * defect_rng.uniform(0.35, 0.6)
        elif state.defect_type is DefectType.MATERIAL_LOSS:
            geometry["chip_radius"] = size * defect_rng.uniform(0.06, 0.09)
        elif state.defect_type is DefectType.AREA:
            geometry["sx"] = size * defect_rng.uniform(0.07, 0.11)
            geometry["sy"] = size * defect_rng.uniform(0.05, 0.08)
            geometry["texture"] = smooth_noise(defect_rng, size, 1.2)
        elif state.defect_type is DefectType.DEFORMATION:
            geometry["width"] = defect_rng.uniform(0.25, 0.45)
        return RotatingScene(metal.astype(np.float32), background.astype(np.float32), radius, hub, bolts,
                             rng.uniform(0, 2 * np.pi), rng.uniform(0.35, 0.8), state.defect_type,
                             state.severity, geometry)

    def plan_conditions(self, spec: ScenarioSpec, rng: np.random.Generator) -> dict[str, dict[str, Any]]:
        size = spec.image_size
        return {
            "illumination": {"sign": self.sign_param(spec, "illumination", rng), "angle": rng.uniform(0, 2 * np.pi)},
            "viewpoint": {"axis": rng.uniform(0, np.pi), "rotate": rng.uniform(-1, 1), "dx": rng.uniform(-1, 1),
                          "dy": rng.uniform(-1, 1)},
            "occlusion": {"angle": rng.uniform(0, np.pi), "offset": rng.uniform(-0.3, 0.3) * size},
            "surface_appearance": {"rho": rng.uniform(0.45, 0.85), "alpha": rng.uniform(0, 2 * np.pi),
                                   "kind": int(rng.integers(0, 3))},
        }

    def angle_at(self, scene: RotatingScene, frame: int | None, plan: ObservationPlan) -> float:
        if frame is None:
            return 0.0
        angle = scene.theta0
        for k in range(frame + 1):
            angle += scene.step * (1 + 1.5 * plan.intensity("rotation_speed", k))
        return float(angle)

    def _object_image(self, scene: RotatingScene, severity: float, appearance: float, plan: ObservationPlan
                      ) -> tuple[np.ndarray, np.ndarray]:
        size = scene.metal.shape[0]
        r, phi = self._polar(size)
        c = (size - 1) / 2
        g = scene.geometry
        progress = min(1.0, severity / max(scene.final_severity, 1e-6)) if severity > 0 else 0.0
        edge = np.full_like(r, scene.radius)
        defect_mask = np.zeros((size, size), np.float32)
        if severity > 0 and scene.defect_type is DefectType.DEFORMATION:
            bump = np.exp(-0.5 * (_wrap(phi - g["alpha"]) / g["width"]) ** 2)
            edge = scene.radius * (1 + 0.14 * severity * bump)
            defect_mask = ((bump > 0.3) & (r > scene.radius * 0.8) & (r < edge + 1)).astype(np.float32)
        disc = np.clip(edge - r + 0.5, 0, 1)
        image = scene.background * (1 - disc)[..., None] + scene.metal * disc[..., None]
        hub = np.clip(scene.hub - r + 0.5, 0, 1)
        image = blend(image, [0.38, 0.38, 0.41], hub)
        xs, ys = pixel_grid(size)
        for bolt_r, bolt_a in scene.bolts:
            bx, by = c + bolt_r * np.cos(bolt_a), c + bolt_r * np.sin(bolt_a)
            hole = np.clip(0.035 * size - np.hypot(xs - bx, ys - by) + 0.5, 0, 1)
            image = blend(image, [0.08, 0.08, 0.09], hole)
        marker = line_mask(size, [[c + scene.hub, c], [c + 0.23 * size, c]], thickness=1.4)
        image = blend(image, [0.92, 0.92, 0.88], marker)

        if severity > 0:
            if scene.defect_type is DefectType.DEFORMATION:
                bump = np.exp(-0.5 * (_wrap(phi - g["alpha"]) / g["width"]) ** 2)
                band = bump * np.clip(1 - np.abs(r - scene.radius * 0.93) / (0.08 * size), 0, 1) * disc
                image = image * (1 + 0.35 * severity * band)[..., None]
            elif scene.defect_type is DefectType.LINEAR:
                length = g["length"] * (0.35 + 0.65 * progress)
                radii = scene.radius * 0.97 - g["steps"] * length
                angles = g["alpha"] + g["wiggle"]
                points = np.stack([c + radii * np.cos(angles), c + radii * np.sin(angles)], 1)
                crack = line_mask(size, points, thickness=1.0) * disc
                image = image * (1 - (0.35 + 0.5 * severity) * crack)[..., None]
                defect_mask = crack
            elif scene.defect_type is DefectType.MATERIAL_LOSS:
                chip_r = g["chip_radius"] * (0.35 + 0.65 * progress)
                cx, cy = c + scene.radius * np.cos(g["alpha"]), c + scene.radius * np.sin(g["alpha"])
                chip =np.clip(chip_r - np.hypot(xs - cx, ys - cy) + 0.5, 0, 1) * disc
                image = image * (1 - chip)[..., None] + scene.background * chip[..., None]
                defect_mask = chip
            elif scene.defect_type is DefectType.AREA:
                scale = 0.5 + 0.5 * progress
                bx, by = c + g["rho"] * np.cos(g["alpha"]), c + g["rho"] * np.sin(g["alpha"])
                blob = gaussian_blob(size, bx, by, g["sx"] * scale, g["sy"] * scale, g["alpha"])
                rust = np.clip((blob * (1 + 0.5 * g["texture"]) - 0.3) * 2.5, 0, 1) * disc
                image = blend(image, [0.46, 0.27, 0.13], rust * (0.3 + 0.55 * severity))
                defect_mask = rust

        if appearance > 0:  # oil sheen / dust film / machining marks: on the part, but not damage
            sa = plan.params.get("surface_appearance", {})
            rho, alpha, kind = sa.get("rho", 0.6) * scene.radius, sa.get("alpha", 0.0), sa.get("kind", 0)
            sx, sy = c + rho * np.cos(alpha), c + rho * np.sin(alpha)
            if kind == 0:   # iridescent oil sheen
                film = gaussian_blob(size, sx, sy, 0.1 * size, 0.06 * size, alpha) * disc
                image = image + (0.35 * appearance * film)[..., None] * np.array([0.6, 0.45, 1.0], np.float32)
            elif kind == 1:  # dust / grime film, brownish like corrosion but smooth and lighter
                film = gaussian_blob(size, sx, sy, 0.09 * size, 0.07 * size, alpha) * disc
                image = blend(image, [0.55, 0.45, 0.33], film * 0.6 * appearance)
            else:  # machining marks: short bright tangential arcs, like cracks but bright and regular
                arcs = np.zeros((size, size), np.float32)
                for k in range(3):
                    angles = alpha + np.linspace(-0.25, 0.25, 6)
                    radius = rho + (k - 1) * 2.0
                    arcs = np.maximum(arcs, line_mask(size, np.stack(
                        [c + radius * np.cos(angles), c + radius * np.sin(angles)], 1), thickness=0.9))
                image = image + (0.45 * appearance * arcs * disc)[..., None]
        return np.clip(image, 0, 1).astype(np.float32), defect_mask.astype(np.float32)

    def render_object(self, scene: RotatingScene, severity: float, frame: int | None, plan: ObservationPlan
                      ) -> tuple[np.ndarray, np.ndarray]:
        size = scene.metal.shape[0]
        appearance = plan.intensity("surface_appearance", frame)
        key = (round(severity, 6), round(appearance, 6), id(plan) if appearance > 0 else 0)
        cache = scene.geometry.setdefault("_object_cache", {})
        if key not in cache:  # the same object state is re-rotated many times per sequence
            cache[key] = self._object_image(scene, severity, appearance, plan)
        image, mask = cache[key]
        angle = self.angle_at(scene, frame, plan)
        speed = plan.intensity("rotation_speed", frame)
        span = 0.0 if frame is None else scene.step * 1.2 * speed
        offsets = [0.0] if span < 0.05 else np.linspace(-span / 2, span / 2, 5)
        c = (size - 1) / 2
        rotated_images, rotated_masks = [], []
        for offset in offsets:
            matrix = cv2.getRotationMatrix2D((c, c), float(np.degrees(angle + offset)), 1.0)
            rotated_images.append(warp_affine(image, matrix, replicate=True))
            rotated_masks.append(warp_affine(mask, matrix, is_mask=True))
        return np.mean(rotated_images, axis=0).astype(np.float32), np.mean(rotated_masks, axis=0).astype(np.float32)

    # ---------------------------------------------------------------- observation

    def apply_conditions(self, image: np.ndarray, mask: np.ndarray, plan: ObservationPlan, frame: int,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        size = image.shape[0]
        c = (size - 1) / 2
        xs, ys = pixel_grid(size)
        occlusion = np.zeros((size, size), np.float32)

        i = plan.intensity("viewpoint", frame)
        if i > 0:
            axis = plan.param("viewpoint", "axis")
            squash = 1 - 0.45 * i
            ca, sa = np.cos(axis), np.sin(axis)
            rotation = np.array([[ca, -sa], [sa, ca]])
            linear = rotation @ np.diag([1.0, squash]) @ rotation.T
            tilt = np.radians(12 * i * plan.param("viewpoint", "rotate"))
            linear = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]]) @ linear
            shift = np.array([plan.param("viewpoint", "dx"), plan.param("viewpoint", "dy")]) * 3 * i
            matrix = np.hstack([linear, (np.array([c, c]) - linear @ np.array([c, c]) + shift)[:, None]])
            image, mask = warp_affine(image, matrix, replicate=True), warp_affine(mask, matrix, is_mask=True)

        i = plan.intensity("vibration", frame)
        if i > 0:
            dx, dy = rng.normal(0, 2.5 * i, 2)
            shift = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
            angle = rng.uniform(0, np.pi)
            image = motion_blur(warp_affine(image, shift, replicate=True), 1 + 7 * i, angle)
            mask = motion_blur(warp_affine(mask, shift, is_mask=True), 1 + 7 * i, angle)

        i = plan.intensity("illumination", frame)
        if i > 0:
            angle = plan.param("illumination", "angle")
            gradient = 1 + 0.6 * i * ((xs / size - 0.5) * np.cos(angle) + (ys / size - 0.5) * np.sin(angle))
            image = image * (gradient * (1 + plan.param("illumination", "sign") * 0.6 * i))[..., None]

        i = plan.intensity("occlusion", frame)
        if i > 0:
            angle, offset = plan.param("occlusion", "angle"), plan.param("occlusion", "offset")
            width = (0.08 + 0.3 * i) * size
            normal = np.array([np.cos(angle + np.pi / 2), np.sin(angle + np.pi / 2)])
            direction = np.array([np.cos(angle), np.sin(angle)])
            centre = np.array([c, c]) + normal * offset
            corners = [centre + direction * size - normal * width / 2, centre + direction * size + normal * width / 2,
                       centre - direction * size + normal * width / 2, centre - direction * size - normal * width / 2]
            bar = polygon_mask(size, corners)
            occlusion = bar
            image = blend(image, [0.22, 0.2, 0.18], bar)
            edge = np.clip(bar - cv2.erode(bar, np.ones((3, 3), np.uint8)), 0, 1)
            image = image + (0.12 * edge)[..., None]
        return np.clip(image, 0, 1).astype(np.float32), mask.astype(np.float32), occlusion.astype(np.float32)

    def sensor_sigma(self, plan: ObservationPlan, frame: int) -> float:
        return 0.012

    def context_at(self, plan: ObservationPlan, frame: int, rng: np.random.Generator) -> dict[str, float]:
        sign = plan.param("illumination", "sign", 1.0)
        return {
            "rotation_speed": 0.3 + 0.7 * plan.intensity("rotation_speed", frame) + rng.normal(0, 0.04),
            "vibration_level": 0.05 + 0.9 * plan.intensity("vibration", frame) + rng.normal(0, 0.05),
            "ambient_light": 1 + sign * 0.6 * plan.intensity("illumination", frame) + rng.normal(0, 0.05),
        }
