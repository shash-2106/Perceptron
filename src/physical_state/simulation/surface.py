"""Demonstration 1: dynamic industrial surface (moving web / conveyor material).

The camera is triggered by the line encoder once per belt revolution, so the
same material segment is imaged in every frame. Surface speed therefore shows
up as motion blur and registration jitter, not as the defect leaving the view.

Deliberate confounders (observation effects that resemble damage):
* reflections            fixed specular glint streaks → look like scratches
* illumination_direction gradient + bright/dark hotspot dipole → looks like a dent
* exposure / intensity   global appearance change → generic "something changed"
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.physical_state.core.schemas import DefectType, ScenarioSpec
from src.physical_state.simulation.base import BASE_SENSOR_SIGMA, ObservationPlan, ScenarioAdapter
from src.physical_state.simulation.rendering import (
    blend,
    gaussian_blob,
    irregular_polygon,
    line_mask,
    motion_blur,
    pixel_grid,
    polygon_mask,
    smooth_noise,
    warp_affine,
)


@dataclass
class SurfaceScene:
    albedo: np.ndarray
    light: tuple[float, float]
    defect_type: DefectType
    final_severity: float
    geometry: dict[str, Any]


class SurfaceSimulator(ScenarioAdapter):
    environment = "surface"
    supported_conditions = ("illumination_intensity", "illumination_direction", "surface_speed",
                            "reflections", "exposure", "sensor_noise")

    # ---------------------------------------------------------------- world

    def build_scene(self, spec: ScenarioSpec, rng: np.random.Generator, defect_rng: np.random.Generator) -> SurfaceScene:
        size = spec.image_size
        base = np.array([0.55, 0.56, 0.58], np.float32) + rng.uniform(-0.06, 0.06, 3).astype(np.float32)
        streak = smooth_noise(rng, size, sigma_x=size * 0.15, sigma_y=0.6)
        fine = smooth_noise(rng, size, 0.7)
        albedo = base[None, None, :] * (1 + 0.07 * streak + 0.035 * fine)[..., None]
        light_angle = rng.uniform(0, 2 * np.pi)

        state = spec.physical_state
        u, v = state.location
        cx, cy = (0.2 + 0.6 * u) * size, (0.2 + 0.6 * v) * size
        geometry: dict[str, Any] = {"cx": cx, "cy": cy, "angle": state.orientation}
        if state.defect_type is DefectType.LINEAR:
            n = 9
            geometry["t"] = np.linspace(-0.5, 0.5, n)
            geometry["offsets"] = np.cumsum(defect_rng.normal(0, 0.35, n))
            geometry["length"] = size * defect_rng.uniform(0.3, 0.55)
        elif state.defect_type is DefectType.MATERIAL_LOSS:
            geometry["outline"] = irregular_polygon(0, 0, 1.0, defect_rng, points=14, roughness=0.4,
                                                    aspect=2.2, angle=state.orientation)
            geometry["radius"] = size * defect_rng.uniform(0.06, 0.09)
        elif state.defect_type is DefectType.AREA:
            geometry["sx"] = size * defect_rng.uniform(0.08, 0.14)
            geometry["sy"] = size * defect_rng.uniform(0.06, 0.11)
            geometry["texture"] = smooth_noise(defect_rng, size, 1.5)
        elif state.defect_type is DefectType.DEFORMATION:
            geometry["sigma"] = size * defect_rng.uniform(0.08, 0.12)
        return SurfaceScene(albedo.astype(np.float32), (float(np.cos(light_angle)), float(np.sin(light_angle))),
                            state.defect_type, state.severity, geometry)

    def plan_conditions(self, spec: ScenarioSpec, rng: np.random.Generator) -> dict[str, dict[str, Any]]:
        size, length = spec.image_size, spec.sequence_length
        glints = []
        for _ in range(int(rng.integers(1, 4))):
            gx, gy = rng.uniform(0.15, 0.85, 2) * size
            angle = rng.uniform(0, np.pi)
            half = size * rng.uniform(0.12, 0.3)
            glints.append([[gx - half * np.cos(angle), gy - half * np.sin(angle)],
                           [gx + half * np.cos(angle), gy + half * np.sin(angle)]])
        hotspot_angle = rng.uniform(0, 2 * np.pi)
        return {
            "illumination_intensity": {"sign": self.sign_param(spec, "illumination_intensity", rng)},
            "illumination_direction": {
                "angle": rng.uniform(0, 2 * np.pi), "hx": rng.uniform(0.25, 0.75) * size,
                "hy": rng.uniform(0.25, 0.75) * size, "dipole_angle": hotspot_angle,
            },
            "reflections": {"glints": glints},
            "surface_speed": {"jitter": rng.uniform(-1, 1, length).tolist()},
            "exposure": {"sign": self.sign_param(spec, "exposure", rng)},
        }

    def render_object(self, scene: SurfaceScene, severity: float, frame: int | None, plan: ObservationPlan
                      ) -> tuple[np.ndarray, np.ndarray]:
        size = scene.albedo.shape[0]
        image = scene.albedo.copy()
        mask = np.zeros((size, size), np.float32)
        if severity <= 0:
            return image, mask
        g = scene.geometry
        progress = min(1.0, severity / max(scene.final_severity, 1e-6))
        if scene.defect_type is DefectType.LINEAR:
            length = g["length"] * (0.45 + 0.55 * progress)
            c, s = np.cos(g["angle"]), np.sin(g["angle"])
            xs = g["cx"] + g["t"] * length * c - g["offsets"] * s
            ys = g["cy"] + g["t"] * length * s + g["offsets"] * c
            groove = line_mask(size, np.stack([xs, ys], 1), thickness=1.0)
            edge = line_mask(size, np.stack([xs - s, ys + c], 1), thickness=0.8)
            image = image * (1 - (0.2 + 0.5 * severity) * groove)[..., None] + (0.22 * severity * edge)[..., None]
            mask = np.maximum(groove, edge)
        elif scene.defect_type is DefectType.MATERIAL_LOSS:
            radius = g["radius"] * (0.35 + 0.65 * progress)
            outline = g["outline"] * radius + np.array([g["cx"], g["cy"]])
            hole = polygon_mask(size, outline)
            rim = line_mask(size, outline, thickness=0.8, closed=True)
            image = blend(image, [0.07, 0.06, 0.06], hole * (0.55 + 0.45 * severity))
            image = image + (0.15 * severity * rim * (1 - hole))[..., None]
            mask = np.maximum(hole, rim)
        elif scene.defect_type is DefectType.AREA:
            scale = 0.5 + 0.5 * progress
            blob = gaussian_blob(size, g["cx"], g["cy"], g["sx"] * scale, g["sy"] * scale, g["angle"])
            stain = np.clip((blob * (1 + 0.45 * g["texture"]) - 0.3) * 2.5, 0, 1)
            image = blend(image, [0.38, 0.27, 0.14], stain * (0.25 + 0.6 * severity))
            mask = stain
        elif scene.defect_type is DefectType.DEFORMATION:
            blob = gaussian_blob(size, g["cx"], g["cy"], g["sigma"])
            gy, gx = np.gradient(blob)
            peak = 1.0 / (g["sigma"] * np.sqrt(np.e))
            shade = (gx * scene.light[0] + gy * scene.light[1]) / peak
            image = image * (1 + 0.55 * severity * shade)[..., None]
            mask = (blob > 0.25).astype(np.float32)
        return np.clip(image, 0, 1).astype(np.float32), mask.astype(np.float32)

    # ---------------------------------------------------------------- observation

    def apply_conditions(self, image: np.ndarray, mask: np.ndarray, plan: ObservationPlan, frame: int,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        size = image.shape[0]
        xs, ys = pixel_grid(size)
        occlusion = np.zeros((size, size), np.float32)
        image = image.copy()

        i = plan.intensity("illumination_direction", frame)
        if i > 0:
            angle = plan.param("illumination_direction", "angle")
            gradient = 1 + 0.8 * i * ((xs / size - 0.5) * np.cos(angle) + (ys / size - 0.5) * np.sin(angle))
            hx, hy = plan.param("illumination_direction", "hx"), plan.param("illumination_direction", "hy")
            da = plan.param("illumination_direction", "dipole_angle")
            offset = size * 0.08
            dipole = (gaussian_blob(size, hx, hy, size * 0.07)
                      - gaussian_blob(size, hx + offset * np.cos(da), hy + offset * np.sin(da), size * 0.07))
            image = image * gradient[..., None] + (0.3 * i * dipole)[..., None]

        i = plan.intensity("reflections", frame)
        if i > 0:
            flicker = rng.uniform(0.75, 1.0)
            glints = np.zeros((size, size), np.float32)
            for segment in plan.param("reflections", "glints"):
                glints = np.maximum(glints, line_mask(size, segment, thickness=1.2))
            sheen = motion_blur(glints, 5, 0.0) * 0.5
            image = image + (0.8 * i * flicker * np.maximum(glints, sheen))[..., None] * np.array([1, 1, 1.04])

        i = plan.intensity("illumination_intensity", frame)
        if i > 0:
            image = image * (1 + plan.param("illumination_intensity", "sign") * 0.65 * i)

        i = plan.intensity("surface_speed", frame)
        if i > 0:
            dx = plan.param("surface_speed", "jitter")[frame] * (1 + 4 * i)
            shift = np.array([[1, 0, dx], [0, 1, 0]], np.float32)
            image = motion_blur(warp_affine(image, shift), 1 + 11 * i, 0.0)
            mask = motion_blur(warp_affine(mask, shift, is_mask=True), 1 + 11 * i, 0.0)

        i = plan.intensity("exposure", frame)
        if i > 0:
            if plan.param("exposure", "sign") > 0:
                image = np.clip(image * (1 + 1.8 * i), 0, 1)
            else:
                image = image * (1 - 0.8 * i)
        return np.clip(image, 0, 1).astype(np.float32), mask.astype(np.float32), occlusion

    def sensor_sigma(self, plan: ObservationPlan, frame: int) -> float:
        return BASE_SENSOR_SIGMA + 0.14 * plan.intensity("sensor_noise", frame)

    def context_at(self, plan: ObservationPlan, frame: int, rng: np.random.Generator) -> dict[str, float]:
        light_sign = plan.param("illumination_intensity", "sign", 1.0)
        return {
            "surface_speed": 0.3 + 0.7 * plan.intensity("surface_speed", frame) + rng.normal(0, 0.04),
            "ambient_light": 1 + light_sign * 0.65 * plan.intensity("illumination_intensity", frame)
            + rng.normal(0, 0.05),
        }
