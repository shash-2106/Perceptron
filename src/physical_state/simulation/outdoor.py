"""Demonstration 3: outdoor concrete structure (wall / pier) observed by a fixed camera.

Deliberate confounders:
* shadows      thin branch shadows and pole shadow edges → look like cracks
* rain         streaks (look like cracks, but move every frame) and wet darkening (looks like staining)
* joints / tie holes are permanent design features that resemble cracks and spalling
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.physical_state.core.schemas import DefectType, ScenarioSpec
from src.physical_state.simulation.base import BASE_SENSOR_SIGMA, ObservationPlan, ScenarioAdapter
from src.physical_state.simulation.rendering import (
    blend,
    gaussian_blob,
    irregular_polygon,
    line_mask,
    pixel_grid,
    polygon_mask,
    remap,
    segments_mask,
    smooth_noise,
    warp_affine,
)


@dataclass
class OutdoorScene:
    albedo: np.ndarray
    sun: tuple[float, float]
    defect_type: DefectType
    final_severity: float
    geometry: dict[str, Any]


class OutdoorSimulator(ScenarioAdapter):
    environment = "outdoor"
    supported_conditions = ("rain", "fog", "shadows", "illumination", "viewpoint", "atmospheric_noise")

    # ---------------------------------------------------------------- world

    def build_scene(self, spec: ScenarioSpec, rng: np.random.Generator, defect_rng: np.random.Generator) -> OutdoorScene:
        size = spec.image_size
        xs, ys = pixel_grid(size)
        base = np.array([0.63, 0.61, 0.57], np.float32) + rng.uniform(-0.04, 0.04, 3).astype(np.float32)
        mottling = smooth_noise(rng, size, size * 0.12)
        speckle = smooth_noise(rng, size, 0.6)
        albedo = base[None, None, :] * (1 + 0.06 * mottling + 0.05 * speckle)[..., None]
        joint_x = rng.uniform(0.25, 0.4) * size
        joint_y = rng.uniform(0.35, 0.55) * size
        joints = np.maximum(line_mask(size, [[joint_x, 0], [joint_x, size]], 1.0),
                            line_mask(size, [[0, joint_y], [size, joint_y]], 1.0))
        albedo = albedo * (1 - 0.3 * joints)[..., None]
        for _ in range(4):  # form-tie holes
            hx, hy = rng.uniform(0.1, 0.9, 2) * size
            hole = np.clip(1.3 - np.hypot(xs - hx, ys - hy) + 0.5, 0, 1)
            albedo = blend(albedo, [0.3, 0.29, 0.27], hole)
        ground = np.clip((ys - 0.88 * size) + 0.5, 0, 1)
        albedo = blend(albedo, [0.3, 0.33, 0.22], ground * (1 + 0.1 * speckle))
        sun_angle = rng.uniform(-np.pi * 0.9, -np.pi * 0.1)

        state = spec.physical_state
        u, v = state.location
        cx, cy = (0.15 + 0.7 * u) * size, (0.12 + 0.68 * v) * size
        geometry: dict[str, Any] = {"cx": cx, "cy": cy, "angle": state.orientation}
        if state.defect_type is DefectType.LINEAR:
            steps = 14
            headings = state.orientation + np.cumsum(defect_rng.normal(0, 0.35, steps))
            step_len = size * defect_rng.uniform(0.35, 0.6) / steps
            points = np.cumsum(np.stack([np.cos(headings), np.sin(headings)], 1) * step_len, axis=0)
            points = np.vstack([[0, 0], points]) - points[steps // 2]
            geometry["points"] = points + np.array([cx, cy])
            branch_at = int(defect_rng.integers(3, steps - 3))
            branch_heading = headings[branch_at] + defect_rng.choice([-1, 1]) * defect_rng.uniform(0.6, 1.1)
            branch = np.cumsum(np.tile([np.cos(branch_heading), np.sin(branch_heading)], (4, 1)) * step_len, axis=0)
            geometry["branch_at"] = branch_at
            geometry["branch"] = branch
        elif state.defect_type is DefectType.AREA:
            geometry["sx"] = size * defect_rng.uniform(0.09, 0.15)
            geometry["sy"] = size * defect_rng.uniform(0.07, 0.12)
            geometry["texture"] = smooth_noise(defect_rng, size, 1.3)
        elif state.defect_type is DefectType.MATERIAL_LOSS:
            geometry["outline"] = irregular_polygon(0, 0, 1.0, defect_rng, points=12, roughness=0.35,
                                                    aspect=1.3, angle=state.orientation)
            geometry["radius"] = size * defect_rng.uniform(0.07, 0.1)
            geometry["aggregate"] = smooth_noise(defect_rng, size, 0.5)
        elif state.defect_type is DefectType.DEFORMATION:
            geometry["sigma"] = size * defect_rng.uniform(0.1, 0.14)
        return OutdoorScene(albedo.astype(np.float32), (float(np.cos(sun_angle)), float(np.sin(sun_angle))),
                            state.defect_type, state.severity, geometry)

    def plan_conditions(self, spec: ScenarioSpec, rng: np.random.Generator) -> dict[str, dict[str, Any]]:
        size = spec.image_size
        pole_x = rng.uniform(0.1, 0.9) * size
        branches = []
        start = rng.uniform(0.1, 0.9, 2) * size
        for _ in range(int(rng.integers(2, 5))):
            heading = rng.uniform(0, 2 * np.pi)
            length = size * rng.uniform(0.15, 0.35)
            end = start + length * np.array([np.cos(heading), np.sin(heading)])
            mid = (start + end) / 2 + rng.normal(0, 2, 2)
            branches.append(np.stack([start, mid, end]).tolist())
            start = end if rng.random() < 0.5 else start
        return {
            "illumination": {"sign": self.sign_param(spec, "illumination", rng), "warm": rng.uniform(-1, 1)},
            "viewpoint": {"rotate": rng.uniform(-1, 1), "scale": rng.uniform(-1, 1), "dx": rng.uniform(-1, 1),
                          "dy": rng.uniform(-1, 1)},
            "shadows": {"pole_x": pole_x, "pole_angle": rng.uniform(-0.35, 0.35), "pole_width": rng.uniform(0.06, 0.12),
                        "branches": branches, "drift": rng.uniform(-0.6, 0.6, 2).tolist()},
            "rain": {"angle": np.pi / 2 + rng.uniform(-0.3, 0.3)},
        }

    def render_object(self, scene: OutdoorScene, severity: float, frame: int | None, plan: ObservationPlan
                      ) -> tuple[np.ndarray, np.ndarray]:
        size = scene.albedo.shape[0]
        image = scene.albedo.copy()
        mask = np.zeros((size, size), np.float32)
        if severity <= 0:
            return image, mask
        g = scene.geometry
        progress = min(1.0, severity / max(scene.final_severity, 1e-6))
        if scene.defect_type is DefectType.LINEAR:
            points = g["points"]
            count = max(2, int(np.ceil(len(points) * (0.35 + 0.65 * progress))))
            crack = line_mask(size, points[:count], thickness=1.0 + 0.6 * severity)
            if count > g["branch_at"] + 1:
                branch = np.vstack([points[g["branch_at"]], points[g["branch_at"]] + g["branch"]])
                crack = np.maximum(crack, line_mask(size, branch, thickness=0.9))
            image = image * (1 - (0.3 + 0.5 * severity) * crack)[..., None]
            mask = crack
        elif scene.defect_type is DefectType.AREA:
            scale = 0.5 + 0.5 * progress
            blob = gaussian_blob(size, g["cx"], g["cy"], g["sx"] * scale, g["sy"] * scale, g["angle"])
            stain = np.clip((blob * (1 + 0.5 * g["texture"]) - 0.3) * 2.5, 0, 1)
            image = blend(image, [0.36, 0.38, 0.31], stain * (0.3 + 0.55 * severity))
            mask = stain
        elif scene.defect_type is DefectType.MATERIAL_LOSS:
            radius = g["radius"] * (0.35 + 0.65 * progress)
            outline = g["outline"] * radius + np.array([g["cx"], g["cy"]])
            spall = polygon_mask(size, outline)
            rim = line_mask(size, outline, thickness=0.8, closed=True)
            aggregate = np.array([0.45, 0.42, 0.38], np.float32)[None, None, :] * (1 + 0.25 * g["aggregate"])[..., None]
            alpha = spall * (0.5 + 0.5 * severity)
            image = image * (1 - alpha)[..., None] + aggregate * alpha[..., None]
            image = image + (0.12 * severity * rim * (1 - spall))[..., None]
            mask = np.maximum(spall, rim)
        elif scene.defect_type is DefectType.DEFORMATION:
            xs, ys = pixel_grid(size)
            blob = gaussian_blob(size, g["cx"], g["cy"], g["sigma"])
            displacement = 3.5 * severity * blob
            dx, dy = xs - g["cx"], ys - g["cy"]
            distance = np.maximum(np.hypot(dx, dy), 1e-3)
            image = remap(image, xs - displacement * dx / distance, ys - displacement * dy / distance)
            gy, gx = np.gradient(blob)
            peak = 1.0 / (g["sigma"] * np.sqrt(np.e))
            image = image * (1 + 0.5 * severity * (gx * scene.sun[0] + gy * scene.sun[1]) / peak)[..., None]
            mask = (blob > 0.25).astype(np.float32)
        return np.clip(image, 0, 1).astype(np.float32), mask.astype(np.float32)

    # ---------------------------------------------------------------- observation

    def apply_conditions(self, image: np.ndarray, mask: np.ndarray, plan: ObservationPlan, frame: int,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        size = image.shape[0]
        xs, ys = pixel_grid(size)
        c = (size - 1) / 2
        occlusion = np.zeros((size, size), np.float32)

        i = plan.intensity("viewpoint", frame)
        if i > 0:
            matrix = cv2.getRotationMatrix2D((c, c), 7 * i * plan.param("viewpoint", "rotate"),
                                             1 + 0.12 * i * plan.param("viewpoint", "scale"))
            matrix[:, 2] += np.array([plan.param("viewpoint", "dx"), plan.param("viewpoint", "dy")]) * 4 * i
            image, mask = warp_affine(image, matrix), warp_affine(mask, matrix, is_mask=True)

        i = plan.intensity("atmospheric_noise", frame)
        if i > 0:
            amplitude = 1.6 * i
            field_x = smooth_noise(rng, size, 2.5) * amplitude
            field_y = smooth_noise(rng, size, 2.5) * amplitude
            image = remap(image, xs + field_x, ys + field_y)
            mask = remap(mask, xs + field_x, ys + field_y, is_mask=True)

        i = plan.intensity("shadows", frame)
        if i > 0:
            p = plan.params["shadows"]
            drift = np.array(p["drift"]) * frame
            top = np.array([p["pole_x"], -2.0]) + drift
            bottom = top + np.array([np.tan(p["pole_angle"]) * size, size + 4])
            half = p["pole_width"] * size / 2
            pole = polygon_mask(size, [top - [half, 0], top + [half, 0], bottom + [half, 0], bottom - [half, 0]])
            branches = segments_mask(size, [np.array(b) + drift for b in p["branches"]], thickness=1.1)
            shadow = cv2.GaussianBlur(np.maximum(pole, branches), (0, 0), 0.5)
            image = image * (1 - 0.6 * i * shadow)[..., None]

        i = plan.intensity("illumination", frame)
        if i > 0:
            gain = 1 + plan.param("illumination", "sign") * 0.55 * i
            warm = plan.param("illumination", "warm") * 0.15 * i
            image = image * gain * np.array([1 + warm, 1.0, 1 - warm], np.float32)

        i = plan.intensity("rain", frame)
        if i > 0:
            image = image * (1 - 0.28 * i)
            angle = plan.param("rain", "angle")
            count = int(5 + 45 * i)
            starts = rng.uniform(0, size, (count, 2))
            lengths = rng.uniform(3, 7, count)
            ends = starts + np.stack([np.cos(angle) * lengths, np.sin(angle) * lengths], 1)
            streaks = segments_mask(size, [np.stack([s, e]) for s, e in zip(starts, ends)], thickness=0.8)
            image = image + (0.35 * i * streaks)[..., None]

        i = plan.intensity("fog", frame)
        if i > 0:
            transmission = np.exp(-2.6 * i * (0.85 + 0.3 * (1 - ys / size)))[..., None]
            image = image * transmission + np.array([0.78, 0.79, 0.8], np.float32) * (1 - transmission)
        return np.clip(image, 0, 1).astype(np.float32), mask.astype(np.float32), occlusion

    def sensor_sigma(self, plan: ObservationPlan, frame: int) -> float:
        return BASE_SENSOR_SIGMA + 0.07 * plan.intensity("atmospheric_noise", frame)

    def context_at(self, plan: ObservationPlan, frame: int, rng: np.random.Generator) -> dict[str, float]:
        sign = plan.param("illumination", "sign", 1.0)
        return {
            "ambient_light": 1 + sign * 0.55 * plan.intensity("illumination", frame) + rng.normal(0, 0.05),
            "precipitation": max(0.0, plan.intensity("rain", frame) + rng.normal(0, 0.04)),
            "visibility": float(np.exp(-2.6 * plan.intensity("fog", frame)) + rng.normal(0, 0.04)),
        }
