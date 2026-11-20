"""ScenarioAdapter: the common interface every simulated environment implements.

Rendering pipeline (identical for all environments, enforced here):

    physical state ──► render_object()      object appearance in object/world space
                          │                 (defect drawn at severity_at(frame))
    observation ─────► apply_conditions()   lighting, weather, optics, geometry, occlusion
                          │
                       sensor noise        last, from its own seeded stream
                          ▼
                        frame

Because the same frame is also rendered *without* the defect and *without* the
observation conditions, the simulator can measure how much of the defect signal
survives the observation stage. That measurement is the frame's
``defect_visibility``, the basis of observability-aware ground truth.
Adding a fourth environment means subclassing ``ScenarioAdapter``; nothing else changes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from src.physical_state.core.config import EnvironmentConfig, Settings
from src.physical_state.core.exceptions import ConfigurationError, SimulationError
from src.physical_state.core.schemas import (
    DefectType,
    FrameGroundTruth,
    ObservationState,
    SampleRecord,
    ScenarioSpec,
    SequenceGroundTruth,
)
from src.physical_state.core.seeding import derive_seed, make_rng, sha256_array
from src.physical_state.simulation.rendering import to_gray, to_uint8

BASE_SENSOR_SIGMA = 0.008


@dataclass
class ObservationPlan:
    """Per-sequence observation schedule: intensity of every condition in every frame plus random params."""

    intensities: list[dict[str, float]]
    params: dict[str, dict[str, Any]] = field(default_factory=dict)

    def intensity(self, name: str, frame: int | None) -> float:
        if frame is None:
            return 0.0
        return float(self.intensities[frame].get(name, 0.0))

    def param(self, name: str, key: str, default: Any = None) -> Any:
        return self.params.get(name, {}).get(key, default)


@dataclass
class RenderedSample:
    spec: ScenarioSpec
    frames: np.ndarray          # uint8 [T, H, W, 3]  what the camera recorded
    clean_frames: np.ndarray    # uint8 [T, H, W, 3]  same state, nominal observation (for inspection only)
    reference: np.ndarray       # uint8 [H, W, 3]     healthy object, nominal observation
    masks: np.ndarray           # float32 [T, H, W]   visible defect extent in image coordinates
    ground_truth: SequenceGroundTruth
    context: tuple[dict[str, float], ...]
    geometry_modified: bool
    content_sha256: str

    def record(self, artifact_path: str | None = None) -> SampleRecord:
        return SampleRecord.build(
            self.spec, self.ground_truth, context=self.context, geometry_modified=self.geometry_modified,
            artifact_path=artifact_path, content_sha256=self.content_sha256,
        )


class ScenarioAdapter(ABC):
    """Base class for a controllable simulated environment (world model)."""

    environment: ClassVar[str]
    supported_conditions: ClassVar[tuple[str, ...]]
    supported_defects: ClassVar[tuple[DefectType, ...]] = (
        DefectType.LINEAR, DefectType.AREA, DefectType.MATERIAL_LOSS, DefectType.DEFORMATION,
    )

    def __init__(self, env_config: EnvironmentConfig, settings: Settings) -> None:
        unsupported = set(env_config.observation_conditions) - set(self.supported_conditions)
        if unsupported:
            raise ConfigurationError(
                f"{self.environment}: configured condition(s) {sorted(unsupported)} are not implemented"
            )
        unsupported_defects = set(env_config.defect_types) - set(self.supported_defects)
        if unsupported_defects:
            raise ConfigurationError(f"{self.environment}: defect type(s) {unsupported_defects} not implemented")
        self.env_config = env_config
        self.settings = settings
        self.size = env_config.image_size
        self.length = env_config.sequence_length

    # ------------------------------------------------------------------ environment hooks

    @abstractmethod
    def build_scene(self, spec: ScenarioSpec, rng: np.random.Generator, defect_rng: np.random.Generator) -> Any:
        """Static content of the world for this sequence (object texture, defect geometry, base pose)."""

    @abstractmethod
    def plan_conditions(self, spec: ScenarioSpec, rng: np.random.Generator) -> dict[str, dict[str, Any]]:
        """Per-sequence random parameters of each active observation condition."""

    @abstractmethod
    def render_object(self, scene: Any, severity: float, frame: int | None, plan: ObservationPlan
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Object appearance with the defect at ``severity``; ``frame=None`` is the reference pose.

        Returns (image float32 [H,W,3] in [0,1], defect mask float32 [H,W])."""

    @abstractmethod
    def apply_conditions(self, image: np.ndarray, mask: np.ndarray, plan: ObservationPlan, frame: int,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply observation conditions. Returns (image, transformed mask, occlusion map in [0,1])."""

    @abstractmethod
    def context_at(self, plan: ObservationPlan, frame: int, rng: np.random.Generator) -> dict[str, float]:
        """Noisy operating information a real system would know (never the hidden nuisance values)."""

    def sensor_sigma(self, plan: ObservationPlan, frame: int) -> float:
        return BASE_SENSOR_SIGMA

    # ------------------------------------------------------------------ shared pipeline

    def validate_spec(self, spec: ScenarioSpec) -> None:
        if spec.environment != self.environment:
            raise SimulationError(f"{type(self).__name__} cannot render environment {spec.environment!r}")
        if spec.image_size != self.size or spec.sequence_length != self.length:
            raise SimulationError(
                f"{self.environment} renders {self.length} frames of {self.size}px; spec asks for "
                f"{spec.sequence_length} frames of {spec.image_size}px"
            )
        unknown = set(spec.observation.names) - set(self.env_config.observation_conditions)
        if unknown:
            raise SimulationError(f"{self.environment} has no observation condition(s) {sorted(unknown)}")
        state = spec.physical_state
        if state.is_changed and state.defect_type not in self.env_config.defect_types:
            raise SimulationError(f"{self.environment} does not model defect type {state.defect_type.value!r}")

    def make_plan(self, spec: ScenarioSpec) -> ObservationPlan:
        intensities = [spec.observation.intensities_at(t, spec.sequence_length) for t in range(spec.sequence_length)]
        params = self.plan_conditions(spec, make_rng(derive_seed(spec.seed, "plan")))
        for condition in spec.observation.conditions:  # explicit overrides from the spec win
            params.setdefault(condition.name, {}).update(condition.params)
        return ObservationPlan(intensities=intensities, params=params)

    def render(self, spec: ScenarioSpec) -> RenderedSample:
        self.validate_spec(spec)
        size, length = spec.image_size, spec.sequence_length
        state = spec.physical_state
        thresholds = self.settings.observability
        scene = self.build_scene(
            spec, make_rng(derive_seed(spec.seed, "scene")),
            make_rng(derive_seed(state.shape_seed, "defect", self.environment)),
        )
        plan = self.make_plan(spec)
        nominal_plan = self.make_plan(spec.model_copy(update={"observation": ObservationState()}))

        reference_object, _ = self.render_object(scene, 0.0, None, nominal_plan)
        reference = to_uint8(self._add_noise(reference_object, BASE_SENSOR_SIGMA,
                                             make_rng(derive_seed(spec.seed, "reference"))))

        frames = np.empty((length, size, size, 3), np.uint8)
        clean_frames = np.empty_like(frames)
        masks = np.empty((length, size, size), np.float32)
        frame_truths, contexts = [], []
        for t in range(length):
            severity = state.severity_at(t)
            object_with, mask = self.render_object(scene, severity, t, plan)
            nominal_with, _ = self.render_object(scene, severity, t, nominal_plan)
            frame_seed = derive_seed(spec.seed, "frame", t)
            observed_with, mask_observed, occlusion = self.apply_conditions(
                object_with, mask, plan, t, make_rng(frame_seed))
            if severity > 0:
                object_without, _ = self.render_object(scene, 0.0, t, plan)
                nominal_without, _ = self.render_object(scene, 0.0, t, nominal_plan)
                observed_without, _, _ = self.apply_conditions(object_without, mask, plan, t, make_rng(frame_seed))
            else:
                nominal_without, observed_without = nominal_with, observed_with
            observed_with = np.clip(observed_with, 0.0, 1.0)
            observed_without = np.clip(observed_without, 0.0, 1.0)
            sigma = self.sensor_sigma(plan, t)

            frames[t] = to_uint8(self._add_noise(observed_with, sigma, make_rng(derive_seed(spec.seed, "noise", t))))
            clean_frames[t] = to_uint8(self._add_noise(
                nominal_with, BASE_SENSOR_SIGMA, make_rng(derive_seed(spec.seed, "clean_noise", t))))
            visible_mask = np.clip(mask_observed * (1.0 - occlusion), 0.0, 1.0)
            masks[t] = visible_mask

            scene_visibility = self._scene_visibility(observed_without, nominal_without, occlusion, sigma)
            defect_visibility = (
                self._defect_visibility(observed_with, observed_without, nominal_with, nominal_without,
                                        visible_mask, sigma)
                if severity > 0 else None
            )
            observable = scene_visibility >= thresholds.scene_visibility_min and (
                defect_visibility is None or defect_visibility >= thresholds.defect_visibility_min
            )
            frame_truths.append(FrameGroundTruth(
                frame_index=t, defect_severity=round(severity, 6), defect_present=severity > 0,
                defect_visibility=None if defect_visibility is None else round(defect_visibility, 4),
                scene_visibility=round(scene_visibility, 4), observable=observable,
                observation_intensity={k: round(v, 4) for k, v in plan.intensities[t].items()},
            ))
            context = self.context_at(plan, t, make_rng(derive_seed(spec.seed, "context", t)))
            if sorted(context) != sorted(self.env_config.context_features):
                raise SimulationError(f"{self.environment} produced context {sorted(context)}, "
                                      f"configured {sorted(self.env_config.context_features)}")
            contexts.append({k: round(float(v), 5) for k, v in context.items()})

        final_severity = frame_truths[-1].defect_severity
        changed = final_severity > 0
        truths = tuple(frame_truths)
        ground_truth = SequenceGroundTruth(
            state_changed=changed,
            defect_type=state.defect_type if changed else DefectType.NONE,
            final_severity=final_severity,
            onset_frame=state.onset_frame if changed else None,
            observable=SequenceGroundTruth.sequence_observable(changed, state.onset_frame, truths),
            frames=truths,
        )
        geometry_modified = any(
            self.env_config.observation_conditions[c.name].modifies_geometry and c.severity > 0
            for c in spec.observation.conditions
        )
        content = sha256_array(np.concatenate([frames.reshape(-1), reference.reshape(-1)]))
        return RenderedSample(
            spec=spec, frames=frames, clean_frames=clean_frames, reference=reference, masks=masks,
            ground_truth=ground_truth, context=tuple(contexts), geometry_modified=geometry_modified,
            content_sha256=content,
        )

    # ------------------------------------------------------------------ measurements

    @staticmethod
    def _add_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
        if sigma <= 0:
            return np.clip(image, 0.0, 1.0)
        noise = rng.normal(0.0, sigma, image.shape[:2]).astype(np.float32)[..., None]
        chroma = rng.normal(0.0, sigma * 0.35, image.shape).astype(np.float32)
        return np.clip(image + noise + chroma, 0.0, 1.0)

    @staticmethod
    def _defect_visibility(observed_with: np.ndarray, observed_without: np.ndarray, nominal_with: np.ndarray,
                           nominal_without: np.ndarray, visible_mask: np.ndarray, sigma: float) -> float:
        """Fraction of the defect's nominal signal that survives observation, discounted by noise."""
        nominal_signal = np.abs(nominal_with - nominal_without).mean(axis=2)
        observed_signal = np.abs(observed_with - observed_without).mean(axis=2)
        denominator = float(nominal_signal.sum())
        if denominator < 1e-6:
            return 0.0
        retained = min(1.0, float(observed_signal.sum()) / denominator)
        region = visible_mask > 0.3
        if not region.any():
            return 0.0
        per_pixel = float(observed_signal[region].mean())
        noise_factor = 1.0 if sigma <= BASE_SENSOR_SIGMA else min(1.0, per_pixel / (0.5 * sigma))
        return float(np.clip(retained * noise_factor, 0.0, 1.0))

    @staticmethod
    def _scene_visibility(observed: np.ndarray, nominal: np.ndarray, occlusion: np.ndarray, sigma: float) -> float:
        """How much of the object's structure is visible at all (contrast, occlusion, noise)."""
        observed_std = float(to_gray(observed).std())
        nominal_std = max(float(to_gray(nominal).std()), 1e-6)
        contrast = min(1.0, observed_std / nominal_std)
        noise_factor = 1.0 if sigma <= 0.02 else min(1.0, observed_std / sigma)
        return float(np.clip(contrast * (1.0 - float(occlusion.mean())) * noise_factor, 0.0, 1.0))

    @staticmethod
    def sign_param(spec: ScenarioSpec, name: str, rng: np.random.Generator) -> float:
        condition = spec.observation.get(name)
        if condition is not None and "sign" in condition.params:
            return 1.0 if condition.params["sign"] >= 0 else -1.0
        return float(rng.choice([-1.0, 1.0]))
