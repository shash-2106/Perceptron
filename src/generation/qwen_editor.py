"""
Qwen Image Edit Generator Backend for Perceptron.
Provides zero-cost generative image-to-image editing for driving and PCB stress scenarios
using hosted Gradio Space endpoints (e.g. Upsampler/qwen-image-edit or official Qwen Spaces).

Maintains modular compatibility with BaseScenarioGenerator and UnifiedScenarioManager.
"""

import os
import shutil
import time
from pathlib import Path
from typing import Dict, Any, Optional

from src.generation.base import BaseScenarioGenerator


QWEN_DRIVING_PROMPTS = {
    "fog": "Edit this road scene to simulate atmospheric fog. Preserve the original camera viewpoint, road geometry, vehicles, pedestrians, object positions, and overall image composition. Reduce distant visibility and contrast realistically. Do not add, remove, or relocate any physical objects.",
    "dense fog": "Edit this road scene to simulate dense heavy atmospheric fog. Significantly reduce visibility and contrast across the scene while preserving all vehicle and road outlines and camera perspective. Do not add or erase objects.",
    "rain": "Edit this road scene to simulate rainy weather with wet road surface reflections and falling raindrops. Preserve camera viewpoint, road geometry, vehicles, pedestrians, and scene structure. Do not add or remove objects.",
    "glare": "Edit this road scene to simulate harsh sun or headlight glare causing lens flare and local contrast blowout. Maintain vehicle and road positions unchanged.",
    "low light": "Edit this road scene to simulate dusk or nighttime low illumination conditions. Dim ambient light realistically while maintaining the positions of all vehicles, signs, and road geometry.",
    "occlusion": "Simulate partial optical obstruction across the foreground lens. Maintain the underlying scene structure."
}

QWEN_PCB_PROMPTS = {
    "lighting variations": "Apply realistic uneven industrial inspection lighting and directional shadows across this PCB. Preserve every circuit trace, pad, solder joint, hole, and defect at its exact coordinate. Do not repair, erase, or alter physical defects.",
    "reflections": "Simulate metallic specular reflections and glare on solder joints and copper traces of this PCB under harsh oblique lighting. Preserve all underlying circuit geometry, defect boundaries, and layout.",
    "blur": "Simulate optical defocus blur typical of automated optical inspection cameras. Maintain exact component positions without altering physical defect structures.",
    "occlusion": "Simulate partial physical or dust occlusion over this PCB. Preserve underlying defect locations."
}


class QwenImageEditor(BaseScenarioGenerator):
    """
    Scenario generator backend leveraging Qwen Image Edit Gradio API endpoints.
    Allows zero-cost generative perturbations with explicit failure and annotation caveats.
    """

    def __init__(
        self,
        space_id: str = "Upsampler/qwen-image-edit",
        mock_mode: bool = False,
        lora_adapter: str = "None",
        steps: int = 4,
        guidance_scale: float = 1.0,
        timeout: int = 120
    ):
        self.space_id = space_id
        self.mock_mode = mock_mode
        self.lora_adapter = lora_adapter
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.timeout = timeout
        self._client = None

    def _get_client(self):
        if self._client is None and not self.mock_mode:
            from gradio_client import Client
            self._client = Client(self.space_id)
        return self._client

    def _build_prompt(self, condition: str, domain: str, severity: float) -> str:
        domain_prompts = QWEN_DRIVING_PROMPTS if domain == "driving" else QWEN_PCB_PROMPTS
        base_prompt = domain_prompts.get(condition.lower())
        if not base_prompt:
            # Fallback prompt template
            if domain == "driving":
                base_prompt = f"Edit this road scene to simulate realistic {condition}. Preserve road geometry, vehicles, and objects accurately without adding or deleting objects."
            else:
                base_prompt = f"Apply realistic {condition} to this PCB inspection image. Preserve all circuit traces, components, and defect positions accurately."

        severity_desc = "mild" if severity < 0.35 else ("moderate" if severity < 0.7 else "severe")
        return f"{base_prompt} (Condition intensity: {severity_desc})."

    def generate(
        self,
        image_path: str,
        condition: str,
        domain: str = "driving",
        output_dir: Optional[str] = None,
        severity: float = 0.5,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generates an edited scenario image using Qwen Image Edit.
        """
        source_path = Path(image_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Source image not found: {image_path}")

        out_dir = Path(output_dir or "outputs/scenarios/qwen")
        out_dir.mkdir(parents=True, exist_ok=True)
        dest_filename = f"{source_path.stem}_qwen_{condition.replace(' ', '_')}_{int(severity * 100)}{source_path.suffix}"
        target_path = out_dir / dest_filename

        prompt = kwargs.get("prompt") or self._build_prompt(condition, domain, severity)
        seed = kwargs.get("seed", 42)

        if self.mock_mode:
            # Deterministic mock copy for CI / offline test validation
            shutil.copy2(source_path, target_path)
            return {
                "status": "mock_success",
                "backend": "qwen_image_edit",
                "domain": domain,
                "condition": condition,
                "source_image": str(source_path),
                "output_image": str(target_path),
                "output_video": None,
                "annotation_status": "geometry_perturbed",
                "annotation_note": "MOCK MODE: Qwen generative backend mock test.",
                "metadata": {
                    "mock": True,
                    "prompt": prompt,
                    "space_id": self.space_id,
                    "severity": severity
                }
            }

        try:
            from gradio_client import handle_file
            client = self._get_client()

            t0 = time.time()
            res = client.predict(
                input_image=handle_file(str(source_path)),
                prompt=prompt,
                lora_adapter=self.lora_adapter,
                seed=seed,
                randomize_seed=False,
                guidance_scale=self.guidance_scale,
                steps=self.steps,
                api_name="/infer"
            )
            elapsed = time.time() - t0

            gen_file = res[0]
            shutil.copy2(gen_file, target_path)

            return {
                "status": "success",
                "backend": "qwen_image_edit",
                "domain": domain,
                "condition": condition,
                "source_image": str(source_path),
                "output_image": str(target_path),
                "output_video": None,
                "annotation_status": "geometry_perturbed",
                "annotation_note": "Generative diffusion model edits pixels and can cause slight geometric/structural drift. YOLO ground truth bounding boxes must not be assumed 100% pixel-aligned without realignment.",
                "metadata": {
                    "space_id": self.space_id,
                    "prompt": prompt,
                    "seed": seed,
                    "steps": self.steps,
                    "lora_adapter": self.lora_adapter,
                    "latency_seconds": round(elapsed, 2),
                    "cost_usd": 0.0
                }
            }

        except Exception as e:
            # Fail explicitly when Qwen backend is invoked
            raise RuntimeError(f"Qwen Image Edit inference failed on Space '{self.space_id}': {e}") from e

