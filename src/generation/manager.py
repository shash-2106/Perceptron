"""
Unified Scenario Generation Manager.
Orchestrates scenario generation across backends (NVIDIA Cosmos API, Procedural Fallback,
Manual UI Ingestion, and Mock Mode).
Provides a single stable interface for downstream perception testing and failure analysis.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, List

from src.generation.base import BaseScenarioGenerator
from src.generation.procedural import ProceduralScenarioGenerator
from src.generation.manual_ingestion import ManualCosmosIngestor
from src.generation.cosmos_client import CosmosClient
from src.generation.qwen_editor import QwenImageEditor


class UnifiedScenarioManager(BaseScenarioGenerator):
    """
    Unified manager routing scenario generation to the appropriate backend.
    Default 'auto' mode provides zero-downtime fallback to procedural OpenCV corruptions
    whenever Cosmos API endpoints are unavailable or unprovisioned.
    """

    def __init__(
        self,
        default_backend: str = "auto",
        output_dir: str = "outputs/scenarios",
        cosmos_client: Optional[CosmosClient] = None,
        procedural_generator: Optional[ProceduralScenarioGenerator] = None,
        manual_ingestor: Optional[ManualCosmosIngestor] = None,
        qwen_editor: Optional[QwenImageEditor] = None
    ):
        self.default_backend = default_backend
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.cosmos_client = cosmos_client or CosmosClient()
        self.procedural_generator = procedural_generator or ProceduralScenarioGenerator()
        self.manual_ingestor = manual_ingestor or ManualCosmosIngestor()
        self.qwen_editor = qwen_editor or QwenImageEditor()

    def generate(
        self,
        image_path: str,
        condition: str,
        domain: str = "driving",
        output_dir: Optional[str] = None,
        severity: float = 0.5,
        backend: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate scenario using requested or auto-selected backend.
        """
        selected_backend = (backend or self.default_backend).lower()
        target_out_dir = output_dir or str(self.output_dir)

        # Explicit Backend Selection
        if selected_backend == "procedural":
            return self.procedural_generator.generate(
                image_path=image_path,
                condition=condition,
                domain=domain,
                output_dir=target_out_dir,
                severity=severity,
                **kwargs
            )

        elif selected_backend == "manual":
            return self.manual_ingestor.generate(
                image_path=image_path,
                condition=condition,
                domain=domain,
                output_dir=target_out_dir,
                severity=severity,
                **kwargs
            )

        elif selected_backend in ("cosmos", "cosmos_api", "api"):
            return self.cosmos_client.generate(
                image_path=image_path,
                condition=condition,
                domain=domain,
                output_dir=target_out_dir,
                severity=severity,
                **kwargs
            )

        elif selected_backend in ("qwen", "qwen_image_edit"):
            return self.qwen_editor.generate(
                image_path=image_path,
                condition=condition,
                domain=domain,
                output_dir=target_out_dir,
                severity=severity,
                **kwargs
            )

        elif selected_backend == "mock":
            mock_client = CosmosClient(mock_mode=True)
            return mock_client.generate(
                image_path=image_path,
                condition=condition,
                domain=domain,
                output_dir=target_out_dir,
                severity=severity,
                **kwargs
            )

        # 'auto' Backend: Try API -> Fallback to Procedural on failure
        elif selected_backend == "auto":
            cosmos_enabled = os.getenv("COSMOS_ENABLED", "false").lower() in ("true", "1", "yes")

            if cosmos_enabled and not self.cosmos_client.mock_mode:
                try:
                    result = self.cosmos_client.generate(
                        image_path=image_path,
                        condition=condition,
                        domain=domain,
                        output_dir=target_out_dir,
                        severity=severity,
                        raise_on_error=False,
                        **kwargs
                    )
                    if result.get("status") == "success" and result.get("output_image"):
                        return result
                    
                    # Log fallback reason
                    err_info = result.get("error_details") or result.get("annotation_note")
                    print(f"[UnifiedScenarioManager] Cosmos API returned {result.get('status')}: {err_info}")
                    print(f"[UnifiedScenarioManager] Engaging procedural fallback for '{condition}' in '{domain}'...")
                except Exception as e:
                    print(f"[UnifiedScenarioManager] Cosmos API invocation exception: {e}")
                    print(f"[UnifiedScenarioManager] Engaging procedural fallback for '{condition}' in '{domain}'...")

            # Procedural fallback execution
            fallback_res = self.procedural_generator.generate(
                image_path=image_path,
                condition=condition,
                domain=domain,
                output_dir=target_out_dir,
                severity=severity,
                **kwargs
            )
            fallback_res["fallback_triggered"] = True
            return fallback_res

        else:
            raise ValueError(
                f"Unknown backend '{selected_backend}'. Supported: 'auto', 'procedural', 'cosmos', 'manual', 'qwen', 'mock'."
            )

    def generate_batch(
        self,
        image_paths: List[str],
        condition: str,
        domain: str = "driving",
        output_dir: Optional[str] = None,
        severity: float = 0.5,
        backend: Optional[str] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Generate perturbed scenarios for a batch of images.
        """
        results = []
        for img_path in image_paths:
            res = self.generate(
                image_path=img_path,
                condition=condition,
                domain=domain,
                output_dir=output_dir,
                severity=severity,
                backend=backend,
                **kwargs
            )
            results.append(res)
        return results

