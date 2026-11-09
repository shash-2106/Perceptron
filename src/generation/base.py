"""
Base class and common interface for Scenario Generation Backends.
Supports seamless switching between NVIDIA Cosmos API, procedural fallbacks,
manual UI ingestion, and local generative models without changing downstream perception pipelines.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional


class BaseScenarioGenerator(ABC):
    """
    Abstract interface for scenario generation backends in perception-failure testing.
    """

    @abstractmethod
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
        Generate a perturbed or conditioned scenario output from an input image.

        Args:
            image_path: Path to the source conditioning image.
            condition: Environmental condition (e.g., 'fog', 'rain', 'night glare',
                       'lighting_variation', 'reflection', 'blur', 'occlusion').
            domain: Target domain ('driving' for IDD-AW or 'pcb' for PCB inspection).
            output_dir: Directory where generated outputs and metadata should be written.
            severity: Perturbation severity in range [0.0, 1.0].
            **kwargs: Backend-specific arguments (prompts, seeds, resolution, etc.).

        Returns:
            Dictionary containing:
            - status: "success", "mock_success", "fallback", or "error"
            - backend: Backend identifier string
            - domain: Domain identifier
            - condition: Condition name
            - source_image: Path to input image
            - output_image: Path to 2D image ready for YOLO/perception evaluation
            - output_video: Optional path to video (if generated)
            - annotation_status: Annotation validity categorization
            - annotation_note: Scientific caveat regarding physical realism & annotation preservation
            - metadata: Backend-specific diagnostic metadata
        """
        pass

