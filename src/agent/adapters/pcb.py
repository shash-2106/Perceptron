"""Domain adapter for PCB defect-detection campaigns."""
from __future__ import annotations

from src.agent.adapters.base import YoloDomainAdapter


class PCBAdapter(YoloDomainAdapter):
    domain = "pcb"
    default_config = "configs/domain1_pcb.yaml"
    default_checkpoint = "experiments/domain1_pcb/best.pt"
    default_transformations = ("lighting_variations", "reflections", "blur")
    transformations = ("lighting_variations", "reflections", "blur", "occlusion")
