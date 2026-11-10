"""Domain adapter for IDD-AW autonomous-driving perception campaigns."""
from __future__ import annotations

from src.agent.adapters.base import YoloDomainAdapter


class DrivingAdapter(YoloDomainAdapter):
    domain = "driving"
    default_config = "configs/domain2_idd.yaml"
    default_checkpoint = "iddaw_yolov8m_baseline/weights/best.pt"
    default_transformations = ("fog", "rain", "low_light")
    transformations = ("fog", "rain", "glare", "low_light", "occlusion")
