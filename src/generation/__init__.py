"""
Scenario Generation Module for Perceptron Stress Testing.
Exports BaseScenarioGenerator, ProceduralScenarioGenerator, CosmosClient,
ManualCosmosIngestor, and UnifiedScenarioManager.
"""

from src.generation.base import BaseScenarioGenerator
from src.generation.procedural import ProceduralScenarioGenerator
from src.generation.cosmos_client import CosmosClient, CONDITION_PROMPT_TEMPLATES
from src.generation.manual_ingestion import ManualCosmosIngestor
from src.generation.manager import UnifiedScenarioManager
from src.generation.fallbacks import ProceduralFallback
from src.generation.qwen_editor import QwenImageEditor
from src.generation.core_generator import (
    CampaignConfig,
    CoreGenerator,
    GeneratedSample,
    GenerationFailure,
    IterationResult,
)

__all__ = [
    "BaseScenarioGenerator",
    "ProceduralScenarioGenerator",
    "CosmosClient",
    "CONDITION_PROMPT_TEMPLATES",
    "ManualCosmosIngestor",
    "UnifiedScenarioManager",
    "ProceduralFallback",
    "QwenImageEditor",
    "CampaignConfig",
    "CoreGenerator",
    "GeneratedSample",
    "GenerationFailure",
    "IterationResult",
]
