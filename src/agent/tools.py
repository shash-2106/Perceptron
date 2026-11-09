"""LangChain tools wrapping scenario generation, perception and teammate adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from src.generation.scenario_generator import generate_scenario
from src.generation.scenario_repository import ScenarioRepository
from src.integrations.contracts import IntegrationNotConfigured
from src.storage.database import ExperimentStore


@dataclass
class AgentServices:
    store: ExperimentStore
    repository: ScenarioRepository
    weights_path: str | None = None
    detector: Any | None = None
    verify_adapter: Callable[..., dict[str, Any]] | None = None
    retrain_adapter: Callable[..., dict[str, Any]] | None = None
    evaluation_adapter: Callable[..., dict[str, Any]] | None = None


class GenerateScenarioArgs(BaseModel):
    prompt: str = Field(description="Specific adverse condition and target weakness")
    domain: str = Field(description="driving or pcb")
    transformation: str | None = Field(default=None, description="Optional OpenCV transform: fog, rain, low_light, blur, brightness, contrast")
    source_image_path: str | None = None
    prefer_cosmos: bool = False


class RetrieveScenarioArgs(BaseModel):
    domain: str
    scenario_id: str | None = None
    condition: str | None = None


class RunPerceptionArgs(BaseModel):
    image_path: str


class VerifyFailureArgs(BaseModel):
    scenario_id: str
    image_path: str
    detections: list[dict[str, Any]]
    domain: str


class RetrainArgs(BaseModel):
    campaign_id: str
    domain: str
    hard_case_ids: list[str]


class EvaluateArgs(BaseModel):
    domain: str
    model_version: str | None = None


class HistoryArgs(BaseModel):
    campaign_id: str
    limit: int = 30


def build_tools(services: AgentServices) -> dict[str, StructuredTool]:
    def generate_tool(prompt: str, domain: str, transformation: str | None = None,
                      source_image_path: str | None = None, prefer_cosmos: bool = False) -> dict[str, Any]:
        return generate_scenario(
            prompt, domain, transformation=transformation,
            source_image_path=source_image_path, prefer_cosmos=prefer_cosmos,
        )

    def retrieve_tool(domain: str, scenario_id: str | None = None, condition: str | None = None) -> dict[str, Any]:
        if scenario_id:
            record = services.repository.get(scenario_id)
            if record.get("domain") != domain:
                raise ValueError(f"Scenario {scenario_id} belongs to {record.get('domain')}, not {domain}")
            return record
        candidates = services.repository.list(domain=domain, limit=100)
        if condition:
            needle = condition.lower()
            candidates = [item for item in candidates if needle in str(item.get("environmental_condition", "")).lower() or needle in str(item.get("user_prompt", "")).lower()]
        if not candidates:
            raise FileNotFoundError(f"No saved scenario found for domain={domain!r}, condition={condition!r}")
        return candidates[0]

    def perception_tool(image_path: str) -> dict[str, Any]:
        detector = services.detector
        if detector is None:
            if not services.weights_path:
                raise ValueError("No detector or weights_path configured in AgentServices")
            from src.perception.detector import YOLODetector
            detector = YOLODetector(services.weights_path)
            services.detector = detector
        return {"image_path": image_path, "detections": detector.predict(image_path)}

    def verification_tool(scenario_id: str, image_path: str,
                          detections: list[dict[str, Any]], domain: str) -> dict[str, Any]:
        if services.verify_adapter is None:
            raise IntegrationNotConfigured("Verification adapter is not connected. Ask the teammate for the agreed callable.")
        scenario = services.repository.get(scenario_id)
        return services.verify_adapter(scenario=scenario, detections=detections, domain=domain)

    def retraining_tool(campaign_id: str, domain: str, hard_case_ids: list[str]) -> dict[str, Any]:
        if services.retrain_adapter is None:
            raise IntegrationNotConfigured("Retraining adapter is not connected. No training was started.")
        if not hard_case_ids:
            raise ValueError("Retraining requires at least one verified hard-case ID")
        return services.retrain_adapter(campaign_id=campaign_id, domain=domain, hard_case_ids=hard_case_ids)

    def evaluation_tool(domain: str, model_version: str | None = None) -> dict[str, Any]:
        if services.evaluation_adapter is None:
            raise IntegrationNotConfigured("Evaluation adapter is not connected. No metrics were fabricated.")
        return services.evaluation_adapter(domain=domain, model_version=model_version)

    def history_tool(campaign_id: str, limit: int = 30) -> dict[str, Any]:
        return {"events": services.store.recent_events(campaign_id, limit)}

    functions = [
        StructuredTool.from_function(generate_tool, name="generate_scenario", description="Generate a domain-specific synthetic or OpenCV-transformed scenario.", args_schema=GenerateScenarioArgs),
        StructuredTool.from_function(retrieve_tool, name="retrieve_scenario", description="Retrieve a previously generated scenario from the persistent scenario repository.", args_schema=RetrieveScenarioArgs),
        StructuredTool.from_function(perception_tool, name="run_perception", description="Run the existing YOLODetector on a scenario image.", args_schema=RunPerceptionArgs),
        StructuredTool.from_function(verification_tool, name="verify_failure", description="Verify a suspected perception failure using the teammate's verification module.", args_schema=VerifyFailureArgs),
        StructuredTool.from_function(retraining_tool, name="request_retraining", description="Request retraining using verified hard cases; human approval is enforced by the graph.", args_schema=RetrainArgs),
        StructuredTool.from_function(evaluation_tool, name="evaluate_model", description="Evaluate a model using the teammate's fixed benchmark evaluator.", args_schema=EvaluateArgs),
        StructuredTool.from_function(history_tool, name="inspect_history", description="Inspect persisted campaign experiment history.", args_schema=HistoryArgs),
    ]
    return {tool.name: tool for tool in functions}
