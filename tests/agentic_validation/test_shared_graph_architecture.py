import inspect
from pathlib import Path

import pytest

from src.agent.adapters import DomainAdapter, DrivingAdapter, PCBAdapter
from src.agent.orchestration import build_perception_campaign_graph, make_initial_state
from src.agent.orchestration_state import AgentCampaignConfig

from tests.agentic_validation import (
    INDUSTRIAL_DOMAIN,
    IndustrialInspectionAdapter,
    create_industrial_config,
    create_industrial_fixture,
)


def test_production_adapters_implement_one_common_interface():
    assert isinstance(DrivingAdapter(), DomainAdapter)
    assert isinstance(PCBAdapter(), DomainAdapter)
    assert set(DrivingAdapter.__abstractmethods__) == set(PCBAdapter.__abstractmethods__) == set()


def test_graph_factory_is_shared_and_has_no_domain_specific_service_logic():
    from src.agent import orchestration

    source = inspect.getsource(orchestration)
    assert callable(build_perception_campaign_graph)
    assert "DrivingAdapter" not in source
    assert "PCBAdapter" not in source
    assert "configs/domain2_idd.yaml" not in source
    assert "configs/domain1_pcb.yaml" not in source
    assert "fog" not in source
    assert "lighting_variations" not in source


def test_injected_adapter_is_supported_and_unregistered_domain_is_rejected(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    config = create_industrial_config(tmp_path, dataset_config)
    graph = build_perception_campaign_graph({
        INDUSTRIAL_DOMAIN: IndustrialInspectionAdapter(dataset_config)
    })
    result = graph.invoke(make_initial_state(config))
    assert result["adapter_name"] == INDUSTRIAL_DOMAIN
    assert result["status"] == "completed"

    unregistered = config.model_copy(update={"campaign_id": "unregistered", "domain": "unregistered_domain"})
    failed = build_perception_campaign_graph({}).invoke(make_initial_state(unregistered))
    assert failed["status"] == "failed"
    assert "Unsupported domain" in failed["errors"][0]["message"]


def test_invalid_campaign_domain_identifier_is_rejected():
    with pytest.raises(ValueError):
        AgentCampaignConfig(
            campaign_id="unsafe-domain",
            domain="../escape",
            dataset_config="unused.yaml",
            transformations=["test"],
        )

