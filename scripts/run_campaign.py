"""Run a campaign with SQLite history and LangGraph SQLite checkpoints."""
from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.agent.graph import build_campaign_graph
from src.agent.tools import AgentServices
from src.generation.scenario_repository import ScenarioRepository
from src.storage.database import ExperimentStore


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/campaign.yaml")
    parser.add_argument("--domain", choices=["driving", "pcb"])
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--campaign-id")
    parser.add_argument("--weights")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    campaign = config["campaign"]
    storage = config["storage"]
    domain = args.domain or campaign["domain"]
    campaign_id = args.campaign_id or f"{campaign.get('campaign_id', 'campaign')}_{uuid.uuid4().hex[:6]}"
    max_iterations = args.iterations or int(campaign["max_iterations"])
    model_weights = args.weights or config["models"][f"{domain}_weights"]

    store = ExperimentStore(storage["database_path"])
    store.create_campaign(campaign_id, domain, campaign["objective"], max_iterations)
    services = AgentServices(
        store=store,
        repository=ScenarioRepository(storage["scenario_root"]),
        weights_path=model_weights,
    )

    checkpoint_path = Path(storage["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:
        graph = build_campaign_graph(services, checkpointer=checkpointer)
        graph_config = {"configurable": {"thread_id": campaign_id}}
        initial_state = {
            "campaign_id": campaign_id,
            "domain": domain,
            "objective": campaign["objective"],
            "max_iterations": max_iterations,
            "iteration": 0,
            "step_count": 0,
            "current_scenario": None,
            "detections": [],
            "verification": None,
            "history": [],
            "status": "running",
            "approval_granted": False,
            "allow_retraining": bool(campaign.get("allow_retraining", False)),
        }
        result = graph.invoke(initial_state, config=graph_config)
        while result.get("__interrupt__"):
            interrupt_value = result["__interrupt__"][0].value
            print("\nHUMAN APPROVAL REQUIRED:", interrupt_value)
            answer = input("Approve this retraining request? [y/N]: ").strip().lower()
            result = graph.invoke(Command(resume=(answer == "y")), config=graph_config)

    print("\nCampaign finished")
    print("Campaign ID:", campaign_id)
    print("Status:", result.get("status"))
    print("Perception iterations:", result.get("iteration"))
    print("Last action:", result.get("last_action"))
    print("Last result:", result.get("last_result"))


if __name__ == "__main__":
    main()
