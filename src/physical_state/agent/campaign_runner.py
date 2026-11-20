"""Start, resume, pause and stop campaigns. Graph state is checkpointed in SQLite (resumable)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.physical_state.agent.campaign_config import CampaignConfig
from src.physical_state.agent.graph import build_graph
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.runtime import AppContext

RECURSION_LIMIT = 100_000


@contextmanager
def compiled_graph(ctx: AppContext) -> Iterator[Any]:
    path = ctx.config.path("artifacts_root") / "langgraph_checkpoints.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Experiments run their own campaigns in a separate process, so allow concurrent writers.
    connection = sqlite3.connect(path, check_same_thread=False, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL")
    try:
        yield build_graph(ctx).compile(checkpointer=SqliteSaver(connection))
    finally:
        connection.close()


def _thread(campaign_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": campaign_id}, "recursion_limit": RECURSION_LIMIT}


def _outcome(ctx: AppContext, campaign_id: str, result: dict[str, Any]) -> dict[str, Any]:
    campaign = ctx.database.get_campaign(campaign_id)
    interrupts = result.get("__interrupt__") or []
    return {"campaign_id": campaign_id, "status": campaign["status"],
            "interrupt": interrupts[0].value if interrupts else None,
            "report": result.get("final_report_path"), "model_version": result.get("model_version")}


def start_campaign(ctx: AppContext, config: CampaignConfig) -> dict[str, Any]:
    config.require_valid(ctx.config)
    if ctx.database.get_campaign(config.campaign_id) is not None:
        raise PerceptronError(f"Campaign {config.campaign_id!r} already exists; choose a new ID")
    ctx.database.create_campaign(config.campaign_id, environment=",".join(config.environments),
                                 objective=config.objective, config=config.model_dump(), model_version=config.model_version)
    ctx.database.record_event("campaign_started", {"config": config.model_dump()}, campaign_id=config.campaign_id)
    with compiled_graph(ctx) as graph:
        result = graph.invoke({"campaign_id": config.campaign_id, "config": config.model_dump()},
                              _thread(config.campaign_id))
    return _outcome(ctx, config.campaign_id, result)


def resume_campaign(ctx: AppContext, campaign_id: str) -> dict[str, Any]:
    campaign = ctx.database.get_campaign(campaign_id)
    if campaign is None:
        raise PerceptronError(f"Unknown campaign {campaign_id!r}")
    if campaign["status"] not in ("paused", "awaiting_approval"):
        raise PerceptronError(f"Campaign {campaign_id} is {campaign['status']}; only paused or awaiting-approval "
                              "campaigns can be resumed")
    with compiled_graph(ctx) as graph:
        if not graph.get_state(_thread(campaign_id)).next:
            raise PerceptronError(f"Campaign {campaign_id} has no pending graph step to resume")
        if campaign["control_request"] == "pause":
            ctx.database.set_campaign_control(campaign_id, "none")
        ctx.database.record_event("campaign_resumed", {"from_status": campaign["status"]}, campaign_id=campaign_id)
        result = graph.invoke(Command(resume=True), _thread(campaign_id))
    return _outcome(ctx, campaign_id, result)


def pending_stage(ctx: AppContext, campaign_id: str) -> tuple[str, ...]:
    with compiled_graph(ctx) as graph:
        return tuple(graph.get_state(_thread(campaign_id)).next)


def request_control(ctx: AppContext, campaign_id: str, request: str) -> None:
    """Pause or stop a running campaign at its next iteration boundary."""
    campaign = ctx.database.get_campaign(campaign_id)
    if campaign is None:
        raise PerceptronError(f"Unknown campaign {campaign_id!r}")
    ctx.database.set_campaign_control(campaign_id, request)
    ctx.database.record_event("control_requested", {"request": request}, campaign_id=campaign_id)
