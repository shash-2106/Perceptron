"""Phases 4–5 integration: the real LangGraph campaign on a tiny configuration."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.physical_state.agent.campaign_config import CampaignConfig
from src.physical_state.agent.campaign_runner import request_control, resume_campaign, start_campaign
from src.physical_state.agent.graph import STAGES
from src.physical_state.core.exceptions import ConfigurationError, LeakageError, PerceptronError
from src.physical_state.core.schemas import Split
from src.physical_state.hard_cases.curator import family_split, propose_batch, review_training_run
from src.physical_state.training.dataset import load_split
from src.physical_state.training.retraining import execute_training_run


def config(campaign_id: str, **overrides) -> CampaignConfig:
    values = dict(campaign_id=campaign_id, environments=["surface", "outdoor"], objective="improve_robustness",
                  max_iterations=2, scenarios_per_iteration=12, cells_per_iteration=4, retraining_rounds=1,
                  min_hard_cases=1, approval_mode="human", promote_on_pass=False, seed=7)
    values.update(overrides)
    return CampaignConfig(**values)


def test_discovery_campaign_runs_real_iterations(tiny_system):
    ctx = tiny_system
    outcome = start_campaign(ctx, config("t-discover", objective="discover_failures", retraining_rounds=0))
    assert outcome["status"] == "completed"
    iterations = ctx.database.list_iterations("t-discover")
    assert [i["iteration"] for i in iterations] == [1, 2] and all(i["status"] == "completed" for i in iterations)
    decisions = ctx.database.list_decisions("t-discover")
    assert decisions[0]["decision"]["evidence"]["total_trials"] == 0
    assert decisions[1]["decision"]["evidence"]["total_trials"] == 12, "iteration 2 must use iteration 1's evidence"
    rows = ctx.database.campaign_prediction_table("t-discover")
    assert len(rows) == 24 and {r["split"] for r in rows} == {"loop"}
    stages = {e["payload"]["stage"] for e in ctx.database.list_events(campaign_id="t-discover", limit=1000)
              if e["event_type"] == "stage_completed"}
    assert {name for name, _, _ in STAGES[:15]} <= stages
    assert "retrain_model" not in stages
    assert Path(outcome["report"]).is_file()


def test_closed_loop_waits_for_human_approval_then_retrains_and_gates(tiny_system):
    ctx = tiny_system
    outcome = start_campaign(ctx, config("t-approve"))
    assert outcome["status"] == "awaiting_approval" and outcome["interrupt"]["reason"] == "approval"
    run_id = outcome["interrupt"]["run_id"]
    assert ctx.database.get_training_run(run_id)["status"] == "proposed"
    assert ctx.database.get_model_version("t-approve-r1") is None, "no training before approval"

    again = resume_campaign(ctx, "t-approve")  # resuming without a decision keeps waiting
    assert again["status"] == "awaiting_approval"
    with pytest.raises(PerceptronError, match="reviewer"):
        review_training_run(ctx.database, run_id, approved=True, reviewer=" ")

    manifest = ctx.database.get_training_run(run_id)["manifest"]
    rejected = manifest["case_ids"][:1]
    review_training_run(ctx.database, run_id, approved=True, reviewer="tester", rejected_case_ids=rejected)
    statuses = {c["case_id"]: c["label_status"] for c in ctx.database.list_hard_cases(case_ids=manifest["case_ids"])}
    assert statuses[rejected[0]] == "human_rejected"
    assert all(s == "human_approved" for c, s in statuses.items() if c not in rejected)

    final = resume_campaign(ctx, "t-approve")
    assert final["status"] == "completed"
    assert ctx.database.get_training_run(run_id)["status"] == "completed"
    assert ctx.database.get_model_version("t-approve-r1") is not None
    regression = [r for r in ctx.database.list_regressions() if r["candidate_version"] == "t-approve-r1"]
    assert len(regression) == 1 and regression[0]["status"] in ("PASS", "FAIL", "INVALID")
    assert ctx.database.get_production_model()["version"] == "tiny-base", "promote_on_pass=False keeps production"
    report = Path(final["report"]).read_text(encoding="utf-8")
    assert "regression gate" in report and regression[0]["status"] in report


def test_rejected_batch_ends_campaign_without_training(tiny_system):
    ctx = tiny_system
    outcome = start_campaign(ctx, config("t-reject", max_iterations=1))
    run_id = outcome["interrupt"]["run_id"]
    review_training_run(ctx.database, run_id, approved=False, reviewer="tester", note="labels look wrong")
    final = resume_campaign(ctx, "t-reject")
    assert final["status"] == "completed"
    assert ctx.database.get_model_version("t-reject-r1") is None
    assert "rejected" in ctx.database.get_campaign("t-reject")["summary"]["stop_reason"]
    with pytest.raises(PerceptronError, match="already"):
        review_training_run(ctx.database, run_id, approved=True, reviewer="tester")


def _run_in_background(ctx, campaign):
    result = {}
    thread = threading.Thread(target=lambda: result.update(start_campaign(ctx, campaign)))
    thread.start()
    for _ in range(200):
        if ctx.database.get_campaign(campaign.campaign_id) is not None:
            break
        time.sleep(0.05)
    return thread, result


def test_pause_then_resume_and_stop(tiny_system):
    ctx = tiny_system
    thread, result = _run_in_background(ctx, config("t-pause", objective="discover_failures", retraining_rounds=0,
                                                     max_iterations=3, scenarios_per_iteration=8))
    request_control(ctx, "t-pause", "pause")
    thread.join(timeout=300)
    assert result["status"] == "paused" and result["interrupt"]["reason"] == "pause"
    paused_at = len(ctx.database.list_iterations("t-pause"))
    assert paused_at < 3
    final = resume_campaign(ctx, "t-pause")
    assert final["status"] == "completed" and len(ctx.database.list_iterations("t-pause")) == 3

    thread, result = _run_in_background(ctx, config("t-stop", objective="discover_failures", retraining_rounds=0,
                                                    max_iterations=5, scenarios_per_iteration=8))
    request_control(ctx, "t-stop", "stop")
    thread.join(timeout=300)
    assert result["status"] == "stopped" and len(ctx.database.list_iterations("t-stop")) < 5


def test_invalid_campaign_configurations(tiny_system):
    with pytest.raises(ConfigurationError, match="do not exist"):
        config("t-bad", conditions=["fog"], environments=["surface"]).require_valid(tiny_system.config)
    with pytest.raises(ValidationError):
        config("t-bad2", objective="discover_failures", retraining_rounds=1)
    with pytest.raises(ValidationError):
        config("t-bad3", severity_min=0.8, severity_max=0.2)


def test_curation_blocks_leakage_and_training_requires_approval(tiny_system):
    ctx = tiny_system
    db = ctx.database
    db.create_campaign("t-leak", environment="surface", objective="improve_robustness", config={})
    train_sample = load_split(ctx.config, Split.TRAIN).sample_ids[0]
    record = db.get_sample(str(train_sample))
    db.insert_hard_case(case_id="hc-leak", sample_id=record.sample_id, content_sha256=record.content_sha256,
                        model_version="tiny-base", failure_category="missed_state_change", details={},
                        campaign_id="t-leak", iteration=1)
    with pytest.raises(LeakageError):
        propose_batch(ctx.config, db, run_id="t-leak-r1", campaign_id="t-leak", parent_version="tiny-base", seed=0)

    with pytest.raises(PerceptronError, match="must be approved"):
        outcome = start_campaign(ctx, config("t-noapprove", max_iterations=1))
        execute_training_run(ctx.config, db, outcome["interrupt"]["run_id"], version="never", seed=0)


def test_family_split_keeps_scenario_families_together():
    cases = [{"case_id": f"c{i}", "scenario_id": f"s{i // 3}"} for i in range(30)]
    train, val = family_split(cases, 0.3, seed=4)
    assert train and val and not set(train) & set(val)
    family = {c["case_id"]: c["scenario_id"] for c in cases}
    assert not {family[c] for c in train} & {family[c] for c in val}
