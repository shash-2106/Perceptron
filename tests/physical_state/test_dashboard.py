"""Phase 7: every dashboard page renders against a real (tiny) system, and key controls work."""
from __future__ import annotations

import os

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["overview", "setup", "campaign_config", "campaign_runner", "retraining_centre", "perception_lab",
         "scenario_explorer", "failure_gallery", "model_evaluation", "experiments", "reports"]


def run_page(module: str) -> None:
    import importlib

    import streamlit as st

    for key in ("runner", "retraining"):
        st.session_state.setdefault(f"page_{key}", None)
    importlib.import_module(f"src.physical_state.dashboard.views.{module}").render()


@pytest.fixture(scope="module")
def dashboard_env(tiny_system):
    from src.physical_state.agent.campaign_config import CampaignConfig
    from src.physical_state.agent.campaign_runner import start_campaign
    from src.physical_state.evaluation.evaluator import evaluate_version
    from src.physical_state.runtime import CONFIG_DIR_ENV

    previous = os.environ.get(CONFIG_DIR_ENV)
    os.environ[CONFIG_DIR_ENV] = tiny_system.config.config_dir
    if tiny_system.database.get_campaign("ui-campaign") is None:
        start_campaign(tiny_system, CampaignConfig(
            campaign_id="ui-campaign", environments=["surface"], objective="improve_robustness", max_iterations=1,
            scenarios_per_iteration=8, cells_per_iteration=2, retraining_rounds=1, min_hard_cases=1, seed=3))
    evaluate_version(tiny_system.config, tiny_system.database, "tiny-base")
    yield tiny_system
    if previous is None:
        os.environ.pop(CONFIG_DIR_ENV, None)
    else:
        os.environ[CONFIG_DIR_ENV] = previous


def test_background_job_really_runs_the_cli(dashboard_env):
    """Dashboard buttons launch real processes: the job must start, report success and keep its log."""
    import time

    jobs = dashboard_env.jobs
    job_id = jobs.start("info", ["info"], label="Smoke test: info")
    for _ in range(240):
        job = jobs.get(job_id)
        if job["state"] not in ("starting", "running"):
            break
        time.sleep(0.5)
    assert job["state"] == "succeeded", jobs.log_tail(job_id)
    assert job["exit_code"] == 0 and job["result"]["production_model"] == "tiny-base"
    assert "datasets_ready" in jobs.log_tail(job_id, 200)

    failing = jobs.start("evaluate", ["evaluate", "--version", "does-not-exist"], label="Smoke test: failure")
    for _ in range(240):
        job = jobs.get(failing)
        if job["state"] not in ("starting", "running"):
            break
        time.sleep(0.5)
    assert job["state"] == "failed" and "not registered" in job["error"]


@pytest.mark.parametrize("module", PAGES)
def test_page_renders_without_errors(dashboard_env, module):
    app = AppTest.from_function(run_page, args=(module,), default_timeout=120).run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.title, f"{module} must render a title"


def test_overview_shows_real_counts(dashboard_env):
    app = AppTest.from_function(run_page, args=("overview",), default_timeout=120).run()
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Campaigns"] == str(len(dashboard_env.database.list_campaigns()))
    assert metrics["Production model"] == "tiny-base"


def test_campaign_configuration_validates(dashboard_env):
    app = AppTest.from_function(run_page, args=("campaign_config",), default_timeout=120).run()
    assert any("Configuration is valid" in s.value for s in app.success)
    app.multiselect(key="cc_envs").set_value([]).run()
    assert app.error, "an empty environment selection must be rejected"


def test_runner_shows_awaiting_approval_and_retraining_centre_lists_batch(dashboard_env):
    app = AppTest.from_function(run_page, args=("campaign_runner",), default_timeout=120).run()
    assert not app.exception
    assert any("awaiting_approval" in m.value for m in app.markdown)
    centre = AppTest.from_function(run_page, args=("retraining_centre",), default_timeout=120).run()
    assert any("Proposed batch" in s.value for s in centre.subheader)


def test_perception_lab_reports_ground_truth_and_prediction(dashboard_env):
    app = AppTest.from_function(run_page, args=("perception_lab",), default_timeout=180).run()
    labels = {m.label for m in app.metric}
    assert {"State changed", "Expected decision", "Decision", "P(physical state changed)", "Predictive entropy"} <= labels
    app.selectbox[1].set_value("outdoor").run()
    assert not app.exception
