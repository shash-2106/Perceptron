"""Campaign configuration: build, validate and launch a closed-loop campaign."""
from __future__ import annotations

import json
from datetime import datetime

import streamlit as st
from pydantic import ValidationError

from src.physical_state.agent.campaign_config import OBJECTIVES, CampaignConfig
from src.physical_state.dashboard.common import active_jobs, env_label, get_ctx, model_options, production_version, \
    start_job
from src.physical_state.training.dataset import datasets_ready

PRESETS = {
    "Custom": {},
    "Demo 1 · Surface: illumination & reflections": {
        "environments": ["surface"], "conditions": ["illumination_intensity", "illumination_direction", "reflections"],
        "objective": "improve_robustness", "max_iterations": 3, "severity": (0.1, 1.0)},
    "Demo 2 · Rotating component: operation-induced appearance": {
        "environments": ["rotating"], "conditions": ["rotation_speed", "vibration", "surface_appearance", "occlusion"],
        "objective": "improve_robustness", "max_iterations": 3, "severity": (0.1, 1.0)},
    "Demo 3 · Outdoor structure: weather & shadows": {
        "environments": ["outdoor"], "conditions": ["rain", "fog", "shadows"],
        "objective": "improve_robustness", "max_iterations": 3, "severity": (0.1, 1.0)},
    "All three environments · full search": {
        "environments": ["surface", "rotating", "outdoor"], "conditions": [], "objective": "improve_robustness",
        "max_iterations": 3, "severity": (0.0, 1.0)},
    "Failure discovery only (no retraining)": {
        "environments": ["surface", "rotating", "outdoor"], "conditions": [], "objective": "discover_failures",
        "max_iterations": 2, "severity": (0.0, 1.0)},
}


def _apply_preset() -> None:
    preset = PRESETS[st.session_state["cc_preset"]]
    if not preset:
        return
    st.session_state["cc_envs"] = preset["environments"]
    st.session_state["cc_conditions"] = preset["conditions"]
    st.session_state["cc_objective"] = preset["objective"]
    st.session_state["cc_iterations"] = preset["max_iterations"]
    st.session_state["cc_severity"] = preset["severity"]


def render() -> None:
    ctx = get_ctx()
    config = ctx.config
    st.title("Campaign configuration")
    st.write("A campaign is one run of the closed loop: the agent picks stress conditions, the simulator renders "
             "them, the model is tested, failures are mined, and (for robustness campaigns) a retraining batch is "
             "proposed for your approval and checked by the regression gate.")
    if not production_version():
        st.warning("No production model yet: train one on the Setup page first.")
    st.selectbox("Preset", list(PRESETS), key="cc_preset", on_change=_apply_preset)

    st.session_state.setdefault("cc_envs", ["surface"])
    st.session_state.setdefault("cc_conditions", [])
    st.session_state.setdefault("cc_objective", "improve_robustness")
    st.session_state.setdefault("cc_iterations", 3)
    st.session_state.setdefault("cc_severity", (0.1, 1.0))

    c1, c2 = st.columns(2)
    campaign_id = c1.text_input("Campaign ID", value=f"campaign-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    description = c2.text_input("Description / testing objective", placeholder="e.g. robustness to reflections")
    environments = st.multiselect("Demonstration environment(s)", config.enabled_environments, key="cc_envs",
                                  format_func=env_label)
    objective = st.radio("Objective", list(OBJECTIVES), key="cc_objective", format_func=lambda k: OBJECTIVES[k],
                         horizontal=True)
    available = sorted({c for e in environments for c in config.environment(e).observation_conditions})
    st.session_state["cc_conditions"] = [c for c in st.session_state["cc_conditions"] if c in available]
    conditions = st.multiselect("Observation conditions to search (empty = all)", available, key="cc_conditions")
    states = sorted({"none"} | {d.value for e in environments for d in config.environment(e).defect_types})
    physical = st.multiselect("Physical states to test (empty = all; 'none' probes false alarms)", states)
    c1, c2, c3, c4 = st.columns(4)
    mode = c1.selectbox("Testing mode", ["adaptive", "random"],
                        help="adaptive = evidence-driven Thompson sampling; random = non-adaptive baseline")
    iterations = c2.number_input("Iterations per round", 1, 30, key="cc_iterations")
    scenarios = c3.number_input("Scenarios per iteration", 4, 512, config.split_sizes.loop_budget_per_iteration, step=4)
    cells = c4.number_input("Cells per iteration", 1, 32, 6)
    severity = st.slider("Observation-condition severity range", 0.0, 1.0, key="cc_severity", step=0.1)
    c1, c2, c3 = st.columns(3)
    versions = model_options(include_rejected=False)
    default_model = production_version()
    model = c1.selectbox("Model under test", versions, index=versions.index(default_model) if default_model in versions
                         else 0) if versions else None
    retraining = objective == "improve_robustness"
    rounds = c2.number_input("Retraining rounds", 1 if retraining else 0, 5, 1 if retraining else 0,
                             disabled=not retraining)
    min_cases = c3.number_input("Minimum hard cases to propose retraining", 1, 500, 8, disabled=not retraining)
    c1, c2, c3 = st.columns(3)
    approval = c1.selectbox("Approval", ["human", "automatic_experiment"],
                            help="human = the campaign pauses until a reviewer approves the batch (Retraining Centre)")
    seed = c2.number_input("Seed", 0, 2**31 - 1, 0)
    retrain_epochs = c3.number_input("Fine-tuning epochs", 1, 50, config.retraining.epochs, disabled=not retraining)
    if approval != "human":
        st.warning("Automatic approval is meant for controlled experiments. The batch approval will be recorded as "
                   "automatic and simulator labels will NOT be marked human-approved.")

    values = {
        "campaign_id": campaign_id.strip(), "description": description, "environments": environments,
        "objective": objective, "testing_mode": mode, "max_iterations": int(iterations),
        "scenarios_per_iteration": int(scenarios), "cells_per_iteration": int(cells),
        "conditions": conditions or None, "physical_states": physical or None,
        "severity_min": float(severity[0]), "severity_max": float(severity[1]), "model_version": model,
        "retraining_rounds": int(rounds) if retraining else 0, "min_hard_cases": int(min_cases),
        "retrain_epochs": int(retrain_epochs) if retraining else None, "approval_mode": approval, "seed": int(seed),
    }
    st.subheader("Validation")
    errors: list[str] = []
    campaign = None
    try:
        campaign = CampaignConfig.model_validate(values)
        errors = campaign.validate_against(config)
    except ValidationError as exc:
        errors = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
    if ctx.database.get_campaign(values["campaign_id"]) is not None:
        errors.append("A campaign with this ID already exists")
    if retraining and not datasets_ready(config, environments):
        errors.append("Retraining needs the fixed datasets: generate them on the Setup page")
    if errors:
        for error in errors:
            st.error(error)
    else:
        n_cells = len(campaign.cells(config))
        st.success(f"Configuration is valid. The agent will search {n_cells} cells "
                   f"(environment × condition × severity bin × physical state), testing {int(scenarios)} scenarios in "
                   f"{int(cells)} cells per iteration.")
    with st.expander("Configuration JSON"):
        st.code(json.dumps(values, indent=2), language="json")
    if st.button("Launch campaign", type="primary", disabled=bool(errors) or bool(active_jobs("campaign"))):
        start_job("campaign", ["campaign-start", "--config-json", json.dumps(values)],
                  f"Campaign {values['campaign_id']}")
        st.session_state["runner_campaign"] = values["campaign_id"]
        st.switch_page(st.session_state["page_runner"])
    if active_jobs("campaign"):
        st.info("Another campaign process is running; wait for it to finish or pause it (Campaign Runner).")
