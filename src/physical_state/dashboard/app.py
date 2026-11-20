"""Perceptron dashboard entry point.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe -m streamlit run src/physical_state/dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.physical_state.dashboard.common import sidebar  # noqa: E402
from src.physical_state.dashboard.views import (  # noqa: E402
    campaign_config,
    campaign_runner,
    experiments,
    failure_gallery,
    model_evaluation,
    overview,
    perception_lab,
    reports,
    retraining_centre,
    scenario_explorer,
    setup,
)

st.set_page_config(page_title="Perceptron · Physical-State Perception", page_icon="🔬", layout="wide")

pages = {
    "overview": st.Page(overview.render, title="Overview", url_path="overview", default=True),
    "setup": st.Page(setup.render, title="System setup", url_path="setup"),
    "config": st.Page(campaign_config.render, title="Campaign configuration", url_path="campaign-configuration"),
    "runner": st.Page(campaign_runner.render, title="Campaign runner", url_path="campaign-runner"),
    "retraining": st.Page(retraining_centre.render, title="Retraining centre", url_path="retraining"),
    "lab": st.Page(perception_lab.render, title="Perception lab", url_path="perception-lab"),
    "explorer": st.Page(scenario_explorer.render, title="Scenario explorer", url_path="scenarios"),
    "gallery": st.Page(failure_gallery.render, title="Failure gallery", url_path="failures"),
    "evaluation": st.Page(model_evaluation.render, title="Model evaluation", url_path="evaluation"),
    "experiments": st.Page(experiments.render, title="Experiments", url_path="experiments"),
    "reports": st.Page(reports.render, title="Reports", url_path="reports"),
}
for key, page in pages.items():
    st.session_state[f"page_{key}"] = page

navigation = st.navigation({
    "System": [pages["overview"], pages["setup"]],
    "Closed loop": [pages["config"], pages["runner"], pages["retraining"]],
    "Inspect": [pages["lab"], pages["explorer"], pages["gallery"]],
    "Results": [pages["evaluation"], pages["experiments"], pages["reports"]],
})
sidebar()
navigation.run()
