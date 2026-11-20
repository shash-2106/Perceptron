"""Reports: generate and download campaign and experiment reports."""
from __future__ import annotations

import json

import streamlit as st

from src.physical_state.dashboard.common import badge, get_ctx
from src.physical_state.evaluation.experiment_runner import experiment_dir
from src.physical_state.reports import campaign_markdown, campaign_report, save_campaign_report


def render() -> None:
    ctx = get_ctx()
    st.title("Reports")
    tab1, tab2 = st.tabs(["Campaign report", "Experiment report"])
    with tab1:
        campaigns = ctx.database.list_campaigns()
        if not campaigns:
            st.info("No campaigns yet.")
        else:
            ids = [c["campaign_id"] for c in campaigns]
            campaign_id = st.selectbox("Campaign", ids, format_func=lambda i: f"{i} ({badge(ctx.database.get_campaign(i)['status'])})")
            report = campaign_report(ctx, campaign_id)
            markdown = campaign_markdown(report)
            c1, c2, c3 = st.columns(3)
            if c1.button("Save report files"):
                paths = save_campaign_report(ctx, campaign_id)
                st.success(f"Saved {paths['markdown']} and {paths['json']}")
            c2.download_button("Download Markdown", markdown, file_name=f"campaign_{campaign_id}.md")
            c3.download_button("Download JSON", json.dumps(report, indent=2, default=str),
                               file_name=f"campaign_{campaign_id}.json")
            st.markdown(markdown)
    with tab2:
        root = ctx.config.path("reports") / "experiments"
        experiments = sorted((p.name for p in root.iterdir() if (p / "report.md").is_file()), reverse=True) \
            if root.is_dir() else []
        if not experiments:
            st.info("No completed experiments yet.")
        else:
            chosen = st.selectbox("Experiment", experiments)
            text = (experiment_dir(ctx, chosen) / "report.md").read_text(encoding="utf-8")
            results = (experiment_dir(ctx, chosen) / "results.json").read_text(encoding="utf-8")
            c1, c2 = st.columns(2)
            c1.download_button("Download report.md", text, file_name=f"{chosen}_report.md")
            c2.download_button("Download results.json", results, file_name=f"{chosen}_results.json")
            st.markdown(text)
