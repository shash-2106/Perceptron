"""System setup: datasets, models and background jobs."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.physical_state.dashboard.common import active_jobs, badge, get_ctx, job_panel, start_job
from src.physical_state.training.dataset import datasets_ready, read_manifest


def render() -> None:
    ctx = get_ctx()
    st.title("System setup")
    st.write("Prepare the fixed dataset splits and an initial model. Everything here runs as real background "
             "processes (the same CLI commands you can run in a terminal); their status and logs are shown below.")

    st.header("1 · Dataset splits (simulator-generated, fixed seeds)")
    manifest = read_manifest(ctx.config).get("splits", {})
    if manifest:
        rows = [{"environment": v["environment"], "split": v["split"], "sequences": v["count"],
                 "changed %": round(100 * v["changed_fraction"], 1),
                 "observable %": round(100 * v["observable_fraction"], 1),
                 "fingerprint": v["fingerprint"][:12], "created": v["created_at"][:19]} for v in manifest.values()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    ready = datasets_ready(ctx.config)
    st.markdown(f"Status: **{'ready' if ready else 'missing — generate before training'}** "
                f"(profile `{ctx.config.settings.run_profile}`: {ctx.config.split_sizes.model_dump()})")
    busy = bool(active_jobs("generate-data"))
    if st.button("Generate datasets" if not ready else "Generate missing datasets", disabled=busy or ready):
        start_job("generate-data", ["generate-data"], "Generate dataset splits")
        st.rerun()

    st.header("2 · Models")
    models = ctx.database.list_model_versions()
    if models:
        st.dataframe(pd.DataFrame([{
            "version": m["version"], "status": badge(m["status"]), "variant": (m["metrics"] or {}).get("variant"),
            "origin": (m["metrics"] or {}).get("origin", "trained from scratch"), "parent": m["parent_version"],
            "temperature": ((m["metrics"] or {}).get("calibration") or {}).get("temperature"),
            "escalation threshold": ((m["metrics"] or {}).get("calibration") or {}).get("uncertainty_threshold"),
            "created": m["created_at"][:19]} for m in models]), hide_index=True, width="stretch")
    else:
        st.info("No model trained yet.")
    with st.form("train"):
        st.subheader("Train a model from scratch")
        c1, c2, c3 = st.columns(3)
        variant = c1.selectbox("Variant", ["temporal", "frame_only", "no_context", "no_reference"],
                               help="temporal = full model; frame_only = frame-level anomaly-detection baseline")
        version = c2.text_input("Version name (optional)")
        epochs = c3.number_input("Epochs", 1, 60, ctx.config.training.epochs)
        promote = st.checkbox("Make this the production model", value=ctx.database.get_production_model() is None)
        evaluate = st.checkbox("Evaluate on the test splits afterwards", value=True)
        submitted = st.form_submit_button("Start training", disabled=not ready or bool(active_jobs("train")))
    if submitted:
        args = ["train", "--variant", variant, "--epochs", str(int(epochs))]
        if version.strip():
            args += ["--version", version.strip()]
        if promote:
            args.append("--promote")
        if evaluate:
            args.append("--evaluate")
        start_job("train", args, f"Train {variant} model")
        st.rerun()

    st.header("3 · Background jobs")
    jobs = ctx.jobs.list(limit=15)
    if not jobs:
        st.info("No jobs yet.")

    @st.fragment(run_every="3s")
    def jobs_view() -> None:
        for job in get_ctx().jobs.list(limit=15):
            with st.expander(f"{badge(job['state'])} · {job['label']} · {job['started_at'][:19]}",
                             expanded=job["state"] in ("running", "starting")):
                job_panel(job, key="setup")

    jobs_view()
