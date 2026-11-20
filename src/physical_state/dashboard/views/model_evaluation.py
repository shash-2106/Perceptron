"""Model evaluation: compare model versions on fixed splits; calibration; regression gate history."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.physical_state.dashboard.common import (
    active_jobs,
    badge,
    bar_chart,
    env_label,
    get_ctx,
    line_chart,
    model_options,
    pct,
    production_version,
    start_job,
)

HEADLINES = [("balanced_accuracy", "Balanced accuracy ↑"), ("false_alarm_rate_under_shift", "False alarms under shift ↓"),
             ("miss_rate", "Missed changes ↓"), ("f1", "F1 ↑"), ("auroc", "AUROC ↑"),
             ("defect_type_accuracy", "Defect-type accuracy ↑"), ("severity_mae", "Severity MAE ↓"), ("ece", "ECE ↓"),
             ("decision_accuracy", "Decision accuracy (3-way) ↑"), ("coverage", "Coverage (not escalated)"),
             ("mean_frames_to_detection", "Frames to detection ↓"), ("localization_iou", "Localization IoU ↑")]
SPLITS = ["test_clean", "test_hard", "test_heldout_combo", "val", "val_hard"]


def render() -> None:
    ctx = get_ctx()
    db = ctx.database
    st.title("Model evaluation")
    st.write("All numbers are measured by running a model on fixed, seeded dataset splits. `test_*` splits are "
             "never used for training, calibration or the regression gate.")
    evaluations = db.latest_evaluations()
    evaluated = sorted({e["model_version"] for e in evaluations})
    versions = model_options()
    with st.expander("Evaluate a model now"):
        c1, c2 = st.columns(2)
        version = c1.selectbox("Model", versions, key="eval-model")
        splits = c2.multiselect("Splits", SPLITS, default=["test_clean", "test_hard", "test_heldout_combo"])
        if st.button("Run evaluation", disabled=not versions or bool(active_jobs("evaluate"))):
            start_job("evaluate", ["evaluate", "--version", version, "--splits", *splits], f"Evaluate {version}")
            st.success("Evaluation started (see Setup → background jobs). Refresh when it finishes.")
    if not evaluations:
        st.info("No evaluations recorded yet.")
        return
    production = production_version()
    defaults = [v for v in evaluated if v == production or v.endswith("frame_only") or "-r" in v][:4] or evaluated[:2]
    chosen = st.multiselect("Models to compare", evaluated, default=defaults)
    if not chosen:
        return
    reports = {(e["model_version"], e["eval_set"]): e["report"] for e in evaluations if e["model_version"] in chosen}

    st.header("Headline metrics")
    rows = []
    for (version, split), report in sorted(reports.items()):
        row = {"model": version, "split": split, "n": report["n"]}
        row.update({label: report["headline"].get(key) for key, label in HEADLINES})
        rows.append(row)
    table = pd.DataFrame(rows)
    st.dataframe(table.style.format({label: "{:.3f}" for _, label in HEADLINES}, na_rep="n/a"),
                 hide_index=True, width="stretch")
    long = table.melt(id_vars=["model", "split"], value_vars=["Balanced accuracy ↑", "False alarms under shift ↓",
                                                               "Missed changes ↓"], var_name="metric").dropna()
    for metric in long["metric"].unique():
        bar_chart(long[long["metric"] == metric], "split", "value", color="model", title=metric)

    st.header("Robustness breakdowns")
    split = st.selectbox("Split for breakdowns", sorted({s for _, s in reports}),
                         index=sorted({s for _, s in reports}).index("test_hard") if any(
                             s == "test_hard" for _, s in reports) else 0)
    selected = {v: r for (v, s), r in reports.items() if s == split}
    c1, c2 = st.columns(2)
    with c1:
        df = pd.DataFrame([{"model": v, "observation severity": row["group"], "balanced accuracy": row["balanced_accuracy"]}
                           for v, r in selected.items() for row in r["by_observation_severity"]
                           if row["balanced_accuracy"] is not None])
        line_chart(df, "observation severity", "balanced accuracy", color="model",
                   title="Performance vs observation-condition severity")
    with c2:
        df = pd.DataFrame([{"model": v, "environment": env_label(row["group"]), "balanced accuracy": row["balanced_accuracy"]}
                           for v, r in selected.items() for row in r["by_environment"]])
        bar_chart(df, "environment", "balanced accuracy", color="model", title="Performance by scenario")
    df = pd.DataFrame([{"model": v, "condition": row["group"], "false alarm rate": row["false_alarm_rate"],
                        "miss rate": row["miss_rate"], "n": row["n"]}
                       for v, r in selected.items() for row in r["by_condition"]])
    c1, c2 = st.columns(2)
    with c1:
        bar_chart(df.dropna(subset=["false alarm rate"]), "condition", "false alarm rate", color="model",
                  title="False physical-state alarms by observation condition", height=320)
    with c2:
        bar_chart(df.dropna(subset=["miss rate"]), "condition", "miss rate", color="model",
                  title="Missed genuine changes by observation condition", height=320)

    st.header("Uncertainty and calibration")
    c1, c2 = st.columns(2)
    with c1:
        rel = pd.DataFrame([{"model": v, **b} for v, r in selected.items() for b in r.get("reliability", [])])
        if not rel.empty:
            diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray") \
                .encode(x="x", y="y")
            points = alt.Chart(rel, title="Reliability diagram (perfect calibration = dashed line)").mark_line(
                point=True).encode(x=alt.X("mean_predicted:Q", title="predicted P(change)"),
                                   y=alt.Y("observed_frequency:Q", title="observed frequency of change"),
                                   color="model:N", tooltip=list(rel.columns))
            st.altair_chart(diagonal + points, width="stretch")
    with c2:
        rc = pd.DataFrame([{"model": v, **p} for v, r in selected.items() for p in r.get("risk_coverage", [])])
        if not rc.empty:
            line_chart(rc, "coverage", "risk", color="model", x_type="Q",
                       title="Risk–coverage: error rate when only the most certain predictions are kept")
    unc = pd.DataFrame([{"model": v, **r["uncertainty"], "ece": r["calibration"]["ece"], "brier": r["calibration"]["brier"],
                         "aurc": r.get("aurc")} for v, r in selected.items()])
    st.dataframe(unc, hide_index=True, width="stretch")
    st.caption("Escalation on unobservable cases should be high and on observable cases low. ECE and Brier measure "
               "calibration separately from accuracy.")

    st.header("Regression gate history")
    regressions = db.list_regressions()
    if not regressions:
        st.info("No regression gates have run yet.")
    for regression in regressions[:15]:
        with st.expander(f"{badge(regression['status'])} candidate `{regression['candidate_version']}` vs "
                         f"`{regression['baseline_version']}` · {regression['created_at'][:19]}"):
            for reason in regression["report"].get("reasons", []):
                st.write(f"- {reason}")
            checks = regression["report"].get("checks") or []
            if checks:
                st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
