"""Failure gallery: inspect mined hard cases and approve or reject their labels."""
from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st

from src.physical_state.core.schemas import FailureCategory, ObservationState
from src.physical_state.dashboard.common import (
    DECISION_ICON,
    badge,
    bar_chart,
    env_label,
    get_ctx,
    image_row,
    overlay,
    pct,
    render_spec,
)

CATEGORY_HELP = {
    "false_state_change": "only the observation changed, but the model claimed a physical change",
    "missed_state_change": "a genuine, observable physical change was not detected",
    "overconfident_unobservable": "evidence was not observable, yet the model made a confident wrong claim",
    "wrong_defect_type": "change detected but the defect type is wrong",
    "severity_error": "severity estimate off by more than 0.25",
    "temporal_inconsistency": "per-frame estimate flips although damage persists (or fires transiently)",
    "late_detection": "detected more than 2 frames after onset",
    "uncertain": "escalated although the evidence was observable",
}


def render() -> None:
    ctx = get_ctx()
    db = ctx.database
    st.title("Failure gallery")
    st.write("Hard cases mined by the agent. Each was verified by re-rendering its scenario (identical SHA-256). "
             "Simulator labels are trustworthy by construction but are **not** treated as human-approved until a "
             "reviewer approves them here or approves the retraining batch.")
    c = st.columns(4)
    campaigns = [x["campaign_id"] for x in db.list_campaigns()]
    campaign = c[0].selectbox("Campaign", ["all", *campaigns])
    category = c[1].selectbox("Failure category", ["all", *[f.value for f in FailureCategory]])
    environment = c[2].selectbox("Environment", ["all", *ctx.config.enabled_environments])
    status = c[3].selectbox("Review status", ["all", "auto_verified_simulator", "human_approved", "human_rejected"])
    cases = db.list_hard_cases(campaign_id=None if campaign == "all" else campaign,
                               failure_category=None if category == "all" else category,
                               label_status=None if status == "all" else status)
    if environment != "all":
        cases = [c for c in cases if c["environment"] == environment]
    if not cases:
        st.info("No hard cases match the filters (run a campaign first).")
        return
    counts = Counter(c["failure_category"] for c in cases)
    left, right = st.columns([2, 3])
    with left:
        st.metric("Hard cases shown", len(cases))
        st.dataframe(pd.DataFrame([{"category": k, "count": v, "meaning": CATEGORY_HELP.get(k, "")}
                                   for k, v in counts.most_common()]), hide_index=True, width="stretch")
    with right:
        by_env = pd.DataFrame([{"environment": c["environment"], "category": c["failure_category"]} for c in cases]) \
            .value_counts().reset_index(name="count")
        bar_chart(by_env, "environment", "count", color="category", title="Hard cases by environment and category",
                  y_format="d")

    reviewer = st.session_state.get("reviewer", "")
    per_page = 6
    pages = (len(cases) + per_page - 1) // per_page
    page = st.number_input(f"Page (of {pages})", 1, max(pages, 1), 1)
    for case in cases[(page - 1) * per_page: page * per_page]:
        record = db.get_sample(case["sample_id"])
        details = case["details"]
        gt, pred = details["ground_truth"], details["prediction"]
        with st.container(border=True):
            st.markdown(f"**{case['failure_category'].replace('_', ' ')}** · {env_label(case['environment'])} · "
                        f"{details['conditions']} · campaign `{case['campaign_id']}` iteration {case['iteration']} · "
                        f"model `{case['model_version']}` · {badge(case['label_status'])}")
            sample = render_spec(record.spec)
            nominal = render_spec(record.spec.model_copy(update={"observation": ObservationState()}))
            t = len(sample.frames)
            image_row([sample.reference, nominal.frames[-1], sample.frames[0], sample.frames[t // 2], sample.frames[-1],
                       overlay(sample.frames[-1], sample.masks[-1])],
                      ["reference", "original (nominal, final)", "stressed t=0", f"stressed t={t // 2}",
                       f"stressed t={t - 1}", "ground-truth mask"], 120)
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**Ground truth**  \nchanged: {gt['state_changed']} · defect: {gt['defect_type']}  \n"
                        f"severity {gt['severity']} · onset {gt['onset_frame']}  \nobservable: {gt['observable']} · "
                        f"expected: {gt['expected_decision']}")
            c2.markdown(f"**Model prediction**  \n{DECISION_ICON[pred['decision']]}  \nP(change) "
                        f"{pct(pred['change_probability'])} · type {pred['predicted_type']}  \nseverity "
                        f"{pred['predicted_severity']}")
            c3.markdown(f"**Uncertainty**  \nentropy {pred['entropy']:.3f}  \nmutual information "
                        f"{pred['mutual_information']:.3f}  \nall categories: {', '.join(details['categories'])}")
            if case["reviewer"]:
                st.caption(f"Reviewed by {case['reviewer']} at {case['reviewed_at'][:19]}"
                           f"{' — ' + case['review_note'] if case['review_note'] else ''}")
            b1, b2, b3 = st.columns([1, 1, 4])
            if b1.button("✔ Approve label", key=f"ap-{case['case_id']}", disabled=not reviewer):
                db.review_hard_cases([case["case_id"]], status="human_approved", reviewer=reviewer)
                st.rerun()
            if b2.button("✖ Reject", key=f"rj-{case['case_id']}", disabled=not reviewer):
                db.review_hard_cases([case["case_id"]], status="human_rejected", reviewer=reviewer,
                                     note="rejected in failure gallery")
                st.rerun()
            if not reviewer:
                b3.caption("Enter a reviewer name in the sidebar to approve or reject.")
