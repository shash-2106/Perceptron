"""Scenario explorer: browse every generated sequence, re-render it reproducibly, compare state vs observation."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.physical_state.core.schemas import ObservationState, Split
from src.physical_state.dashboard.common import (
    DECISION_ICON,
    env_label,
    get_ctx,
    ground_truth_frame,
    image_row,
    json_block,
    pct,
    predictor_for,
    production_version,
    render_spec,
    sample_rows,
)
from src.physical_state.training.dataset import encode_context


def render() -> None:
    ctx = get_ctx()
    db = ctx.database
    st.title("Scenario explorer")
    st.write("Every sequence the system generated is stored as a reproducible spec (seeded). Selecting one "
             "re-renders it and checks that the pixels hash identically to the stored SHA-256.")
    c = st.columns(5)
    source = c[0].selectbox("Source", ["Campaign scenarios", "Fixed dataset splits"])
    environment = c[1].selectbox("Environment", ["all", *ctx.config.enabled_environments],
                                 format_func=lambda e: e if e == "all" else env_label(e))
    if source == "Campaign scenarios":
        campaigns = [x["campaign_id"] for x in db.list_campaigns()]
        campaign = c[2].selectbox("Campaign", ["all", *campaigns])
        split = "loop"
    else:
        campaign = "all"
        split = c[2].selectbox("Split", [s.value for s in Split if s not in (Split.LOOP,)])
    changed = c[3].selectbox("Physical state", ["any", "changed", "unchanged"])
    observable = c[4].selectbox("Observable", ["any", "yes", "no"])
    condition = st.text_input("Condition contains (e.g. fog, reflections)", "")
    page = st.number_input("Page", 1, 10_000, 1)
    rows = db.list_samples(environment=None if environment == "all" else environment, split=split,
                           campaign_id=None if campaign == "all" else campaign,
                           state_changed=None if changed == "any" else changed == "changed",
                           observable=None if observable == "any" else observable == "yes",
                           condition=condition.strip() or None, limit=50, offset=(int(page) - 1) * 50)
    if not rows:
        st.info("No scenarios match these filters.")
        return
    table = pd.DataFrame([{"sample_id": r["sample_id"], "environment": r["environment"], "split": r["split"],
                           "campaign": r["campaign_id"], "iteration": r["iteration"],
                           "state changed": bool(r["state_changed"]), "defect": r["defect_type"],
                           "physical severity": round(r["physical_severity"], 2),
                           "observation": r["conditions"], "observable": bool(r["observable"]),
                           "geometry modified": bool(r["geometry_modified"])} for r in rows])
    event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row")
    selected = event.selection.rows[0] if event.selection.rows else 0
    sample_id = table.iloc[selected]["sample_id"]
    record = db.get_sample(sample_id)
    st.header(f"Scenario `{sample_id}`")
    sample = render_spec(record.spec)
    if sample.content_sha256 == record.content_sha256:
        st.success(f"Re-rendered from its spec: pixels identical to the stored SHA-256 ({record.content_sha256[:16]}…)")
    else:
        st.error("Re-render does NOT match the stored hash: generator changed or non-deterministic")

    tab1, tab2, tab3 = st.tabs(["Sequence", "Nominal vs stressed observation", "Metadata"])
    with tab1:
        sample_rows(sample)
    with tab2:
        nominal = render_spec(record.spec.model_copy(update={"observation": ObservationState()}))
        st.caption("Top: the same physical state and seed under nominal observation. Bottom: under the scenario's "
                   "observation conditions. Any difference between the rows is caused by observation only.")
        image_row(list(nominal.frames), [f"nominal t={i}" for i in range(len(nominal.frames))], 110)
        image_row(list(sample.frames), [f"stressed t={i}" for i in range(len(sample.frames))], 110)
    with tab3:
        st.dataframe(ground_truth_frame(sample), hide_index=True, width="stretch")
        json_block(record.spec.model_dump(mode="json"), "Scenario spec (reproducible query)")
        json_block(record.ground_truth.model_dump(mode="json"), "Ground truth")
        json_block({"context": record.context}, "Operating context visible to the model")

    st.subheader("Predictions")
    recorded = db.latest_prediction(sample_id)
    gt = record.ground_truth
    st.write(f"**Ground truth:** state changed = {gt.state_changed}, defect = {gt.defect_type.value}, "
             f"severity = {gt.final_severity:.2f}, observable = {gt.observable}, "
             f"expected decision = {gt.expected_decision.value}")
    if recorded:
        p = recorded["prediction"]
        st.write(f"**Recorded prediction** by `{recorded['model_version']}` (campaign {recorded['campaign_id']}, "
                 f"iteration {recorded['iteration']}): {DECISION_ICON[p['decision']]}, "
                 f"P(change) {pct(p['change_probability'])}, type {p['predicted_type']}, "
                 f"entropy {p['entropy']:.3f}")
    version = production_version()
    if version and st.button(f"Run current production model ({version}) on this scenario"):
        predictor = predictor_for(version)
        batch = predictor.predict(sample.frames[None], sample.reference[None],
                                  encode_context(sample.context, record.environment, ctx.config)[None])
        p = batch.row(0)
        st.write(f"**Now:** {DECISION_ICON[p['decision']]}, P(change) {pct(p['change_probability'])}, "
                 f"type {p['predicted_type']}, severity {p['predicted_severity']:.2f}, entropy {p['entropy']:.3f}")
