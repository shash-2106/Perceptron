"""Retraining centre: human approval of proposed batches, training monitor, checkpoint history, version comparison."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.dashboard.common import (
    active_jobs,
    badge,
    get_ctx,
    image_row,
    line_chart,
    pct,
    render_spec,
    start_job,
)
from src.physical_state.hard_cases.curator import review_training_run


def approval_section(run: dict) -> None:
    ctx = get_ctx()
    db = ctx.database
    manifest = run["manifest"]
    counts = manifest["counts"]
    campaign_id = manifest["campaign_id"]
    st.subheader(f"Proposed batch `{run['run_id']}` (campaign `{campaign_id}`)")
    c = st.columns(4)
    c[0].metric("Hard cases", counts["total"])
    c[1].metric("Training / validation", f"{counts['train']} / {counts['val']}",
                help=f"Split by scenario family ({counts['families']} families) to prevent leakage")
    c[2].metric("Parent model", run["parent_version"])
    c[3].metric("Leakage check", manifest["leakage_check"]["status"],
                help=f"checked against {manifest['leakage_check']['checked_against_samples']} fixed-split samples")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame(counts["by_category"].items(), columns=["failure category", "cases"]), hide_index=True)
    c2.dataframe(pd.DataFrame(counts["by_environment"].items(), columns=["environment", "cases"]), hide_index=True)
    st.caption(f"Training will mix these cases with {int(100 * manifest['replay_fraction'])} % replay of the original "
               f"training data (limits forgetting), then run the regression gate before any model replacement.")

    cases = db.list_hard_cases(case_ids=manifest["case_ids"])
    with st.expander(f"Inspect the cases ({len(cases)}) and reject wrong ones", expanded=True):
        reject: list[str] = []
        for case in cases[:24]:
            record = db.get_sample(case["sample_id"])
            sample = render_spec(record.spec)
            gt, pred = case["details"]["ground_truth"], case["details"]["prediction"]
            cols = st.columns([3, 2, 1])
            with cols[0]:
                image_row([sample.reference, sample.frames[0], sample.frames[-1]], ["reference", "t=0", "final"], 90)
            cols[1].markdown(f"**{case['failure_category']}** · {case['environment']}  \n{case['details']['conditions']}"
                             f"  \nGT: changed={gt['state_changed']}, {gt['defect_type']}  \nPred: {pred['decision']}, "
                             f"P={pct(pred['change_probability'])}")
            if cols[2].checkbox("reject", key=f"rej-{run['run_id']}-{case['case_id']}",
                                value=case["label_status"] == "human_rejected"):
                reject.append(case["case_id"])
        if len(cases) > 24:
            st.caption(f"{len(cases) - 24} more cases are in the batch (see Failure Gallery).")
    reviewer = st.session_state.get("reviewer", "")
    note = st.text_input("Review note", key=f"note-{run['run_id']}")
    if not reviewer:
        st.warning("Enter your reviewer name in the sidebar to approve or reject.")
    busy = bool(active_jobs("campaign"))
    c1, c2 = st.columns(2)
    if c1.button(f"✔ Approve batch ({len(cases) - len(reject)} cases) and resume campaign", type="primary",
                 disabled=not reviewer or busy, key=f"approve-{run['run_id']}"):
        try:
            review_training_run(db, run["run_id"], approved=True, reviewer=reviewer, note=note, rejected_case_ids=reject)
        except PerceptronError as exc:
            st.error(str(exc))
            return
        start_job("campaign", ["campaign-resume", "--campaign-id", campaign_id], f"Resume {campaign_id} (approved)")
        st.session_state["runner_campaign"] = campaign_id
        st.switch_page(st.session_state["page_runner"])
    if c2.button("✖ Reject batch and finish campaign", disabled=not reviewer or busy, key=f"reject-{run['run_id']}"):
        review_training_run(db, run["run_id"], approved=False, reviewer=reviewer, note=note or "rejected",
                            rejected_case_ids=reject)
        start_job("campaign", ["campaign-resume", "--campaign-id", campaign_id], f"Resume {campaign_id} (rejected)")
        st.rerun()


def render() -> None:
    ctx = get_ctx()
    db = ctx.database
    st.title("Retraining centre")
    runs = db.list_training_runs()
    proposed = [r for r in runs if r["status"] == "proposed"]
    st.header("Awaiting approval")
    if not proposed:
        st.info("No retraining batch is waiting for approval.")
    for run in proposed:
        approval_section(run)

    st.header("Training runs")
    if runs:
        st.dataframe(pd.DataFrame([{
            "run": r["run_id"], "status": badge(r["status"]), "parent": r["parent_version"],
            "candidate": r["candidate_version"], "cases": r["manifest"]["counts"]["total"],
            "approval": (r["approval"] or {}).get("mode"), "reviewer": (r["approval"] or {}).get("reviewer"),
            "error": r["error"], "created": r["created_at"][:19]} for r in runs]), hide_index=True,
            width="stretch")

    st.header("Training monitor")
    epochs = [e for e in db.list_events(limit=100000) if e["event_type"] == "training_epoch"]
    if not epochs:
        st.info("No training epochs recorded yet.")
    else:
        versions = list(dict.fromkeys(e["payload"]["version"] for e in reversed(epochs)))
        version = st.selectbox("Model being / been trained", versions)

        @st.fragment(run_every="3s" if active_jobs() else None)
        def monitor() -> None:
            rows = [e["payload"] for e in db.list_events(limit=100000)
                    if e["event_type"] == "training_epoch" and e["payload"]["version"] == version]
            df = pd.DataFrame([{"epoch": r["epoch"], "train loss": r["train_loss"], "validation loss": r["val_loss"],
                                "val balanced accuracy": r["val_balanced_accuracy"], "seconds": r["seconds"]}
                               for r in rows])
            if df.empty:
                return
            c1, c2 = st.columns(2)
            with c1:
                line_chart(df.melt("epoch", ["train loss", "validation loss"], var_name="series"), "epoch", "value",
                           color="series", title="Loss", y_format=".2f")
            with c2:
                line_chart(df, "epoch", "val balanced accuracy", title="Validation balanced accuracy")
        monitor()

    st.header("Checkpoint history")
    models = db.list_model_versions()
    st.dataframe(pd.DataFrame([{
        "version": m["version"], "status": badge(m["status"]), "parent": m["parent_version"],
        "origin": (m["metrics"] or {}).get("origin", "scratch"), "training run": m["training_run_id"],
        "sha256": m["checkpoint_sha256"][:12], "created": m["created_at"][:19]} for m in models]),
        hide_index=True, width="stretch")
    st.caption("Checkpoints are immutable and never deleted; only the registry status changes (production / "
               "candidate / rejected / archived).")

    st.header("Compare two versions")
    evaluations = db.latest_evaluations()
    evaluated = sorted({e["model_version"] for e in evaluations})
    if len(evaluated) >= 2:
        c1, c2 = st.columns(2)
        a = c1.selectbox("Version A", evaluated, index=0)
        b = c2.selectbox("Version B", evaluated, index=len(evaluated) - 1)
        rows = []
        for e in evaluations:
            if e["model_version"] in (a, b):
                h = e["report"]["headline"]
                rows.append({"split": e["eval_set"], "version": e["model_version"],
                             "balanced accuracy": h["balanced_accuracy"],
                             "false alarms under shift": h["false_alarm_rate_under_shift"],
                             "miss rate": h["miss_rate"], "ECE": h["ece"]})
        df = pd.DataFrame(rows)
        if not df.empty:
            pivot = df.pivot_table(index="split", columns="version",
                                   values=["balanced accuracy", "false alarms under shift", "miss rate", "ECE"])
            st.dataframe(pivot.style.format("{:.3f}", na_rep="n/a"), width="stretch")
        gates = [r for r in db.list_regressions() if {r["candidate_version"], r["baseline_version"]} == {a, b}]
        for gate in gates:
            st.write(f"Regression gate {badge(gate['status'])}: " + "; ".join(gate["report"].get("reasons", [])))
    else:
        st.info("Evaluate at least two model versions to compare them.")
