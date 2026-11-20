"""Campaign runner: live view of a campaign's real backend execution, with pause / resume / stop."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.physical_state.agent.campaign_runner import request_control
from src.physical_state.agent.graph import STAGES
from src.physical_state.dashboard.common import (
    active_jobs,
    badge,
    get_ctx,
    job_panel,
    line_chart,
    pct,
    start_job,
)

EDGES = [(STAGES[i][0], STAGES[i + 1][0]) for i in range(14)] + [
    ("check_iteration_limit", "select_next_stress_conditions"), ("check_iteration_limit", "prepare_retraining_dataset"),
    ("check_iteration_limit", "generate_final_report"), ("prepare_retraining_dataset", "human_approval_gate"),
    ("human_approval_gate", "retrain_model"), ("retrain_model", "run_regression_evaluation"),
    ("run_regression_evaluation", "register_updated_model"),
    ("register_updated_model", "select_next_stress_conditions"), ("register_updated_model", "generate_final_report"),
    ("human_approval_gate", "generate_final_report"), ("prepare_retraining_dataset", "generate_final_report")]
LABELS = {name: label for name, label, _ in STAGES}


def stage_states(events: list[dict]) -> tuple[dict[str, str], str | None]:
    state: dict[str, str] = {}
    active = None
    for event in events:
        stage = event["payload"].get("stage")
        if event["event_type"] == "stage_started":
            state[stage], active = "active", stage
        elif event["event_type"] == "stage_completed":
            state[stage] = "done"
            if active == stage:
                active = None
        elif event["event_type"] == "stage_failed":
            state[stage], active = "failed", stage
    return state, active


def graph_dot(states: dict[str, str], active: str | None, campaign_status: str) -> str:
    colours = {"done": "#d7f0dc", "active": "#ffd666", "failed": "#ffb3b3"}
    lines = ['digraph { rankdir=TB; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, '
             'fillcolor="#f2f4f7"]; edge [color="#9aa4b2"];']
    for name, label, _ in STAGES:
        fill = colours.get(states.get(name, ""), "#f2f4f7")
        if name == active and campaign_status in ("paused", "awaiting_approval"):
            fill = "#ffe58f"
        pen = ', penwidth=3, color="#d48806"' if name == active else ""
        lines.append(f'{name} [label="{label}", fillcolor="{fill}"{pen}];')
    for a, b in EDGES:
        lines.append(f"{a} -> {b};")
    lines.append("}")
    return "\n".join(lines)


def describe(event: dict) -> str | None:
    p, kind = event["payload"], event["event_type"]
    if kind == "stage_completed":
        update = p.get("update", {})
        extra = ""
        if p["stage"] == "generate_observations":
            extra = f" — rendered {update.get('observations', {}).get('rendered')} sequences"
        elif p["stage"] == "analyze_failures":
            extra = f" — failure rate {pct(update.get('policy_failure_rate'))}"
        elif p["stage"] == "persist_hard_cases":
            extra = f" — new hard cases {update.get('persisted', {}).get('inserted')}"
        elif p["stage"] == "check_iteration_limit":
            extra = f" — next: {update.get('next_action')} {update.get('stop_reason') or ''}"
        elif p["stage"] == "run_regression_evaluation":
            extra = f" — gate {update.get('regression', {}).get('status')}"
        return f"✔ {LABELS.get(p['stage'], p['stage'])}{extra}"
    if kind == "stage_failed":
        return f"✖ {LABELS.get(p['stage'], p['stage'])}: {p['error']}"
    if kind == "training_epoch":
        return f"· epoch {p['epoch']} of {p['version']}: val loss {p['val_loss']:.3f}, val bal. acc {p['val_balanced_accuracy']:.3f}"
    if kind in ("approval_requested", "campaign_paused", "campaign_resumed", "control_requested", "model_promoted",
                "model_rejected", "retraining_reviewed", "regression_gate", "campaign_started"):
        return f"● {kind.replace('_', ' ')}: " + ", ".join(f"{k}={v}" for k, v in p.items()
                                                          if k not in ("config", "checks", "counts", "headline"))[:220]
    return None


def render() -> None:
    ctx = get_ctx()
    db = ctx.database
    st.title("Campaign runner")
    campaigns = db.list_campaigns()
    if not campaigns:
        st.info("No campaigns yet. Configure one on the Campaign Configuration page.")
        return
    ids = [c["campaign_id"] for c in campaigns]
    default = st.session_state.get("runner_campaign")
    campaign_id = st.selectbox("Campaign", ids, index=ids.index(default) if default in ids else 0)
    st.session_state["runner_campaign"] = campaign_id

    campaign = db.get_campaign(campaign_id)
    status = campaign["status"]
    jobs = [j for j in ctx.jobs.list(kind="campaign", limit=30) if campaign_id in j["label"]]
    process_running = any(j["state"] in ("running", "starting") for j in jobs)
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 2])
    c1.markdown(f"### {badge(status)}")
    if c2.button("⏸ Pause", disabled=status != "running"):
        request_control(ctx, campaign_id, "pause")
        st.toast("Pause requested: the agent pauses at the end of the current iteration.")
    if c3.button("▶ Resume", disabled=status != "paused" or process_running):
        start_job("campaign", ["campaign-resume", "--campaign-id", campaign_id], f"Resume {campaign_id}")
        st.rerun()
    if c4.button("⏹ Stop", disabled=status not in ("running", "paused")):
        request_control(ctx, campaign_id, "stop")
        if status == "paused" and not process_running:
            start_job("campaign", ["campaign-resume", "--campaign-id", campaign_id], f"Stop {campaign_id}")
        st.toast("Stop requested: the campaign finishes at the next iteration boundary and writes its report.")
    if status == "awaiting_approval":
        c5.warning("Waiting for human approval of the retraining batch")
        if c5.button("Open Retraining Centre"):
            st.switch_page(st.session_state["page_retraining"])
    if campaign["control_request"] != "none":
        st.caption(f"Pending control request: **{campaign['control_request']}** (applied at the next iteration boundary)")
    cfg = campaign["config"]
    st.caption(f"Environments: {cfg['environments']} · objective: {cfg['objective']} · mode: {cfg['testing_mode']} · "
               f"{cfg['max_iterations']} iterations/round × {cfg['scenarios_per_iteration']} scenarios · "
               f"retraining rounds: {cfg['retraining_rounds']} · approval: {cfg['approval_mode']}")

    @st.fragment(run_every="2s" if status == "running" or process_running else None)
    def live() -> None:
        campaign_now = db.get_campaign(campaign_id)
        events = db.list_events(campaign_id=campaign_id, limit=100000)
        states, active = stage_states(events)
        iterations = db.list_iterations(campaign_id)
        decisions = db.list_decisions(campaign_id)
        done = [i for i in iterations if i["status"] == "completed"]
        total = cfg["max_iterations"] * max(1, cfg["retraining_rounds"])
        st.progress(min(1.0, len(done) / total),
                    text=f"{len(done)} of up to {total} testing iterations completed · current stage: "
                         f"{LABELS.get(active, '—') if campaign_now['status'] in ('running', 'paused', 'awaiting_approval') else campaign_now['status']}")
        left, right = st.columns([2, 3])
        with left:
            st.subheader("LangGraph state machine")
            st.graphviz_chart(graph_dot(states, active, campaign_now["status"]), width="stretch")
        with right:
            if decisions:
                latest = decisions[-1]["decision"]
                st.subheader(f"Agent decision · iteration {latest['iteration']}")
                st.write(latest["summary"])
                st.caption(f"Evidence: {latest['evidence']['total_trials']} trials over "
                           f"{latest['evidence']['cells_tested']} tested cells "
                           f"({latest['evidence']['sufficiency']}); model {latest.get('model_version')}")
                st.dataframe(pd.DataFrame([{
                    "environment": s["environment"], "condition": s["condition"],
                    "severity bin": s["severity_bin"], "physical state": s["physical_state"], "samples": s["samples"],
                    "strategy": s["strategy"], "past failures": f"{s['failures']}/{s['trials']}",
                    "posterior": s["posterior_mean"], "reason": s["reason"]} for s in latest["selected"]]),
                    hide_index=True, width="stretch")
            st.subheader("Live log")
            log = [line for line in (describe(e) for e in events[-60:]) if line]
            st.code("\n".join(log[-25:]) or "waiting for the first stage…", language="text")

        if done:
            st.subheader("Performance per iteration (scenarios chosen by the agent)")
            rows = []
            for item in done:
                m = item["metrics"]
                rows.append({"iteration": item["iteration"], "round": m["round"], "model": item["model_version"],
                             "samples": m["samples"], "failures": m["policy_failures"],
                             "failure rate": m["policy_failure_rate"],
                             "false alarms (shift)": m["metrics"]["false_alarm_rate_under_shift"],
                             "miss rate": m["metrics"]["miss_rate"],
                             "escalated": m["uncertainty"]["escalated"],
                             "new hard cases": m["persisted"]["inserted"]})
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, width="stretch")
            melted = df.melt(id_vars=["iteration"], value_vars=["failure rate", "false alarms (shift)", "miss rate"],
                             var_name="metric", value_name="value").dropna()
            line_chart(melted, "iteration", "value", color="metric", title="Failure rates of the tested scenarios")
            with st.expander("All agent decisions (reasoning and evidence)"):
                for d in decisions:
                    decision = d["decision"]
                    st.markdown(f"**Iteration {decision['iteration']}** · {decision['summary']}")
                    for s in decision["selected"]:
                        st.caption(f"`{s['cell']}` × {s['samples']}: {s['reason']}")
        summary = campaign_now.get("summary") or {}
        if campaign_now["status"] in ("completed", "stopped", "failed"):
            st.subheader("Outcome")
            if summary.get("error"):
                st.error(f"Failed at {summary.get('failed_stage')}: {summary['error']}")
            st.write(f"Stop reason: {summary.get('stop_reason') or 'completed all rounds'} · final model: "
                     f"`{summary.get('final_model_version')}`")
            for r in summary.get("rounds", []):
                st.write(f"Round {r['round']}: candidate `{r['candidate_version']}` → regression gate "
                         f"**{badge(r['regression_status'])}**; model after round: `{r['model_after_round']}`")
            report = ctx.config.path("reports") / f"campaign_{campaign_id}.md"
            if report.is_file():
                st.download_button("Download campaign report (Markdown)", report.read_text(encoding="utf-8"),
                                   file_name=report.name)
        if jobs:
            with st.expander("Backend process log"):
                job_panel(get_ctx().jobs.get(jobs[0]["job_id"]), key="runner")

    live()
