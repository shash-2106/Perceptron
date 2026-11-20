"""Experiments: run the comparison protocol and inspect its measured results."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from src.physical_state.dashboard.common import active_jobs, bar_chart, env_label, get_ctx, job_panel, line_chart, \
    start_job
from src.physical_state.evaluation.experiment_runner import experiment_dir

APPROACH_HELP = {
    "frame_only": "frame-level anomaly detection baseline (no temporal model, reference or context)",
    "temporal": "temporal + contextual estimator trained on base data, no loop",
    "open_loop": "temporal model fine-tuned on randomised synthetic data (same budget as closed loop)",
    "closed_loop": "temporal model improved by the agent (adaptive search → mine → retrain → gate)",
    "closed_loop_random": "same loop but with a non-adaptive random search policy",
}


def list_experiments() -> list[str]:
    root = get_ctx().config.path("reports") / "experiments"
    if not root.is_dir():
        return []
    return sorted((p.name for p in root.iterdir() if (p / "results.json").is_file() or (p / "config.json").is_file()),
                  reverse=True)


def interpretation(aggregate: dict, n_seeds: int) -> list[str]:
    notes = []

    def value(approach: str, split: str, key: str):
        cell = aggregate.get(approach, {}).get(split, {}).get(key)
        return None if cell is None else cell["mean"]

    for split in ("test_hard", "test_heldout_combo"):
        closed, opened = value("closed_loop", split, "balanced_accuracy"), value("open_loop", split, "balanced_accuracy")
        base = value("temporal", split, "balanced_accuracy")
        fa_c, fa_o, fa_b = (value(a, split, "false_alarm_rate_under_shift") for a in ("closed_loop", "open_loop", "temporal"))
        if None in (closed, opened, base):
            continue
        notes.append(f"**{split}**: balanced accuracy temporal {base:.3f} → open loop {opened:.3f} / closed loop "
                     f"{closed:.3f} (closed − open = {closed - opened:+.3f}). False alarms under shift: temporal "
                     f"{fa_b:.3f}, open {fa_o:.3f}, closed {fa_c:.3f}.")
    frame, temporal = value("frame_only", "test_hard", "balanced_accuracy"), value("temporal", "test_hard", "balanced_accuracy")
    if frame is not None and temporal is not None:
        notes.append(f"Temporal/contextual reasoning vs frame-only on test_hard: {temporal:.3f} vs {frame:.3f} "
                     f"({temporal - frame:+.3f}).")
    if n_seeds < 3:
        notes.append(f"Only {n_seeds} seed(s): differences of a few points can be run-to-run noise. Run ≥ 3 seeds "
                     "before drawing conclusions.")
    return notes


def render() -> None:
    ctx = get_ctx()
    st.title("Experiments")
    st.write("Runs the full comparison protocol on identical held-out test splits: **frame-only** baseline, "
             "**temporal** model without the loop, **open-loop** synthetic fine-tuning and the **closed-loop** agent. "
             "The open-loop baseline receives exactly as many new training sequences per round and environment as "
             "the closed loop mined, and both pass the same regression gate.")
    with st.expander("Run a new experiment", expanded=not list_experiments()):
        preset = st.radio("Preset", ["Full protocol (≈50 min per seed)", "Quick live demo (≈10 min)"], horizontal=True,
                          help="The quick preset trains for fewer epochs and runs one round: it demonstrates the "
                               "pipeline end to end, but its numbers are weaker than a full run and not for reporting.")
        quick = preset.startswith("Quick")
        c = st.columns(4)
        experiment_id = c[0].text_input("Experiment ID", f"{'quick' if quick else 'exp'}-"
                                        f"{datetime.now().strftime('%m%d-%H%M')}")
        seeds = c[1].multiselect("Seeds", [0, 1, 2, 3, 4], default=[0])
        rounds = c[2].number_input("Retraining rounds", 1, 4, 1 if quick else 2, key=f"rounds-{quick}")
        iterations = c[3].number_input("Iterations per round", 1, 10, 2 if quick else 3, key=f"iter-{quick}")
        c = st.columns(4)
        scenarios = c[0].number_input("Scenarios per iteration", 8, 256, 32 if quick else 48, step=8,
                                      key=f"scen-{quick}")
        base_epochs = c[1].number_input("Base-model epochs", 1, 60, 4 if quick else ctx.config.training.epochs,
                                        key=f"epochs-{quick}")
        retrain_epochs = c[2].number_input("Fine-tuning epochs", 1, 30, 3 if quick else ctx.config.retraining.epochs,
                                           key=f"retrain-{quick}")
        mc = c[3].number_input("MC passes for test evaluation", 1, 30,
                               4 if quick else ctx.config.inference.mc_dropout_samples, key=f"mc-{quick}")
        random_policy = st.checkbox("Also run the loop with a random (non-adaptive) policy", value=False,
                                    help="Isolates the value of the adaptive policy from the value of retraining")
        loops = 2 if random_policy else 1
        evaluated_models = 2 + rounds * (1 + loops)
        minutes = max(len(seeds), 1) * (2 * base_epochs * 0.55 + rounds * (1 + iterations * 0.3) * loops
                                        + rounds * 2.5 + evaluated_models * 1.2 * mc / 10 + 1)
        st.caption(f"Rough runtime on a laptop CPU: ~{minutes:.0f} minutes (it runs in the background).")
        values = {"experiment_id": experiment_id, "seeds": seeds or [0], "rounds": int(rounds),
                  "iterations_per_round": int(iterations), "scenarios_per_iteration": int(scenarios),
                  "base_epochs": int(base_epochs), "retrain_epochs": int(retrain_epochs), "eval_mc_samples": int(mc),
                  "include_random_policy": random_policy}
        exists = experiment_id in list_experiments()
        if exists:
            st.warning("An experiment with this ID exists; re-running resumes it and reuses finished models/campaigns.")
        if st.button("Start experiment", type="primary", disabled=bool(active_jobs("experiment"))):
            start_job("experiment", ["experiment", "--config-json", json.dumps(values)], f"Experiment {experiment_id}")
            st.rerun()

    running = active_jobs("experiment")
    if running:
        @st.fragment(run_every="5s")
        def progress() -> None:
            job = get_ctx().jobs.get(running[0]["job_id"])
            st.subheader("Experiment in progress")
            experiment_id_running = job["label"].replace("Experiment ", "")
            events = [e for e in get_ctx().database.list_events(campaign_id=experiment_id_running, limit=100000)
                      if e["event_type"] == "experiment_progress"]
            for event in events[-12:]:
                st.write(f"· {event['created_at'][11:19]} — {event['payload']['message']}")
            job_panel(job, lines=12, key="exp")
        progress()

    experiments = [e for e in list_experiments() if (experiment_dir(ctx, e) / "results.json").is_file()]
    if not experiments:
        st.info("No completed experiment yet.")
        return
    st.header("Results")
    chosen = st.selectbox("Experiment", experiments)
    results = json.loads((experiment_dir(ctx, chosen) / "results.json").read_text(encoding="utf-8"))
    aggregate = results["aggregate"]
    st.caption(f"Seeds {results['config']['seeds']} · environments {results['environments']} · finished "
               f"{results['finished_at'][:19]} · measured on held-out test splits")
    for note in interpretation(aggregate, len(results["config"]["seeds"])):
        st.markdown(f"- {note}")
    rows = []
    for approach, splits in aggregate.items():
        for split, metrics in splits.items():
            for key, cell in metrics.items():
                rows.append({"approach": approach, "split": split, "metric": key, "mean": cell["mean"],
                             "std": cell["std"], "seeds": cell["n_seeds"]})
    df = pd.DataFrame(rows)
    for metric, title in (("balanced_accuracy", "Balanced accuracy ↑"),
                          ("false_alarm_rate_under_shift", "False physical-state alarms under observation shift ↓"),
                          ("miss_rate", "Missed genuine state changes ↓"), ("ece", "Calibration error (ECE) ↓"),
                          ("decision_accuracy", "Decision accuracy incl. escalation ↑")):
        bar_chart(df[df["metric"] == metric], "split", "mean", color="approach", title=title)
    st.dataframe(df.pivot_table(index=["split", "approach"], columns="metric", values="mean").style.format(
        "{:.3f}", na_rep="n/a"), width="stretch")
    st.markdown("\n".join(f"- **{k}**: {v}" for k, v in APPROACH_HELP.items() if k in aggregate))

    st.subheader("Improvement across closed-loop iterations (test_hard)")
    curve = []
    for seed in results["per_seed"]:
        for approach, points in seed["round_curves"].items():
            for p in points:
                curve.append({"round": p["round"], "approach": f"{approach} (seed {seed['seed']})",
                              "balanced accuracy": p["balanced_accuracy"],
                              "false alarms under shift": p["false_alarm_rate_under_shift"], "gate": p["gate"]})
    curve_df = pd.DataFrame(curve)
    c1, c2 = st.columns(2)
    with c1:
        line_chart(curve_df, "round", "balanced accuracy", color="approach", title="Balanced accuracy per round")
    with c2:
        line_chart(curve_df, "round", "false alarms under shift", color="approach", title="False alarms per round")
    st.caption("Round 0 is the temporal model before any retraining. Each later point is that round's candidate; "
               "the 'gate' column shows whether it passed the regression gate (only PASS candidates are adopted).")
    st.dataframe(curve_df, hide_index=True, width="stretch")

    st.subheader("By scenario (test_hard, first seed)")
    seed = results["per_seed"][0]
    env_rows = []
    for approach, version in seed["final_models"].items():
        for row in seed["evaluations"][version]["test_hard"]["by_environment"]:
            env_rows.append({"approach": approach, "environment": env_label(row["group"]),
                             "balanced accuracy": row["balanced_accuracy"], "false alarm rate": row["false_alarm_rate"]})
    env_df = pd.DataFrame(env_rows)
    bar_chart(env_df, "environment", "balanced accuracy", color="approach", title="Balanced accuracy by scenario")
    bar_chart(env_df, "environment", "false alarm rate", color="approach", title="False alarm rate by scenario")
    report = experiment_dir(ctx, chosen) / "report.md"
    c1, c2 = st.columns(2)
    c1.download_button("Download results.json", json.dumps(results, indent=1), file_name=f"{chosen}_results.json")
    if report.is_file():
        c2.download_button("Download report.md", report.read_text(encoding="utf-8"), file_name=f"{chosen}_report.md")
