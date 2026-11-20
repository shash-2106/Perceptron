"""Node implementations of the closed-loop campaign graph.

Each node does one real piece of work and returns a small JSON-safe state
update. Bulky per-iteration data (specs, rendered arrays, predictions, failure
analyses) lives in files under ``artifacts/physical_state/campaigns/<id>/iter_NNN/``.
Nodes are written to be re-runnable, because LangGraph re-executes a node that
was interrupted (pause / human approval).
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
from langgraph.types import interrupt

from src.physical_state.agent.adaptive_policy import discount, failure_table, select_cells, update_stats
from src.physical_state.agent.campaign_config import CampaignConfig
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.schemas import ScenarioSpec, utc_now
from src.physical_state.core.seeding import derive_seed
from src.physical_state.evaluation.failure_analyzer import analyze_batch, category_counts
from src.physical_state.evaluation.metrics import compute_metrics, headline
from src.physical_state.evaluation.regression import run_regression_gate
from src.physical_state.hard_cases.curator import propose_batch, review_training_run
from src.physical_state.hard_cases.miner import persist_hard_cases, select_failures, verify_determinism
from src.physical_state.perception.inference import PredictionBatch, Predictor
from src.physical_state.runtime import AppContext
from src.physical_state.simulation.registry import create_simulators
from src.physical_state.simulation.sampler import Cell, ScenarioSampler
from src.physical_state.training.dataset import SequenceArrays, datasets_ready, render_specs
from src.physical_state.training.model_store import load_predictor
from src.physical_state.training.retraining import execute_training_run

_PREDICTORS: dict[str, Predictor] = {}


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    temporary.replace(path)


def _json_read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def campaign_dir(ctx: AppContext, campaign_id: str) -> Path:
    return ctx.config.path("artifacts_root") / "campaigns" / campaign_id


def iteration_dir(ctx: AppContext, state: dict) -> Path:
    return campaign_dir(ctx, state["campaign_id"]) / f"iter_{state['iteration']:03d}"


def save_predictions(path: Path, batch: PredictionBatch) -> None:
    np.savez(path, **{f.name: getattr(batch, f.name) for f in fields(PredictionBatch)})


def load_predictions(path: Path) -> PredictionBatch:
    with np.load(path, allow_pickle=False) as data:
        return PredictionBatch(**{f.name: data[f.name] for f in fields(PredictionBatch)})


def predictor_for(ctx: AppContext, version: str) -> Predictor:
    if version not in _PREDICTORS:
        _PREDICTORS[version], _ = load_predictor(ctx.config, ctx.database, version)
    return _PREDICTORS[version]


def build_nodes(ctx: AppContext) -> dict[str, Any]:
    config, db = ctx.config, ctx.database

    def cfg(state: dict) -> CampaignConfig:
        return CampaignConfig.model_validate(state["config"])

    # ------------------------------------------------------------------ set-up

    def initialize_campaign(state: dict) -> dict:
        c = cfg(state)
        directory = campaign_dir(ctx, c.campaign_id)
        directory.mkdir(parents=True, exist_ok=True)
        _json_write(directory / "config.json", c.model_dump())
        db.update_campaign_status(c.campaign_id, "running")
        return {"status": "running", "round": 0, "iteration": 0, "round_iteration": 0, "policy_stats": {},
                "iteration_summaries": [], "rounds": [], "used_case_ids": [], "hard_case_ids": [],
                "started_at": utc_now()}

    def validate_configuration(state: dict) -> dict:
        c = cfg(state)
        c.require_valid(config)
        if c.objective == "improve_robustness" and not datasets_ready(config, c.environments):
            raise PerceptronError("Retraining needs the fixed dataset splits (replay + regression gate). "
                                  "Generate datasets first.")
        cells = c.cells(config)
        return {"cell_count": len(cells)}

    def select_scenario_adapters(state: dict) -> dict:
        simulators = create_simulators(config, cfg(state).environments)
        return {"adapters": [{"environment": name, "adapter": type(sim).__name__,
                              "conditions": list(sim.env_config.observation_conditions),
                              "defect_types": [d.value for d in sim.env_config.defect_types]}
                             for name, sim in simulators.items()]}

    def load_current_model(state: dict) -> dict:
        c = cfg(state)
        version = state.get("model_version") or c.model_version or (db.get_production_model() or {}).get("version")
        if not version:
            raise PerceptronError("No model to test: train an initial model first")
        predictor_for(ctx, version)  # verifies checkpoint hash and loads it
        db.set_campaign_summary(c.campaign_id, {"phase": "testing"}, version)
        return {"model_version": version, "base_model_version": state.get("base_model_version") or version}

    # ------------------------------------------------------------------ one testing iteration

    def select_next_stress_conditions(state: dict) -> dict:
        c = cfg(state)
        iteration = state["iteration"] + 1
        decision = select_cells(c.cells(config), state.get("policy_stats", {}), budget=c.scenarios_per_iteration,
                                cells_per_iteration=c.cells_per_iteration, mode=c.testing_mode, seed=c.seed,
                                iteration=iteration)
        decision.update({"round": state["round"], "model_version": state["model_version"]})
        db.record_decision(c.campaign_id, iteration, decision)
        db.upsert_iteration(c.campaign_id, iteration, status="running", model_version=state["model_version"])
        return {"iteration": iteration, "round_iteration": state["round_iteration"] + 1, "decision": decision}

    def generate_test_scenarios(state: dict) -> dict:
        c = cfg(state)
        sampler = ScenarioSampler(config)
        entries = []
        for selected in state["decision"]["selected"]:
            cell = Cell.from_key(selected["cell"])
            for j in range(selected["samples"]):
                seed = derive_seed(c.seed, c.campaign_id, state["iteration"], cell.key, j)
                spec = sampler.spec_for_cell(cell, seed)
                entries.append({"cell": cell.key, "spec": spec.model_dump(mode="json")})
        _json_write(iteration_dir(ctx, state) / "specs.json", entries)
        return {"scenario_count": len(entries)}

    def generate_observations(state: dict) -> dict:
        entries = _json_read(iteration_dir(ctx, state) / "specs.json")
        specs = [ScenarioSpec.model_validate(e["spec"]) for e in entries]
        rendered, arrays = render_specs(config, specs, database=db, campaign_id=state["campaign_id"],
                                        iteration=state["iteration"])
        arrays.save(iteration_dir(ctx, state) / "arrays.npz")
        return {"observations": {"rendered": len(rendered),
                                 "geometry_modified": sum(r.geometry_modified for r in rendered),
                                 "unobservable": int((~arrays.observable).sum())}}

    def run_perception_inference(state: dict) -> dict:
        directory = iteration_dir(ctx, state)
        arrays = SequenceArrays.load(directory / "arrays.npz")
        predictor = predictor_for(ctx, state["model_version"])
        batch = predictor.predict_arrays(arrays)
        save_predictions(directory / "predictions.npz", batch)
        db.insert_predictions([{
            "sample_id": str(arrays.sample_ids[i]), "model_version": state["model_version"],
            "campaign_id": state["campaign_id"], "iteration": state["iteration"],
            "decision": str(batch.decisions[i]), "change_probability": float(batch.change_probability[i]),
            "predicted_type": str(batch.predicted_type[i]), "predicted_severity": float(batch.severity[i]),
            "uncertainty": float(batch.entropy[i]), "prediction": batch.row(i),
        } for i in range(len(arrays))])
        return {"inference": {"samples": len(arrays), "model_version": state["model_version"],
                              "mc_samples": predictor.mc_samples}}

    def estimate_uncertainty(state: dict) -> dict:
        directory = iteration_dir(ctx, state)
        arrays = SequenceArrays.load(directory / "arrays.npz")
        batch = load_predictions(directory / "predictions.npz")
        escalated = batch.decisions == "ambiguous"
        unobservable = ~arrays.observable
        return {"uncertainty_summary": {
            "mean_entropy": round(float(batch.entropy.mean()), 4),
            "mean_mutual_information": round(float(batch.mutual_information.mean()), 4),
            "escalated": int(escalated.sum()),
            "unobservable": int(unobservable.sum()),
            "unobservable_escalated": int((escalated & unobservable).sum()),
            "observable_escalated": int((escalated & ~unobservable).sum()),
            "threshold": predictor_for(ctx, state["model_version"]).uncertainty_threshold,
        }}

    def evaluate_predictions(state: dict) -> dict:
        directory = iteration_dir(ctx, state)
        arrays = SequenceArrays.load(directory / "arrays.npz")
        batch = load_predictions(directory / "predictions.npz")
        predictor = predictor_for(ctx, state["model_version"])
        report = compute_metrics(arrays, batch, change_threshold=predictor.change_threshold,
                                 severity_bin_edges=config.settings.severity.bin_edges, include_curves=False)
        _json_write(directory / "metrics.json", report)
        return {"iteration_metrics": headline(report)}

    def analyze_failures(state: dict) -> dict:
        directory = iteration_dir(ctx, state)
        arrays = SequenceArrays.load(directory / "arrays.npz")
        batch = load_predictions(directory / "predictions.npz")
        analyses = analyze_batch(arrays, batch, change_threshold=predictor_for(ctx, state["model_version"]).change_threshold)
        _json_write(directory / "analyses.json", analyses)
        policy_failures = sum(a["policy_failure"] for a in analyses)
        return {"failure_counts": category_counts(analyses),
                "policy_failure_rate": round(policy_failures / max(len(analyses), 1), 4)}

    def mine_hard_cases(state: dict) -> dict:
        directory = iteration_dir(ctx, state)
        candidates = select_failures(_json_read(directory / "analyses.json"))
        verified, rejected = verify_determinism(config, db, candidates)
        _json_write(directory / "mined.json", {"verified": verified, "rejected": rejected})
        return {"mined": {"candidates": len(candidates), "verified": len(verified), "rejected": len(rejected)}}

    def persist_hard_cases_node(state: dict) -> dict:
        directory = iteration_dir(ctx, state)
        mined = _json_read(directory / "mined.json")
        cells = {ScenarioSpec.model_validate(e["spec"]).sample_id(): e["cell"]
                 for e in _json_read(directory / "specs.json")}
        result = persist_hard_cases(db, mined["verified"], campaign_id=state["campaign_id"],
                                    iteration=state["iteration"], model_version=state["model_version"],
                                    cell_by_sample=cells)
        return {"persisted": {"inserted": len(result["inserted"]), "duplicates": len(result["duplicates"])},
                "hard_case_ids": sorted(set(state.get("hard_case_ids", [])) | set(result["inserted"]))}

    def evaluate_campaign(state: dict) -> dict:
        directory = iteration_dir(ctx, state)
        analyses = _json_read(directory / "analyses.json")
        cell_of = {ScenarioSpec.model_validate(e["spec"]).sample_id(): e["cell"]
                   for e in _json_read(directory / "specs.json")}
        outcomes = [(cell_of[a["sample_id"]], a["policy_failure"]) for a in analyses]
        stats = update_stats(state.get("policy_stats", {}), outcomes)
        per_cell: dict[str, list[int]] = {}
        for key, failed in outcomes:
            per_cell.setdefault(key, [0, 0])
            per_cell[key][0] += 1
            per_cell[key][1] += int(failed)
        summary = {
            "iteration": state["iteration"], "round": state["round"], "round_iteration": state["round_iteration"],
            "model_version": state["model_version"], "samples": len(analyses),
            "policy_failures": sum(f for _, f in outcomes), "policy_failure_rate": state["policy_failure_rate"],
            "failure_counts": state["failure_counts"], "metrics": state["iteration_metrics"],
            "uncertainty": state["uncertainty_summary"], "mined": state["mined"], "persisted": state["persisted"],
            "decision_summary": state["decision"]["summary"],
            "cells": [{"cell": k, "samples": v[0], "failures": v[1]} for k, v in per_cell.items()],
            "by_condition_failures": dict(Counter(
                c for a in analyses if a["policy_failure"] for c in a["conditions"].split(","))),
            "completed_at": utc_now(),
        }
        db.upsert_iteration(state["campaign_id"], state["iteration"], status="completed",
                            model_version=state["model_version"], metrics=summary, completed=True)
        _json_write(directory / "summary.json", summary)
        return {"policy_stats": stats, "iteration_summaries": [*state.get("iteration_summaries", []), summary]}

    def check_iteration_limit(state: dict) -> dict:
        c = cfg(state)
        campaign = db.get_campaign(c.campaign_id)
        if campaign["control_request"] == "stop":
            return {"next_action": "finish", "stop_reason": "stopped by user"}
        if campaign["control_request"] == "pause":
            db.update_campaign_status(c.campaign_id, "paused")
            db.record_event("campaign_paused", {"iteration": state["iteration"]}, campaign_id=c.campaign_id)
            interrupt({"reason": "pause", "iteration": state["iteration"]})
            db.update_campaign_status(c.campaign_id, "running")
            if db.get_campaign(c.campaign_id)["control_request"] == "stop":
                return {"next_action": "finish", "stop_reason": "stopped by user"}
        round_done = state["round_iteration"] >= c.max_iterations
        early = c.stop_failure_rate > 0 and state["policy_failure_rate"] < c.stop_failure_rate
        if not round_done and not early:
            return {"next_action": "continue"}
        if c.objective == "improve_robustness" and state["round"] < c.retraining_rounds:
            return {"next_action": "retrain",
                    "round_end_reason": "failure rate below stop threshold" if early else "iteration limit reached"}
        return {"next_action": "finish",
                "stop_reason": "failure rate below stop threshold" if early else "iteration limit reached"}

    # ------------------------------------------------------------------ learning cycle

    def prepare_retraining_dataset(state: dict) -> dict:
        c = cfg(state)
        run_id = f"{c.campaign_id}-r{state['round'] + 1}"
        existing = db.get_training_run(run_id)
        if existing is not None:
            return {"training_run_id": run_id, "next_action": "approve", "manifest_counts": existing["manifest"]["counts"]}
        eligible = [h for h in db.list_hard_cases(campaign_id=c.campaign_id)
                    if h["label_status"] != "human_rejected" and h["case_id"] not in set(state.get("used_case_ids", []))]
        if len(eligible) < c.min_hard_cases:
            return {"next_action": "finish",
                    "stop_reason": f"only {len(eligible)} new hard cases (< {c.min_hard_cases}); retraining skipped"}
        manifest = propose_batch(config, db, run_id=run_id, campaign_id=c.campaign_id,
                                 parent_version=state["model_version"], seed=c.seed,
                                 exclude_case_ids=set(state.get("used_case_ids", [])), approval_mode=c.approval_mode)
        return {"training_run_id": run_id, "next_action": "approve", "manifest_counts": manifest["counts"]}

    def human_approval_gate(state: dict) -> dict:
        c = cfg(state)
        run_id = state["training_run_id"]
        run = db.get_training_run(run_id)
        if run["status"] == "proposed" and c.approval_mode == "automatic_experiment":
            review_training_run(db, run_id, approved=True, reviewer="experiment-runner",
                                note="controlled experiment: simulator labels, automatic approval",
                                mode="automatic_experiment")
            run = db.get_training_run(run_id)
        while run["status"] == "proposed":
            db.update_campaign_status(c.campaign_id, "awaiting_approval")
            db.record_event("approval_requested", {"run_id": run_id, "counts": run["manifest"]["counts"]},
                            campaign_id=c.campaign_id)
            interrupt({"reason": "approval", "run_id": run_id})
            run = db.get_training_run(run_id)
        db.update_campaign_status(c.campaign_id, "running")
        if run["status"] == "approved":
            return {"next_action": "retrain", "approval": run["approval"]}
        return {"next_action": "finish", "approval": run["approval"],
                "stop_reason": f"retraining batch {run_id} was {run['status']} by the reviewer"}

    def retrain_model(state: dict) -> dict:
        c = cfg(state)
        version = f"{c.campaign_id}-r{state['round'] + 1}"
        if db.get_model_version(version) is None:
            execute_training_run(config, db, state["training_run_id"], version=version,
                                 seed=derive_seed(c.seed, "retrain", state["round"]), epochs=c.retrain_epochs)
        return {"candidate_version": version}

    def run_regression_evaluation(state: dict) -> dict:
        report = run_regression_gate(config, db, baseline_version=state["model_version"],
                                     candidate_version=state["candidate_version"])
        return {"regression": {"status": report["status"], "reasons": report["reasons"],
                               "checks": report["checks"], "headline": report["headline"]}}

    def register_updated_model(state: dict) -> dict:
        c = cfg(state)
        candidate, status = state["candidate_version"], state["regression"]["status"]
        model_version, stats = state["model_version"], state.get("policy_stats", {})
        if status == "PASS":
            if c.promote_on_pass:
                db.promote_to_production(candidate)
                db.record_event("model_promoted", {"version": candidate, "replaced": model_version,
                                                   "reason": "regression gate PASS"}, campaign_id=c.campaign_id)
            model_version, stats = candidate, discount(stats, 0.25)
        else:
            db.set_model_status(candidate, "rejected")
            db.record_event("model_rejected", {"version": candidate, "status": status,
                                               "reasons": state["regression"]["reasons"]}, campaign_id=c.campaign_id)
        run = db.get_training_run(state["training_run_id"])
        round_record = {"round": state["round"] + 1, "training_run_id": state["training_run_id"],
                        "candidate_version": candidate, "regression_status": status,
                        "hard_cases": run["manifest"]["counts"], "model_after_round": model_version}
        new_round = state["round"] + 1
        return {"model_version": model_version, "policy_stats": stats, "round": new_round, "round_iteration": 0,
                "used_case_ids": sorted(set(state.get("used_case_ids", [])) | set(run["manifest"]["case_ids"])),
                "rounds": [*state.get("rounds", []), round_record],
                "next_action": "continue" if new_round < c.retraining_rounds else "finish"}

    def generate_final_report(state: dict) -> dict:
        from src.physical_state.reports import save_campaign_report

        c = cfg(state)
        if state.get("error"):
            final_status = "failed"
        elif state.get("stop_reason") == "stopped by user":
            final_status = "stopped"
        else:
            final_status = "completed"
        summary = {"status": final_status, "stop_reason": state.get("stop_reason"), "error": state.get("error"),
                   "failed_stage": state.get("failed_stage"), "iterations": state.get("iteration", 0),
                   "rounds": state.get("rounds", []), "final_model_version": state.get("model_version"),
                   "base_model_version": state.get("base_model_version"),
                   "top_failure_cells": failure_table(state.get("policy_stats", {}))[:10],
                   "finished_at": utc_now()}
        db.set_campaign_summary(c.campaign_id, summary, state.get("model_version"))
        db.update_campaign_status(c.campaign_id, final_status)
        db.set_campaign_control(c.campaign_id, "none")
        paths = save_campaign_report(ctx, c.campaign_id)
        return {"status": final_status, "final_report_path": str(paths["markdown"])}

    return {
        "initialize_campaign": initialize_campaign,
        "validate_configuration": validate_configuration,
        "select_scenario_adapters": select_scenario_adapters,
        "load_current_model": load_current_model,
        "select_next_stress_conditions": select_next_stress_conditions,
        "generate_test_scenarios": generate_test_scenarios,
        "generate_observations": generate_observations,
        "run_perception_inference": run_perception_inference,
        "estimate_uncertainty": estimate_uncertainty,
        "evaluate_predictions": evaluate_predictions,
        "analyze_failures": analyze_failures,
        "mine_hard_cases": mine_hard_cases,
        "persist_hard_cases": persist_hard_cases_node,
        "evaluate_campaign": evaluate_campaign,
        "check_iteration_limit": check_iteration_limit,
        "prepare_retraining_dataset": prepare_retraining_dataset,
        "human_approval_gate": human_approval_gate,
        "retrain_model": retrain_model,
        "run_regression_evaluation": run_regression_evaluation,
        "register_updated_model": register_updated_model,
        "generate_final_report": generate_final_report,
    }
