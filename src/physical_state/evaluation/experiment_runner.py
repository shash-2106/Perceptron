"""Experiment protocol: does closed-loop failure-targeted retraining help?

Approaches compared on identical held-out test splits (test_clean, test_hard,
test_heldout_combo), for each seed:

  frame_only        frame-level anomaly detector (no temporal model, no reference, no context)
  temporal          temporal/contextual estimator trained on the base data, no loop
  open_loop         temporal model fine-tuned on *randomised* simulator data
  closed_loop       temporal model improved by the LangGraph agent (adaptive search → mine → retrain → gate)
  closed_loop_random  (optional) the same loop with a non-adaptive, uniformly random search policy

Fairness controls
-----------------
* Matched data budget: in every round, open-loop fine-tuning receives exactly
  as many new sequences as the closed loop used in that round, with the same
  per-environment split, the same replay fraction, epochs and learning rate.
* Same acceptance rule: every candidate (closed or open) passes through the
  same regression gate on the validation splits; rejected candidates are not adopted.
* Test splits are used only here, after all training and selection is finished.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from src.physical_state.agent.campaign_config import CampaignConfig
from src.physical_state.agent.campaign_runner import start_campaign
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.schemas import Split, utc_now
from src.physical_state.core.seeding import derive_seed
from src.physical_state.evaluation.evaluator import TEST_SPLITS, evaluate_version
from src.physical_state.evaluation.regression import run_regression_gate
from src.physical_state.runtime import AppContext
from src.physical_state.simulation.sampler import ScenarioSampler
from src.physical_state.training.dataset import SequenceArrays, datasets_ready, render_specs
from src.physical_state.training.model_store import train_new_model
from src.physical_state.training.retraining import fine_tune

HEADLINE_KEYS = ("balanced_accuracy", "f1", "false_alarm_rate_under_shift", "miss_rate", "auroc",
                 "defect_type_accuracy", "severity_mae", "ece", "decision_accuracy", "coverage",
                 "mean_frames_to_detection", "localization_iou")


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,60}$")
    seeds: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=5)
    environments: list[str] | None = None
    rounds: int = Field(2, ge=1, le=4)
    iterations_per_round: int = Field(3, ge=1, le=10)
    scenarios_per_iteration: int = Field(48, ge=8, le=256)
    cells_per_iteration: int = Field(6, ge=1, le=24)
    base_epochs: int | None = Field(None, ge=1, le=60)
    retrain_epochs: int | None = Field(None, ge=1, le=30)
    eval_mc_samples: int | None = Field(None, ge=1, le=30)
    include_random_policy: bool = False


def _log(ctx: AppContext, experiment_id: str, message: str, **payload: Any) -> None:
    print(f"[experiment] {message}", flush=True)
    ctx.database.record_event("experiment_progress", {"message": message, **payload}, campaign_id=experiment_id)


def experiment_dir(ctx: AppContext, experiment_id: str):
    return ctx.config.path("reports") / "experiments" / experiment_id


def _closed_rounds(ctx: AppContext, campaign_id: str) -> list[dict[str, Any]]:
    rounds = []
    for run in sorted((r for r in ctx.database.list_training_runs() if r["manifest"].get("campaign_id") == campaign_id),
                      key=lambda r: r["run_id"]):
        if run["status"] != "completed":
            continue
        cases = ctx.database.list_hard_cases(case_ids=run["manifest"]["train_case_ids"] + run["manifest"]["val_case_ids"])
        regression = next((r for r in ctx.database.list_regressions()
                           if r["candidate_version"] == run["candidate_version"]), None)
        rounds.append({"run_id": run["run_id"], "candidate": run["candidate_version"],
                       "train_count": len(run["manifest"]["train_case_ids"]),
                       "val_count": len(run["manifest"]["val_case_ids"]),
                       "by_environment": dict(Counter(c["environment"] for c in cases)),
                       "gate": regression["status"] if regression else None})
    return rounds


def _open_loop(ctx: AppContext, cfg: ExperimentConfig, seed: int, base_version: str,
               closed_rounds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Budget-matched open-loop fine-tuning: same number of new samples per round and environment."""
    sampler = ScenarioSampler(ctx.config)
    current = base_version
    rounds = []
    for index, closed in enumerate(closed_rounds, start=1):
        specs = []
        for environment, count in sorted(closed["by_environment"].items()):
            for j in range(count):
                specs.append(sampler.spec_from_seed(environment, Split.OPEN_LOOP,
                                                    derive_seed(cfg.experiment_id, seed, "open", index, environment, j)))
        _, arrays = render_specs(ctx.config, specs, database=ctx.database)
        total = len(arrays)
        val_count = round(total * closed["val_count"] / max(closed["train_count"] + closed["val_count"], 1))
        train = arrays.subset(list(range(total - val_count)))
        val = arrays.subset(list(range(total - val_count, total))) if val_count else None
        version = f"exp-{cfg.experiment_id}-s{seed}-open-r{index}"
        if ctx.database.get_model_version(version) is None:
            fine_tune(ctx.config, ctx.database, parent_version=current, version=version, extra_train=train,
                      extra_val=val, seed=derive_seed(seed, "open-train", index), epochs=cfg.retrain_epochs,
                      origin="open_loop")
        gate = run_regression_gate(ctx.config, ctx.database, baseline_version=current, candidate_version=version)
        if gate["status"] == "PASS":
            current = version
        else:
            ctx.database.set_model_status(version, "rejected")
        rounds.append({"candidate": version, "new_samples": total, "gate": gate["status"], "adopted": current})
    return rounds


def _evaluate(ctx: AppContext, version: str, cfg: ExperimentConfig) -> dict[str, dict[str, Any]]:
    reports = evaluate_version(ctx.config, ctx.database, version, TEST_SPLITS, environments=cfg.environments,
                               mc_samples=cfg.eval_mc_samples)
    return {split: {"headline": report["headline"],
                    "by_environment": report["by_environment"],
                    "by_observation_severity": report["by_observation_severity"],
                    "by_condition": report["by_condition"],
                    "reliability": report.get("reliability"), "risk_coverage": report.get("risk_coverage"),
                    "n": report["n"], "fingerprint": report["fingerprint"]}
            for split, report in reports.items()}


def _aggregate(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    approaches = sorted({a for seed in per_seed for a in seed["final_models"]})
    table: dict[str, Any] = {}
    for approach in approaches:
        table[approach] = {}
        for split in [s.value for s in TEST_SPLITS]:
            values: dict[str, list[float]] = {}
            for seed in per_seed:
                report = seed["evaluations"].get(seed["final_models"].get(approach), {}).get(split)
                if not report:
                    continue
                for key in HEADLINE_KEYS:
                    if report["headline"].get(key) is not None:
                        values.setdefault(key, []).append(report["headline"][key])
            table[approach][split] = {
                key: {"mean": statistics.fmean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0, "n_seeds": len(v)}
                for key, v in values.items()}
    return table


def run_experiment(ctx: AppContext, cfg: ExperimentConfig, *, on_progress: Callable[[str], None] | None = None
                   ) -> dict[str, Any]:
    if not datasets_ready(ctx.config, cfg.environments):
        raise PerceptronError("Datasets are missing; generate them first")
    environments = cfg.environments or ctx.config.enabled_environments
    started = utc_now()
    out_dir = experiment_dir(ctx, cfg.experiment_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    ctx.database.record_event("experiment_started", cfg.model_dump(), campaign_id=cfg.experiment_id)
    per_seed = []
    for seed in cfg.seeds:
        prefix = f"exp-{cfg.experiment_id}-s{seed}"
        versions = {}
        for variant in ("frame_only", "temporal"):
            version = f"{prefix}-{variant}"
            if ctx.database.get_model_version(version) is None:
                _log(ctx, cfg.experiment_id, f"seed {seed}: training {variant} baseline")
                train_new_model(ctx.config, ctx.database, variant=variant, version=version,
                                seed=derive_seed(seed, variant), epochs=cfg.base_epochs)
            versions[variant] = version

        loops = {"closed_loop": "adaptive"}
        if cfg.include_random_policy:
            loops["closed_loop_random"] = "random"
        loop_results = {}
        for name, mode in loops.items():
            campaign_id = f"{prefix}-{name.replace('_', '-')}"
            if ctx.database.get_campaign(campaign_id) is None:
                _log(ctx, cfg.experiment_id, f"seed {seed}: running {name} campaign ({mode} policy)")
                start_campaign(ctx, CampaignConfig(
                    campaign_id=campaign_id, description=f"Experiment {cfg.experiment_id} ({name})",
                    environments=environments, objective="improve_robustness", testing_mode=mode,
                    max_iterations=cfg.iterations_per_round, scenarios_per_iteration=cfg.scenarios_per_iteration,
                    cells_per_iteration=cfg.cells_per_iteration, model_version=versions["temporal"],
                    retraining_rounds=cfg.rounds, min_hard_cases=4, retrain_epochs=cfg.retrain_epochs,
                    approval_mode="automatic_experiment", promote_on_pass=False, seed=derive_seed(seed, name)))
            campaign = ctx.database.get_campaign(campaign_id)
            loop_results[name] = {"campaign_id": campaign_id, "status": campaign["status"],
                                  "final_model": (campaign["summary"] or {}).get("final_model_version")
                                  or versions["temporal"],
                                  "rounds": _closed_rounds(ctx, campaign_id),
                                  "simulator_queries": sum((i["metrics"] or {}).get("samples", 0)
                                                           for i in ctx.database.list_iterations(campaign_id))}

        closed = loop_results["closed_loop"]
        _log(ctx, cfg.experiment_id, f"seed {seed}: open-loop baseline with matched budget "
                                     f"({[r['train_count'] + r['val_count'] for r in closed['rounds']]} samples/round)")
        open_rounds = _open_loop(ctx, cfg, seed, versions["temporal"], closed["rounds"])
        open_final = open_rounds[-1]["adopted"] if open_rounds else versions["temporal"]

        final_models = {"frame_only": versions["frame_only"], "temporal": versions["temporal"],
                        "open_loop": open_final, "closed_loop": closed["final_model"]}
        if "closed_loop_random" in loop_results:
            final_models["closed_loop_random"] = loop_results["closed_loop_random"]["final_model"]
        curve_models = [versions["temporal"]] + [r["candidate"] for r in closed["rounds"]] + \
                       [r["candidate"] for r in open_rounds]
        evaluations = {}
        for version in dict.fromkeys([*final_models.values(), *curve_models]):
            _log(ctx, cfg.experiment_id, f"seed {seed}: evaluating {version} on test splits")
            evaluations[version] = _evaluate(ctx, version, cfg)

        def curve(rounds: list[dict], key: str) -> list[dict]:
            points = [{"round": 0, "version": versions["temporal"], "gate": None}]
            points += [{"round": i, "version": r["candidate"], "gate": r["gate"]} for i, r in enumerate(rounds, 1)]
            for point in points:
                hard = evaluations[point["version"]]["test_hard"]["headline"]
                point.update({"balanced_accuracy": hard["balanced_accuracy"],
                              "false_alarm_rate_under_shift": hard["false_alarm_rate_under_shift"],
                              "miss_rate": hard["miss_rate"]})
            return points

        per_seed.append({
            "seed": seed, "final_models": final_models, "evaluations": evaluations, "loops": loop_results,
            "open_loop_rounds": open_rounds,
            "round_curves": {"closed_loop": curve(closed["rounds"], "candidate"),
                             "open_loop": curve(open_rounds, "candidate")},
        })
        (out_dir / "results.partial.json").write_text(json.dumps(per_seed, indent=1, default=str), encoding="utf-8")

    results = {"experiment_id": cfg.experiment_id, "config": cfg.model_dump(), "environments": environments,
               "started_at": started, "finished_at": utc_now(), "per_seed": per_seed, "aggregate": _aggregate(per_seed),
               "protocol": __doc__}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    (out_dir / "report.md").write_text(experiment_markdown(results), encoding="utf-8")
    ctx.database.record_event("experiment_completed", {"experiment_id": cfg.experiment_id,
                                                       "path": str(out_dir / "results.json")},
                              campaign_id=cfg.experiment_id)
    return results


def experiment_markdown(results: dict[str, Any]) -> str:
    def fmt(cell: dict | None) -> str:
        if not cell:
            return "n/a"
        return f"{cell['mean']:.3f}" + (f" ± {cell['std']:.3f}" if cell["n_seeds"] > 1 else "")

    lines = [f"# Experiment {results['experiment_id']}", "",
             f"Seeds: {results['config']['seeds']}. Environments: {results['environments']}. "
             f"Rounds: {results['config']['rounds']} × {results['config']['iterations_per_round']} iterations × "
             f"{results['config']['scenarios_per_iteration']} scenarios.", "",
             "All numbers below were measured on held-out test splits that no approach trained on or was selected "
             "with. Values are mean ± std over seeds (std omitted for a single seed).", ""]
    metrics = [("balanced_accuracy", "Balanced acc. ↑"), ("false_alarm_rate_under_shift", "False alarms under shift ↓"),
               ("miss_rate", "Miss rate ↓"), ("ece", "ECE ↓"), ("decision_accuracy", "Decision acc. ↑")]
    for split in ("test_clean", "test_hard", "test_heldout_combo"):
        lines += [f"## {split}", "", "| Approach | " + " | ".join(label for _, label in metrics) + " |",
                  "|---|" + "---|" * len(metrics)]
        for approach, splits in results["aggregate"].items():
            row = splits.get(split, {})
            lines.append(f"| {approach} | " + " | ".join(fmt(row.get(key)) for key, _ in metrics) + " |")
        lines.append("")
    lines += ["## Round-by-round (test_hard balanced accuracy)", ""]
    for seed in results["per_seed"]:
        for approach, points in seed["round_curves"].items():
            lines.append(f"- seed {seed['seed']}, {approach}: " + " → ".join(
                f"r{p['round']} {p['balanced_accuracy']:.3f}" + (f" ({p['gate']})" if p["gate"] else "")
                for p in points))
    lines += ["", "## Interpretation guide", "",
              "- A closed-loop advantage is supported only if `closed_loop` beats `open_loop` (same data budget) on "
              "test_hard and test_heldout_combo, consistently across seeds.",
              "- `temporal` vs `frame_only` isolates the value of temporal/contextual reasoning.",
              "- With a single seed, differences of a few points are within run-to-run noise.", ""]
    return "\n".join(lines)
