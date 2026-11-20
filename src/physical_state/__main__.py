"""Command-line entry point: ``python -m src.physical_state <command>``.

Every long-running operation is a CLI command. The dashboard launches these same
commands as background jobs (``--job-dir``), so the terminal and the UI share
one code path.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone

from src.physical_state.core.config import DEFAULT_CONFIG_DIR
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.schemas import Split
from src.physical_state.runtime import AppContext, build_context
from src.physical_state.storage.jobs import write_status


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, default=str), flush=True)


def _progress(label: str, done: int, total: int) -> None:
    print(f"[progress] {label}: {done}/{total}", flush=True)


def _json_option(args) -> dict | None:
    """Read --config-json or --config-file; malformed input is a user error, not a crash."""
    from pathlib import Path

    try:
        if getattr(args, "config_file", None):
            return json.loads(Path(args.config_file).read_text(encoding="utf-8"))
        if getattr(args, "config_json", None):
            return json.loads(args.config_json)
    except (OSError, json.JSONDecodeError) as exc:
        raise PerceptronError(f"Could not read the JSON configuration: {exc}. In Windows PowerShell, prefer "
                              "--config-file <path> over --config-json.") from exc
    return None


# --------------------------------------------------------------------------- commands


def cmd_info(ctx: AppContext, args) -> dict:
    from src.physical_state.training.dataset import datasets_ready, read_manifest

    config = ctx.config
    production = ctx.database.get_production_model()
    return {
        "run_profile": config.settings.run_profile,
        "generator_version": config.settings.generator_version,
        "environments": config.enabled_environments,
        "split_sizes": config.split_sizes.model_dump(),
        "datasets_ready": datasets_ready(config),
        "datasets": read_manifest(config).get("splits", {}),
        "database": str(ctx.database.path),
        "table_counts": ctx.database.table_counts(),
        "production_model": production and production["version"],
    }


def cmd_generate_data(ctx: AppContext, args) -> dict:
    from src.physical_state.training.dataset import DATASET_SPLITS, ensure_datasets

    splits = [Split(s) for s in args.splits] if args.splits else list(DATASET_SPLITS)
    ctx.database.record_event("datasets_generation_started", {"splits": [s.value for s in splits],
                                                              "profile": ctx.config.settings.run_profile})
    counts = ensure_datasets(ctx.config, environments=args.environments, splits=splits, database=ctx.database,
                             progress=_progress, force=args.force)
    ctx.database.record_event("datasets_generated", {"counts": counts})
    return {"generated": counts}


def cmd_train(ctx: AppContext, args) -> dict:
    from src.physical_state.evaluation.evaluator import TEST_SPLITS, evaluate_version
    from src.physical_state.training.model_store import train_new_model

    def on_epoch(entry: dict) -> None:
        print(f"[epoch] {entry['epoch']}: train_loss={entry['train_loss']:.4f} val_loss={entry['val_loss']:.4f} "
              f"val_balanced_acc={entry['val_balanced_accuracy']:.3f} ({entry['seconds']}s)", flush=True)

    promote = args.promote or (ctx.database.get_production_model() is None and args.variant == "temporal")
    row = train_new_model(ctx.config, ctx.database, variant=args.variant, version=args.version, seed=args.seed,
                          epochs=args.epochs, promote=promote, on_epoch=on_epoch)
    result = {"version": row["version"], "status": ctx.database.get_model_version(row["version"])["status"],
              "calibration": row["metrics"]["calibration"]}
    if args.evaluate:
        reports = evaluate_version(ctx.config, ctx.database, row["version"], TEST_SPLITS)
        result["test_headline"] = {split: report["headline"] for split, report in reports.items()}
    return result


def cmd_evaluate(ctx: AppContext, args) -> dict:
    from src.physical_state.evaluation.evaluator import evaluate_version

    version = args.version or (ctx.database.get_production_model() or {}).get("version")
    if not version:
        raise PerceptronError("No model version given and no production model registered")
    splits = tuple(Split(s) for s in args.splits)
    reports = evaluate_version(ctx.config, ctx.database, version, splits, mc_samples=args.mc_samples)
    return {"version": version, "headline": {split: report["headline"] for split, report in reports.items()}}


def cmd_campaign_start(ctx: AppContext, args) -> dict:
    from src.physical_state.agent.campaign_config import CampaignConfig
    from src.physical_state.agent.campaign_runner import start_campaign

    values = _json_option(args)
    if values is None:
        values = {"campaign_id": args.campaign_id or f"campaign-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                  "environments": args.environments or ctx.config.enabled_environments,
                  "objective": args.objective, "max_iterations": args.iterations,
                  "scenarios_per_iteration": args.scenarios, "retraining_rounds": 0
                  if args.objective == "discover_failures" else args.rounds, "approval_mode": args.approval_mode,
                  "seed": args.seed}
    return start_campaign(ctx, CampaignConfig.model_validate(values))


def cmd_campaign_resume(ctx: AppContext, args) -> dict:
    from src.physical_state.agent.campaign_runner import resume_campaign

    return resume_campaign(ctx, args.campaign_id)


def cmd_campaign_control(ctx: AppContext, args) -> dict:
    from src.physical_state.agent.campaign_runner import request_control

    request_control(ctx, args.campaign_id, args.request)
    return {"campaign_id": args.campaign_id, "requested": args.request}


def cmd_approve(ctx: AppContext, args) -> dict:
    from src.physical_state.hard_cases.curator import review_training_run

    return review_training_run(ctx.database, args.run_id, approved=not args.reject, reviewer=args.reviewer,
                               note=args.note, rejected_case_ids=args.reject_cases)


def cmd_experiment(ctx: AppContext, args) -> dict:
    from src.physical_state.evaluation.experiment_runner import ExperimentConfig, run_experiment

    values = _json_option(args) or {
        "experiment_id": args.experiment_id or f"exp-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        "seeds": args.seeds, "rounds": args.rounds, "iterations_per_round": args.iterations,
        "scenarios_per_iteration": args.scenarios}
    results = run_experiment(ctx, ExperimentConfig.model_validate(values))
    return {"experiment_id": results["experiment_id"], "aggregate": results["aggregate"]}


def cmd_preview(ctx: AppContext, args) -> dict:
    """Contact sheets: every defect alone, every observation condition alone, and condition + defect."""
    from src.physical_state.core.schemas import (
        ObservationCondition, ObservationState, PhysicalState, Progression, ScenarioSpec,
    )
    from src.physical_state.simulation.registry import create_simulator
    from src.physical_state.simulation.visualize import save_contact_sheet

    out_dir = ctx.config.path("reports") / "figures"
    written = {}
    for environment in args.environments or ctx.config.enabled_environments:
        env = ctx.config.environment(environment)
        simulator = create_simulator(ctx.config, environment)

        def spec(physical, conditions):
            return ScenarioSpec(environment=environment, physical_state=physical,
                                observation=ObservationState(conditions=tuple(conditions)),
                                sequence_length=env.sequence_length, image_size=env.image_size, seed=args.seed,
                                split=Split.LOOP, generator_version=ctx.config.settings.generator_version)

        def defect(kind):
            return PhysicalState(defect_type=kind, severity=0.8, progression=Progression.GRADUAL, onset_frame=2,
                                 ramp_frames=3, location=(0.6, 0.4), orientation=0.7, shape_seed=3)

        samples, labels = [], []
        for kind in env.defect_types:
            samples.append(simulator.render(spec(defect(kind), [])))
            labels.append(f"{environment}: PHYSICAL CHANGE {kind.value} (severity 0.8, onset t=2), nominal observation")
        for name in env.observation_conditions:
            samples.append(simulator.render(spec(PhysicalState(), [ObservationCondition(name=name, severity=0.8)])))
            labels.append(f"{environment}: NO physical change, OBSERVATION {name}=0.8")
        for name in env.observation_conditions:
            samples.append(simulator.render(spec(defect(env.defect_types[0]),
                                                 [ObservationCondition(name=name, severity=0.6)])))
            labels.append(f"{environment}: {env.defect_types[0].value} + {name}=0.6")
        for sample, label in zip(samples, labels):
            gt = sample.ground_truth
            labels[labels.index(label)] = (f"{label} | GT changed={gt.state_changed} observable={gt.observable} "
                                           f"expected={gt.expected_decision.value}")
        path = save_contact_sheet(samples, out_dir / f"{environment}_contact_sheet.png", factor=3, labels=labels)
        written[environment] = str(path)
    return {"contact_sheets": written,
            "legend": "row 1: reference + observed frames; row 2: same state, nominal observation; row 3: GT mask"}


def cmd_report(ctx: AppContext, args) -> dict:
    from src.physical_state.reports import save_campaign_report

    paths = save_campaign_report(ctx, args.campaign_id)
    return {key: str(value) for key, value in paths.items()}


COMMANDS = {
    "info": cmd_info,
    "generate-data": cmd_generate_data,
    "train": cmd_train,
    "evaluate": cmd_evaluate,
    "campaign-start": cmd_campaign_start,
    "campaign-resume": cmd_campaign_resume,
    "campaign-control": cmd_campaign_control,
    "approve": cmd_approve,
    "experiment": cmd_experiment,
    "preview": cmd_preview,
    "report": cmd_report,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.physical_state")
    parser.add_argument("--config-dir", default=None, help=f"default: $PERCEPTRON_CONFIG_DIR or {DEFAULT_CONFIG_DIR}")
    parser.add_argument("--profile", choices=["dev", "final"], default=None, help="Override settings.run_profile")
    parser.add_argument("--job-dir", default=None, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Validate configuration and show system state")

    p = sub.add_parser("generate-data", help="Render and cache the fixed dataset splits")
    p.add_argument("--environments", nargs="*", default=None)
    p.add_argument("--splits", nargs="*", choices=[s.value for s in Split], default=None)
    p.add_argument("--force", action="store_true", help="Re-render even if cached")

    p = sub.add_parser("train", help="Train a model from scratch on the training split")
    p.add_argument("--variant", default="temporal", choices=["temporal", "frame_only", "no_context", "no_reference"])
    p.add_argument("--version", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--promote", action="store_true", help="Make this the production model")
    p.add_argument("--evaluate", action="store_true", help="Evaluate on the test splits afterwards")

    p = sub.add_parser("evaluate", help="Evaluate a model version on dataset splits")
    p.add_argument("--version", default=None)
    p.add_argument("--splits", nargs="*", default=["test_clean", "test_hard", "test_heldout_combo"])
    p.add_argument("--mc-samples", type=int, default=None)

    p = sub.add_parser("campaign-start", help="Start a closed-loop campaign")
    p.add_argument("--config-json", default=None, help="Full CampaignConfig as JSON (used by the dashboard)")
    p.add_argument("--config-file", default=None, help="Path to a JSON file with the full CampaignConfig")
    p.add_argument("--campaign-id", default=None)
    p.add_argument("--environments", nargs="*", default=None)
    p.add_argument("--objective", default="improve_robustness", choices=["improve_robustness", "discover_failures"])
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--scenarios", type=int, default=48)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--approval-mode", default="human", choices=["human", "automatic_experiment"])
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("campaign-resume", help="Resume a paused or approval-waiting campaign")
    p.add_argument("--campaign-id", required=True)

    p = sub.add_parser("campaign-control", help="Request pause/stop at the next iteration boundary")
    p.add_argument("--campaign-id", required=True)
    p.add_argument("--request", required=True, choices=["pause", "stop", "none"])

    p = sub.add_parser("approve", help="Approve (or reject) a proposed retraining batch")
    p.add_argument("--run-id", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--reject", action="store_true")
    p.add_argument("--reject-cases", nargs="*", default=None)

    p = sub.add_parser("experiment", help="Run the comparison protocol (baselines vs open vs closed loop)")
    p.add_argument("--config-json", default=None)
    p.add_argument("--config-file", default=None)
    p.add_argument("--experiment-id", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=[0])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--scenarios", type=int, default=48)

    p = sub.add_parser("preview", help="Write simulator contact sheets (PNG) for visual inspection")
    p.add_argument("--environments", nargs="*", default=None)
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("report", help="(Re)generate a campaign report")
    p.add_argument("--campaign-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    write_status(args.job_dir, "running", started_at=started, command=args.command)
    try:
        ctx = build_context(args.config_dir, profile=args.profile)
        result = COMMANDS[args.command](ctx, args)
        _print(result)
        write_status(args.job_dir, "succeeded", exit_code=0, finished_at=datetime.now(timezone.utc).isoformat(),
                     result=result)
        return 0
    except PerceptronError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        write_status(args.job_dir, "failed", exit_code=2, error=str(exc),
                     finished_at=datetime.now(timezone.utc).isoformat())
        return 2
    except Exception as exc:  # unexpected: keep the traceback for debugging
        traceback.print_exc()
        write_status(args.job_dir, "failed", exit_code=1, error=f"{type(exc).__name__}: {exc}",
                     finished_at=datetime.now(timezone.utc).isoformat())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
